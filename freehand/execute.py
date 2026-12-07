"""Use the caller's authorized Hermes terminal, then shape its observed result.

This wrapper is not a sandbox. It preserves terminal backend and command guards,
but the host's nested registry dispatch does not replay terminal plugin hooks.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import stat
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import mkstemp
from typing import Any

log = logging.getLogger("hermes_freehand")
_DESCRIPTION = "Run a shell command (bash -lc) in the session's terminal and return its exit code and output. You choose the timeout."
_HINT = ("To raise the limit, set TERMINAL_MAX_FOREGROUND_TIMEOUT before launching Hermes and raise "
         "timeouts.tools.sequential_call (or its fallback, timeouts.tools.concurrent_batch).")
_HOST_TRUNCATION = re.compile(r"\.\.\. \[OUTPUT TRUNCATED - [\d,]+ chars omitted out of [\d,]+ total\] \.\.\.")
_HOST_TIMEOUT = re.compile(r"(?:^|\n)\[Command timed out after \d+(?:\.\d+)?s\]\s*\Z")
_HOST_INTERRUPT = "[Command interrupted]"
_BACKEND_TIMEOUT = re.compile(r"Command timed out after \d+(?:\.\d+)? seconds\Z")
_UNKNOWN_OUTCOME = "Freehand made one dispatch; the host outcome and attempt count are unknown; do not rerun automatically."
_SPILL_CAP = 5_000_000  # terminal_backends/environment_output.py
_SAFE_READ_FLAGS = getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _terminal_enabled(agent: Any) -> bool:
    if agent is None:
        return False
    names = getattr(agent, "valid_tool_names", None) or ()
    if "terminal" in names:
        return True
    if "tool_call" in names:
        # Use the same caller-scoped definition set as the host's bridge.
        from .host import deferred_definitions
        return "terminal" in deferred_definitions(agent)
    return False


def _foreground_limit() -> int:
    try:
        from tools.terminal_tool import FOREGROUND_MAX_TIMEOUT
    except ImportError:
        return 0  # Unknown live foreground cap: refuse rather than risk a background promotion.
    return FOREGROUND_MAX_TIMEOUT


def _outer_deadline() -> float | None:
    """Use public read-only config with the host's precedence and platform caps."""
    try:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()
    except Exception as exc:
        log.debug("Could not read the outer tool timeout (%s); using env/default", type(exc).__name__)
        config = {}

    timeouts = config.get("timeouts")
    tools = timeouts.get("tools") if isinstance(timeouts, Mapping) else None
    if not isinstance(tools, Mapping):
        tools = {}
    cap = (0xFFFFFFFF - 1000) / 1000 if os.name == "nt" else 31_536_000.0
    for value, from_env in ((tools.get("sequential_call"), False), (tools.get("concurrent_batch"), False),
                            (os.environ.get("HERMES_CONCURRENT_TOOL_TIMEOUT_S"), True), (420, False)):
        if value is None or isinstance(value, bool):
            continue
        try:
            seconds = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isnan(seconds) and not from_env:
            continue  # Invalid YAML values fall through; env NaN means unbounded.
        return min(seconds, cap) if seconds > 0 else None  # nonpositive disables the deadline
    return None


def _redact_metadata_text(ctx: Any, text: str | None) -> str | None:
    """Force Hermes' public URL/secret scrub; mask standalone bearer values too."""
    if text is None:
        return None
    try:
        redacted = ctx.redact_text(text, force=True)
        if isinstance(redacted, str):
            # The public scrub covers URL credentials but not every standalone
            # opaque Bearer token. Never persist/send a remaining bearer value.
            return re.sub(r"(?i)(?<![A-Za-z0-9_])bearer\s+(?:\[[^\]]+\]|[A-Za-z0-9._~+/-]{20,}=*)",
                          "Bearer [redacted]", redacted)
        log.warning("Hermes redactor unavailable; omitting raw execute metadata")
    except Exception as exc:
        log.warning("Hermes redactor unavailable (%s); omitting raw execute metadata", type(exc).__name__)
    return None


def _receipt_command(ctx: Any, command: str) -> str | dict[str, Any]:
    """If Hermes cannot redact a command, retain only its SHA-256 and length."""
    redacted = _redact_metadata_text(ctx, command)
    if redacted is not None:
        return redacted
    return {"sha256": sha256(command.encode("utf-8", errors="surrogatepass")).hexdigest(), "chars": len(command)}


def _classify(host: dict[str, Any], output: str) -> str:
    if isinstance(host.get("status"), str) and host["status"] not in ("", "completed"):
        return host["status"]
    if host.get("approval_pending") is True:
        return "pending_approval"
    if host.get("promoted_from_foreground") or host.get("session_id"):
        return "promoted_to_background"
    error, code = host.get("error"), host.get("exit_code")
    # The host drops the backend disposition flags while formatting the JSON;
    # distinguish a command's intentional exit 130 or 124 by the host markers.
    if code == 130 and _HOST_INTERRUPT in output:
        return "interrupted"
    if code == 124 and (_HOST_TIMEOUT.search(output) or
                        isinstance(error, str) and _BACKEND_TIMEOUT.fullmatch(error)):
        return "timeout"
    if error is not None or type(code) is not int:
        return "error"
    return "completed"


def _next_sequence(directory: Path, receipts: Path) -> int:
    seq = max((int(path.stem) for path in directory.glob("*.log") if path.stem.isascii()
               and path.stem.isdecimal()), default=0)
    # Receipts without an artifact also consume a sequence number.
    if receipts.is_symlink():
        raise OSError("receipts file must not be a symlink")
    try:
        fd = os.open(receipts, os.O_RDONLY | _SAFE_READ_FLAGS)
    except FileNotFoundError:
        return seq + 1
    with os.fdopen(fd, encoding="utf-8") as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise OSError("not a regular receipts file")
        for line in source:
            try:
                n = json.loads(line)["seq"]
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
            if type(n) is int:
                seq = max(seq, n)
    return seq + 1


def _read_spill(path: str) -> bytes:
    # The handle comes from the trusted host envelope, but the file could have
    # disappeared or changed since the host returned. Never follow a symlink.
    if Path(path).is_symlink():
        raise OSError("spill file must not be a symlink")
    with os.fdopen(os.open(path, os.O_RDONLY | _SAFE_READ_FLAGS), "rb") as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise OSError("not a regular spill file")
        limit = 4 * _SPILL_CAP + 4096  # UTF-8 bytes plus the host's marker
        data = source.read(limit + 1)
        if len(data) > limit:
            raise OSError("spill file exceeds host size bound")
        return data


def _stage_artifact(directory: Path, data: bytes) -> Path:
    # Write evidence before optional inference without assigning a sequence or
    # holding the receipt lock. An abandoned operation leaves private evidence.
    fd, filename = mkstemp(prefix=".evidence-", suffix=".pending", dir=directory)
    path = Path(filename)
    try:
        with os.fdopen(fd, "wb") as target:
            target.write(data)
    except (OSError, ValueError):
        with suppress(OSError):
            path.unlink()
        raise
    return path


@contextmanager
def _receipt_lock(directory: Path) -> Iterator[None]:
    try:
        import fcntl
    except ImportError as exc:
        raise OSError("receipt locking requires fcntl.flock") from exc
    path = directory / ".receipts.lock"
    if path.is_symlink():
        raise OSError("receipt lock must not be a symlink")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | _SAFE_READ_FLAGS, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("receipt lock must be a regular file")
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # releases the flock on this independently opened descriptor


def _append_receipt(path: Path, row: dict[str, Any]) -> None:
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags, 0o600), "a", encoding="utf-8", newline="\n") as target:
        if not stat.S_ISREG(os.fstat(target.fileno()).st_mode):
            raise OSError("not a regular receipts file")
        target.write(_json(row) + "\n")


def _publish_receipt(directory: Path, staged: Path | None, row: dict[str, Any],
                     storage_errors: list[str]) -> str | None:
    # Keep recoverable evidence even if the lock or numbered publication fails.
    artifact = str(staged) if staged is not None else None
    try:
        with _receipt_lock(directory):
            receipts = directory / "receipts.jsonl"
            seq = _next_sequence(directory, receipts)
            if staged is not None:
                path = directory / f"{seq:04d}.log"
                try:
                    staged.replace(path)
                except OSError as exc:
                    storage_errors.append(f"Could not publish terminal artifact ({type(exc).__name__}).")
                else:
                    artifact = str(path)
            _append_receipt(receipts, {**row, "seq": seq, "artifact": artifact,
                                       "complete": row["complete"] if artifact else "unknown"})
    except (OSError, ValueError) as exc:
        storage_errors.append(f"Could not write terminal receipt ({type(exc).__name__}).")
    return artifact


def _try_digest(rt: Any, *, session_id: str | None, command: str, exit_code: int,
                expect: str | None, output: str) -> tuple[dict[str, Any] | None, str | None, str | None]:
    try:
        from . import digest as summarizer

        try:
            # The numbered path is assigned at receipt publication so a slow
            # completion does not stall other receipts. Do not send a temp path.
            summary = summarizer.digest(rt, session_id=session_id, command=command, exit_code=exit_code,
                                        expect=expect, output=output, artifact=None)
        except summarizer.DigestError as exc:
            return None, exc.model, str(exc)
        return summary, getattr(summary, "model", None), None
    except Exception as exc:
        return None, None, f"Digest failed ({type(exc).__name__})."


def _preview(output: str, inline: int, head_lines: int, tail_lines: int) -> str:
    lines = output.splitlines(keepends=True)
    head = "".join(lines[:head_lines])
    tail_start = max(head_lines, len(lines) - tail_lines)
    tail = "".join(lines[tail_start:])
    if len(head) + len(tail) == len(output) and len(output) > inline:
        # If both line windows overlap, keep both ends rather than pasting a
        # whole oversized line (or all lines of a short but wide result).
        head = output[:inline // 2]
        tail = output[len(output) - (inline - len(head)):]
    elif len(head) + len(tail) > inline:
        left = min(len(head), max(inline // 2, inline - len(tail)))
        head = head[:left]
        tail = tail[len(tail) - (inline - left):]
    omitted = len(output) - len(head) - len(tail)
    if omitted <= 0:
        return head + tail
    return f"{head}\n[... {omitted} chars omitted ...]\n{tail}"


def _finish(rt: Any, *, host: dict[str, Any], session_id: str | None, command: str, cwd: str | None,
            expect: str | None, timeout: int, duration: float, mode: str, directory: Path | None,
            storage_errors: list[str], inline: int, head_lines: int, tail_lines: int, passthrough: int) -> dict[str, Any]:
    output = host.get("output")
    output = output if isinstance(output, str) else ""
    status = _classify(host, output)
    code = host.get("exit_code")
    total = host.get("output_total_chars")
    output_chars = max(len(output), total) if type(total) is int else len(output)
    spill = host.get("full_output_path")
    truncated = bool(spill or host.get("truncation_note") or output_chars > len(output) or _HOST_TRUNCATION.search(output))
    interrupted = status in ("timeout", "interrupted")
    complete = "partial" if truncated or (interrupted and output) else (
        "yes" if status == "completed" and isinstance(host.get("output"), str) else "unknown"
    )

    evidence = output
    staged = None
    if directory is not None:
        try:
            directory.mkdir(mode=0o700, exist_ok=True)
            if directory.is_symlink():
                raise OSError("execute storage must not be a symlink")
        except (OSError, ValueError) as exc:
            directory = None
            storage_errors.append(f"Could not access execute storage ({type(exc).__name__}).")
    if directory is not None:
        data = None
        if isinstance(spill, str) and spill:
            try:
                data = _read_spill(spill)
            except (OSError, ValueError) as exc:
                storage_errors.append(f"Could not copy terminal spill ({type(exc).__name__}); kept inline output if possible.")
        if data is not None:
            evidence = data.decode("utf-8", errors="replace")
            output_chars = max(output_chars, len(evidence))
            if interrupted or "[spill capped at 5,000,000 chars]" in evidence or (
                type(total) is int and total > _SPILL_CAP
            ):
                complete = "partial"
            elif status != "completed" or type(total) is not int or len(evidence) != total:
                complete = "unknown"  # host redaction can change the length
            else:
                complete = "yes"
        try:
            staged = _stage_artifact(directory, data if data is not None else output.encode("utf-8"))
        except (OSError, ValueError) as exc:
            storage_errors.append(f"Could not store terminal artifact ({type(exc).__name__}).")

    summary, digest_model, digest_error = None, None, None
    if status == "completed" and mode == "luna" and (passthrough == 0 or output_chars > passthrough):
        assert isinstance(code, int)  # guaranteed by _classify
        summary, digest_model, digest_error = _try_digest(
            rt, session_id=session_id, command=command, exit_code=code, expect=expect, output=evidence,
        )

    artifact = None
    if directory is not None:
        artifact = _publish_receipt(directory, staged, {
            "ts": datetime.now(timezone.utc).isoformat(), "command": _receipt_command(rt.ctx, command), "cwd": cwd,
            "timeout_s": timeout, "status": status, "exit_code": code, "duration_s": duration,
            "output_chars": output_chars, "complete": complete,
            "mode": mode, "digest_model": digest_model, "digest_error": digest_error,
        }, storage_errors)

    if status != "completed":
        result = {**host, "status": status}
    else:
        result = {"exit_code": code, "duration_s": duration}
        if summary is not None:
            result.update(digest=summary, output_chars=output_chars, artifact=artifact)
        elif mode != "direct" and output_chars > inline:
            result.update(output=_preview(output, inline, head_lines, tail_lines), output_chars=output_chars,
                          artifact=artifact)
        else:
            result["output"] = output
            if truncated:
                result["artifact"] = artifact
        if digest_error:
            result["digest_error"] = digest_error
            log.warning("Execute digest unavailable: %s", digest_error)
    if storage_errors:
        result["storage_error"] = " ".join(storage_errors)
        log.warning("%s", result["storage_error"])
    return result


def install(ctx: Any, rt: Any) -> None:
    def handler(args: dict[str, Any], **kw: Any) -> str:
        dispatched = False
        try:
            session_id = kw.get("session_id")
            caller = rt.caller(session_id)
            if caller.harness.tools is None:
                return _json({"error": "execute is not available in the stock native harness; use Hermes terminal."})
            if not _terminal_enabled(caller.agent):
                return _json({"error": "execute requires the host terminal tool to be enabled for the live calling agent."})

            command, cwd, expect = args.get("command"), args.get("cwd"), args.get("expect")
            if not isinstance(command, str):
                return _json({"error": "command must be a string."})
            requested = args.get("timeout_s", rt.settings.get("execute.default_timeout_s", 120))
            if type(requested) is not int or requested < 1:
                return _json({"error": "timeout_s must be a positive integer."})
            maximum = min(int(rt.settings.get("execute.max_timeout_s", 86400)), _foreground_limit())
            outer = _outer_deadline()
            if outer is not None:
                maximum = min(maximum, math.floor(outer - 60))
            if maximum < 1:
                return _json({"error": "No positive foreground timeout fits the configured limits.", "hint": _HINT})
            timeout = min(requested, maximum)
            mode = caller.harness.execute
            limits = {
                key: max(0, int(rt.settings.get(f"execute.{setting}", default)))
                for key, setting, default in (("inline", "inline_chars", 6000), ("head_lines", "head_lines", 20),
                                              ("tail_lines", "tail_lines", 40), ("passthrough", "passthrough_chars", 2000))
            }
            params = {"command": command, "background": False, "timeout": timeout}
            if cwd is not None:
                params["workdir"] = cwd
            started = time.monotonic()
            try:
                dispatch_tool = ctx.dispatch_tool
                dispatched = True
                raw = dispatch_tool("terminal", params, task_id=kw.get("task_id"), session_id=session_id)
                host = json.loads(raw)
                if not isinstance(host, dict):
                    raise ValueError("Terminal result is not an object")
            except Exception as exc:
                if not dispatched:
                    raise
                log.warning("Could not receive a terminal result (%s). %s", type(exc).__name__, _UNKNOWN_OUTCOME)
                host = {"error": _UNKNOWN_OUTCOME}
            duration = time.monotonic() - started

            storage_errors: list[str] = []
            sid = caller.session_id or session_id
            try:
                directory = rt.session_dir(sid) / "exec"
            except Exception as exc:
                directory = None
                storage_errors.append(f"Could not access session storage ({type(exc).__name__}).")
            result = _finish(rt, host=host, session_id=sid, command=command, cwd=cwd, expect=expect,
                             timeout=timeout, duration=duration, mode=mode, directory=directory,
                             storage_errors=storage_errors, **limits)
            if timeout < requested:
                result["timeout_clamped_to"] = timeout
                # A non-completed host envelope can carry its own hint.
                if "hint" in result:
                    result["timeout_hint"] = _HINT
                else:
                    result["hint"] = _HINT
            return _json(result)
        except Exception as exc:
            explanation = _UNKNOWN_OUTCOME if dispatched else "No terminal dispatch was made."
            log.warning("Execute callback failed (%s). %s", type(exc).__name__, explanation)
            return _json({"error": f"execute could not report a terminal result. {explanation}"})

    ctx.register_tool(name="execute", toolset="freehand", handler=handler, schema={
        "name": "execute", "description": _DESCRIPTION,
        "parameters": {"type": "object", "required": ["command"], "properties": {
            "command": {"type": "string"}, "timeout_s": {"type": "integer", "minimum": 1},
            "cwd": {"type": "string"},
            "expect": {"type": "string", "description": "What you need from the output. Only used when the output is large enough to be digested."},
        }},
    })
