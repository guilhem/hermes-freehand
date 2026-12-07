#!/usr/bin/env python3
"""Run Freehand ablations using a dedicated Hermes profile."""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
import shlex
import subprocess
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORCE_KEY = "plugins.entries.hermes-freehand.settings.harness.force"
ENGINE_KEY = "context.engine"
CONFIG_DEFAULTS = {FORCE_KEY: "", ENGINE_KEY: "compressor"}
CONTROL_TIMEOUT_S = 60
FIELDS = ("input_tokens", "cache_read_tokens", "output_tokens", "calls")
BUCKETS = ("root_agent", "sub_agents", "digest", "advisor")
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_SESSION_LINE = re.compile(r"[ \t]*Session:[ \t]+([A-Za-z0-9][A-Za-z0-9_.:-]*)[ \t]*")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]*")


def command(args, *, cwd=None, timeout=None):
    return subprocess.run(args, cwd=cwd, timeout=timeout, capture_output=True,
                          encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)


def plan(tasks, variants, rounds, *, start=1):
    variants = tuple(variants)
    for number in range(start, start + rounds):
        offset = (number - 1) % len(variants)
        order = variants[offset:] + variants[:offset]
        for task in tasks:
            for variant in order:
                yield number, task, variant


def parse_session_id(stdout, stderr=""):
    # The gateway writes the canonical ID to stderr. A stdout footer may carry
    # only a short resume prefix, which the Freehand ledger does not resolve.
    for output in (stderr, stdout):
        for line in reversed(_ANSI.sub("", output).splitlines()):
            if match := _SESSION_LINE.fullmatch(line):
                return match[1]
    return None


def shell(snippet):
    return ["bash", "-eu", "-c", snippet]


def config_get(hermes, key):
    return [*hermes, "config", "get", key, "--json"]


def config_set(hermes, key, value):
    return [*hermes, "config", "set", key, value]


def usage_command(hermes, session_id):
    return [*hermes, "freehand", "usage", "--json", "--session", session_id]


def error_text(result):
    return (result.stderr or result.stdout).strip() or f"exit {result.returncode}"


def read_config(runner, hermes, key):
    reply = runner(config_get(hermes, key), timeout=CONTROL_TIMEOUT_S)
    if reply.returncode:
        if f"Config key not set: {key}" in error_text(reply):
            return CONFIG_DEFAULTS[key]
        raise RuntimeError(f"Cannot read {key}: {error_text(reply)}")
    value = json.loads(reply.stdout)
    if value is None:
        return CONFIG_DEFAULTS[key]
    if not isinstance(value, str):
        raise ValueError(f"Expected a string for {key}, got {type(value).__name__}")
    return value


def write_config(runner, hermes, key, value):
    reply = runner(config_set(hermes, key, value), timeout=CONTROL_TIMEOUT_S)
    if reply.returncode:
        raise RuntimeError(f"Cannot set {key}: {error_text(reply)}")
    if read_config(runner, hermes, key) != value:
        raise RuntimeError(f"Read-back mismatch for {key}")


@contextmanager
def restore_profile(runner, hermes):
    original = {key: read_config(runner, hermes, key) for key in CONFIG_DEFAULTS}
    failure = None
    try:
        yield
    except BaseException as exc:
        failure = exc
        raise
    finally:
        restore_errors = []
        for key, value in original.items():
            try:
                write_config(runner, hermes, key, value)
            except BaseException as exc:
                exc.add_note(f"While restoring {key}; manual restoration may be needed.")
                restore_errors.append(exc)
        if restore_errors:
            errors = ([failure] if failure is not None else []) + restore_errors
            raise BaseExceptionGroup("Could not fully restore the profile", errors) from None


def settings(variant):
    return {FORCE_KEY: variant["force"], ENGINE_KEY: variant["engine"]}


def summarize_usage(tree, session_id):
    if not isinstance(tree, list) or not any(node["session_id"] == session_id for node in tree):
        raise ValueError("No ledger tree for this session")
    totals = {bucket: dict.fromkeys(FIELDS, 0) for bucket in BUCKETS}
    for node in tree:
        own = node["own"]["by_kind"]
        agent_bucket = "root_agent" if node["session_id"] == session_id else "sub_agents"
        for kind, bucket in (("agent", agent_bucket), ("digest", "digest"), ("advisor", "advisor")):
            if kind in own:
                for field in FIELDS:
                    totals[bucket][field] += own[kind][field]
    return totals, len(tree)


def fetch_usage(runner, hermes, session_id):
    tree = None
    if session_id is None:
        return None, None, None, "No session ID in chat output"
    try:
        reply = runner(usage_command(hermes, session_id), timeout=CONTROL_TIMEOUT_S)
        if reply.returncode:
            return None, None, None, error_text(reply)
        tree = json.loads(reply.stdout)
        tokens, agents = summarize_usage(tree, session_id)
        return tree, tokens, agents, None
    except (subprocess.TimeoutExpired, ValueError, TypeError, KeyError) as exc:
        return tree, None, None, str(exc)


def decode(output):
    return output.decode("utf-8", errors="replace") if isinstance(output, bytes) else output or ""


def run_trial(runner, hermes, number, task, name, variant, timeout, log):
    with tempfile.TemporaryDirectory(prefix="freehand-bench-") as temp:
        cwd = Path(temp)
        setup = runner(shell(task["setup"]), cwd=cwd, timeout=task["timeout_s"])
        if setup.returncode:
            raise RuntimeError(f"Setup failed for {task['name']}: {error_text(setup)}")
        for key, value in settings(variant).items():
            write_config(runner, hermes, key, value)

        timestamp = datetime.now(timezone.utc).isoformat()
        start = time.monotonic()
        timed_out = False
        try:
            chat = runner([*hermes, "chat", "-q", task["prompt"]], cwd=cwd, timeout=timeout)
            stdout, stderr, chat_exit = chat.stdout, chat.stderr, chat.returncode
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout, stderr, chat_exit = decode(exc.stdout), decode(exc.stderr), None
        wall_s = time.monotonic() - start
        with log.open("x", encoding="utf-8") as handle:
            handle.write(stdout)
            if stderr:
                handle.write(("\n--- stderr ---\n" if stdout else "") + stderr)
        session_id = parse_session_id(stdout, stderr)
        if "this gateway cannot preserve caller cwd" in stderr:
            raise RuntimeError(f"Gateway did not preserve the trial working directory; see {log}")

        try:
            verified = runner(shell(task["verify"]), cwd=cwd, timeout=task["timeout_s"])
            verify_exit = verified.returncode
        except subprocess.TimeoutExpired:
            verify_exit = None
        tree, tokens, agents, usage_error = fetch_usage(runner, hermes, session_id)
        return {
            "timestamp": timestamp, "round": number, "task": task["name"], "variant": name,
            "passed": verify_exit == 0, "timed_out": timed_out, "wall_s": wall_s,
            "session_id": session_id, "tokens": tokens, "agents": agents, "usage_tree": tree,
            "usage_error": usage_error, "chat_exit_code": chat_exit, "verify_exit_code": verify_exit,
        }


def print_plan(hermes, trials, tasks, variants, timeout, out):
    print(f"Dry run: {len(trials)} trial(s) → {out}")
    for key in CONFIG_DEFAULTS:
        print(shlex.join(config_get(hermes, key)))
    for number, task_name, variant in trials:
        task = tasks[task_name]
        print(f"Round {number} / {task_name} / {variant} (chat timeout {timeout or task['timeout_s']}s)")
        print(f"  cd '<workdir>' && {shlex.join(shell(task['setup']))}")
        for key, value in settings(variants[variant]).items():
            print("  " + shlex.join(config_set(hermes, key, value)))
            print("  " + shlex.join(config_get(hermes, key)))
        print(f"  cd '<workdir>' && {shlex.join([*hermes, 'chat', '-q', task['prompt']])}")
        print(f"  cd '<workdir>' && {shlex.join(shell(task['verify']))}")
        print("  " + shlex.join(usage_command(hermes, "<session-id>")))
    print("Finally restore the saved profile settings:")
    for key in CONFIG_DEFAULTS:
        print(shlex.join(config_set(hermes, key, f"<original {key}>")))
        print(shlex.join(config_get(hermes, key)))


def positive_seconds(value):
    seconds = float(value)
    if seconds <= 0 or not math.isfinite(seconds):
        raise ValueError("expected a finite positive timeout")
    return seconds


def load_tasks(pattern):
    tasks = {}
    for path in sorted(glob.glob(pattern, recursive=True)):
        task = json.loads(Path(path).read_text(encoding="utf-8"))
        for key in ("name", "prompt", "setup", "verify"):
            if not isinstance(task[key], str) or not task[key].strip():
                raise ValueError(f"{path}: {key} must be a nonempty string")
        name = task["name"]
        if not _NAME.fullmatch(name) or name in tasks:
            raise ValueError(f"{path}: invalid or duplicate task name {name!r}")
        if type(task["timeout_s"]) not in (int, float):
            raise ValueError(f"{path}: timeout_s must be a number")
        positive_seconds(task["timeout_s"])
        tasks[name] = task
    if not tasks:
        raise ValueError(f"No task files matched {pattern!r}")
    return tasks


def first_round(out):
    """Append new rounds without overwriting even a log with no JSONL row yet."""
    last = 0
    results = out / "results.jsonl"
    if results.exists():
        with results.open(encoding="utf-8") as handle:
            last = max((json.loads(line)["round"] for line in handle if line.strip()), default=0)
    for log in (out / "logs").glob("*.log"):
        number = log.name.partition("-")[0]
        if number.isascii() and number.isdecimal():
            last = max(last, int(number))
    return last + 1


def main(argv=None, *, runner=command):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--variants", help="Comma-separated names (default: all)")
    parser.add_argument("--tasks", default=str(HERE / "tasks" / "*.json"), metavar="GLOB")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("bench-results"), metavar="DIR")
    parser.add_argument("--timeout", type=positive_seconds, metavar="S", help="Override each trial's chat timeout")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-default", action="store_true")
    args = parser.parse_args(argv)
    if not args.profile.strip():
        parser.error("--profile cannot be empty")
    if args.profile.strip().casefold() == "default" and not args.allow_default:
        parser.error("The default profile is blocked; use a dedicated profile or pass --allow-default")
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")

    try:
        variants = json.loads((HERE / "variants.json").read_text(encoding="utf-8"))
        names = args.variants.split(",") if args.variants is not None else list(variants)
        if len(set(names)) != len(names) or any(name not in variants for name in names):
            raise ValueError(f"--variants must list distinct names from {', '.join(variants)}")
        tasks = load_tasks(args.tasks)
        trials = list(plan(tasks, names, args.rounds, start=first_round(args.out)))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))

    hermes = ["hermes", "-p", args.profile]
    if args.dry_run:
        print_plan(hermes, trials, tasks, variants, args.timeout, args.out)
        return 0

    logs = args.out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with restore_profile(runner, hermes), (args.out / "results.jsonl").open("a", encoding="utf-8") as output:
        for number, task_name, variant in trials:
            task = tasks[task_name]
            log = logs / f"{number}-{task_name}-{variant}.log"
            row = run_trial(runner, hermes, number, task, variant, variants[variant],
                            args.timeout or task["timeout_s"], log)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            outcome = "pass" if row["passed"] else "fail"
            note = f"; usage unavailable: {row['usage_error']}" if row["usage_error"] else ""
            if row["timed_out"]:
                note = "; chat timed out" + note
            print(f"{number} / {task_name} / {variant}: {outcome}{note}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
