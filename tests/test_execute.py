import builtins
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from freehand import digest, execute


CASES = [
    pytest.param({"output": "a\nb\nc\nd", "exit_code": 2, "error": None}, "completed", id="completed-nonzero"),
    pytest.param({"output": "", "exit_code": -1, "error": "Execution failed"}, "error", id="terminal-error"),
    pytest.param({"error": "Unknown tool: terminal"}, "error", id="registry-error"),
    pytest.param({"output": "", "exit_code": -1, "error": "Command denied", "status": "blocked"}, "blocked", id="blocked"),
    pytest.param({"output": "", "exit_code": -1, "error": "", "status": "pending_approval",
                  "approval_pending": True, "pattern_key": "rule"}, "pending_approval", id="approval"),
    pytest.param({"output": "", "exit_code": 124, "error": "Command timed out after 120 seconds"},
                 "timeout", id="timeout-error"),
    pytest.param({"output": "partial\n[Command timed out after 120s]", "exit_code": 124, "error": None},
                 "timeout", id="timeout-partial"),
    pytest.param({"output": "command chose this exit status", "exit_code": 124, "error": None},
                 "completed", id="command-exit-124"),
    pytest.param({"output": "Background process started", "session_id": "proc_1", "pid": 7,
                  "exit_code": 0, "error": None, "promoted_from_foreground": "Do NOT re-run it."},
                 "promoted_to_background", id="promotion"),
    pytest.param({"output": "partial", "exit_code": None, "error": None, "status": "yielded_to_background",
                  "session_id": "proc_2", "pid": 8}, "yielded_to_background", id="yield"),
]
PAYLOAD = {"summary": "facts", "facts": [], "errors": [], "needs_attention": []}


@pytest.fixture
def execute_env(tmp_path, monkeypatch):
    caller = SimpleNamespace(session_id="child", agent=SimpleNamespace(valid_tool_names={"terminal"}),
                             harness=SimpleNamespace(execute="luna", tools=("execute",)))
    dispatched, digested = [], []
    result = {"output": "example", "exit_code": 0, "error": None}

    def terminal(name, args, **kwargs):
        dispatched.append((name, args, kwargs))
        return json.dumps(result)

    def summarize(rt, **kwargs):
        digested.append(kwargs)
        return digest._DigestResult(PAYLOAD, "served-luna")

    hooks = {}
    from hermes_cli.plugins import PluginContext
    ctx = SimpleNamespace(redact_text=PluginContext.__new__(PluginContext).redact_text,
                          dispatch_tool=terminal,
                          register_tool=lambda **kwargs: hooks.update(kwargs))
    rt = SimpleNamespace(ctx=ctx, caller=lambda _: caller, session_dir=lambda _: tmp_path,
                         settings={"execute.passthrough_chars": 0})
    monkeypatch.setattr(digest, "digest", summarize)
    monkeypatch.setattr(execute, "_foreground_limit", lambda: 600)
    monkeypatch.setattr(execute, "_outer_deadline", lambda: 420)
    execute.install(ctx, rt)
    assert hooks["name"] == hooks["schema"]["name"] == "execute"
    assert hooks["toolset"] == "freehand"
    assert hooks["schema"]["parameters"]["required"] == ["command"]

    def call(command="printf ok", **args):
        return json.loads(hooks["handler"]({"command": command, **args}, task_id="child-task", session_id="child"))

    return SimpleNamespace(call=call, rt=rt, caller=caller, host_result=result, dispatched=dispatched,
                           digested=digested, exec_dir=tmp_path / "exec")


def receipts(env):
    return [json.loads(line) for line in (env.exec_dir / "receipts.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("host_result, status", CASES)
def test_host_outcomes_preserved_and_only_completion_digested(execute_env, host_result, status):
    env = execute_env
    env.host_result.clear()
    env.host_result.update(host_result)
    result = env.call(expect="exact error")
    assert len(env.dispatched) == 1
    assert receipts(env)[0]["status"] == status
    assert (env.exec_dir / "0001.log").read_text() == host_result.get("output", "")
    if status == "completed":
        assert len(env.digested) == 1
        assert env.digested[0]["expect"] == "exact error"
        assert result["digest"] == PAYLOAD
        assert receipts(env)[0]["digest_model"] == "served-luna"
    else:
        assert result == {**host_result, "status": status}
        assert not env.digested


def test_refuses_when_terminal_not_authorized_in_live_caller(execute_env):
    env = execute_env
    env.caller.agent.valid_tool_names = {"execute"}
    assert "terminal" in env.call()["error"]
    env.caller.agent = None
    assert "terminal" in env.call()["error"]
    assert not env.dispatched


@pytest.mark.parametrize("operator, foreground, outer, cap", [(500, 300, 600, 300), (240, 600, 420, 240),
                                                              (999, 600, 420, 360), (999, 600, None, 600)])
def test_timeout_clamp_and_terminal_kwargs(execute_env, monkeypatch, operator, foreground, outer, cap):
    env = execute_env
    env.rt.settings["execute.max_timeout_s"] = operator
    monkeypatch.setattr(execute, "_foreground_limit", lambda: foreground)
    monkeypatch.setattr(execute, "_outer_deadline", lambda: outer)
    result = env.call(timeout_s=1000, cwd="/chosen", expect="not forwarded")
    assert result["timeout_clamped_to"] == cap
    assert "TERMINAL_MAX_FOREGROUND_TIMEOUT" in result["hint"]
    assert "timeouts.tools.sequential_call" in result["hint"]
    assert env.dispatched == [("terminal", {"command": "printf ok", "background": False,
                                             "timeout": cap, "workdir": "/chosen"},
                               {"task_id": "child-task", "session_id": "child"})]
    assert receipts(env)[0]["timeout_s"] == cap


def test_impossibly_short_deadline_refuses_before_dispatch(execute_env, monkeypatch):
    monkeypatch.setattr(execute, "_outer_deadline", lambda: 60)
    assert "timeout" in execute_env.call()["error"].lower()
    assert not execute_env.dispatched


def test_host_config_reads_sequential_or_batch_and_respects_disabled(monkeypatch):
    from hermes_cli import config

    monkeypatch.setattr(config, "load_config_readonly", lambda: {})
    monkeypatch.delenv("HERMES_CONCURRENT_TOOL_TIMEOUT_S", raising=False)
    assert execute._outer_deadline() == 420
    knobs = {"concurrent_batch": 800}
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"timeouts": {"tools": knobs}})
    assert execute._outer_deadline() == 800
    knobs["sequential_call"] = 720
    assert execute._outer_deadline() == 720
    knobs["sequential_call"] = 0
    assert execute._outer_deadline() is None


def test_concurrent_receipts_own_one_monotonic_artifact_each(execute_env):
    env = execute_env
    env.caller.harness.execute = "direct"
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda i: env.call(command=f"command-{i}"), range(30)))
    rows = receipts(env)
    assert [row["seq"] for row in rows] == list(range(1, 31))
    assert {row["command"] for row in rows} == {f"command-{i}" for i in range(30)}
    for row in rows:
        assert Path(row["artifact"]).name == f"{row['seq']:04d}.log"
        assert Path(row["artifact"]).read_bytes() == b"example"
        assert set(row) == {"ts", "seq", "command", "cwd", "timeout_s", "status", "exit_code", "duration_s",
                            "output_chars", "complete", "artifact", "mode", "digest_model", "digest_error"}
        assert row["complete"] == "yes"
    assert all(set(result) == {"exit_code", "output", "duration_s"} for result in results)


def test_copies_spill_and_direct_exposes_path(execute_env, tmp_path):
    env = execute_env
    env.caller.harness.execute = "direct"
    spill = tmp_path / "spill.log"
    raw = "beginning\r\nmiddle é\r\nend".encode()
    spill.write_bytes(raw)
    env.host_result.update(output="head\ntail", full_output_path=str(spill), truncation_note="head+tail",
                           output_total_chars=len(raw.decode()))
    result = env.call()
    assert result["output"] == "head\ntail"
    assert Path(result["artifact"]).read_bytes() == raw
    assert receipts(env)[0]["complete"] == "yes"


def test_capped_spill_is_partial(execute_env, tmp_path):
    env = execute_env
    spill = tmp_path / "spill.log"
    spill.write_text("long text\n... [spill capped at 5,000,000 chars] ...\n")
    env.host_result.update(full_output_path=str(spill), output_total_chars=5_001_000)
    result = env.call()
    assert Path(result["artifact"]).read_text() == spill.read_text()
    assert env.digested[0]["output"] == spill.read_text()
    assert receipts(env)[0]["complete"] == "partial"


def test_missing_spill_retains_exact_inline_evidence(execute_env, tmp_path):
    env = execute_env
    env.caller.harness.execute = "direct"
    env.host_result.update(full_output_path=str(tmp_path / "absent"), output="truncated\r\nλ")
    result = env.call()
    assert result["storage_error"]
    assert Path(result["artifact"]).read_bytes() == env.host_result["output"].encode()
    assert receipts(env)[0]["complete"] == "partial"
    assert len(env.dispatched) == 1


def test_storage_failure_does_not_change_command_outcome(execute_env):
    env = execute_env
    env.exec_dir.write_text("not a directory")
    result = env.call()
    assert result["exit_code"] == 0
    assert result["digest"] == PAYLOAD
    assert result["artifact"] is None
    assert result["storage_error"]
    assert len(env.dispatched) == 1


def test_receipts_symlink_not_read_or_appended(execute_env, tmp_path):
    env = execute_env
    unrelated = tmp_path / "unrelated.jsonl"
    unrelated.write_text('{"seq":99999}\n')
    env.exec_dir.mkdir()
    (env.exec_dir / "receipts.jsonl").symlink_to(unrelated)
    result = env.call()
    assert result["storage_error"]
    assert not list(env.exec_dir.glob("*.log"))
    assert unrelated.read_text() == '{"seq":99999}\n'


def test_exec_symlink_does_not_redirect_writes(execute_env, tmp_path):
    env = execute_env
    unrelated_dir = tmp_path / "other"
    unrelated_dir.mkdir()
    env.exec_dir.symlink_to(unrelated_dir, target_is_directory=True)
    result = env.call()
    assert result["storage_error"]
    assert not list(unrelated_dir.iterdir())


def test_capture_threshold_and_head_tail(execute_env):
    env = execute_env
    env.caller.harness.execute = "capture"
    env.rt.settings.update({"execute.inline_chars": 10, "execute.head_lines": 1, "execute.tail_lines": 1})
    env.host_result["output"] = "123456789Ω"
    assert env.call()["output"] == env.host_result["output"]
    env.host_result["output"] = "head\nthis is the middle\ntail"
    result = env.call()
    assert result["output"].startswith("head") and result["output"].endswith("tail")
    assert "middle" not in result["output"]
    assert result["output_chars"] == len(env.host_result["output"])
    assert Path(result["artifact"]).read_text() == env.host_result["output"]
    assert not env.digested


def test_capture_keeps_a_large_single_line_bounded(execute_env):
    env = execute_env
    env.caller.harness.execute = "capture"
    env.rt.settings["execute.inline_chars"] = 80
    env.host_result["output"] = "beginning-" + "x" * 200_000 + "-end"
    result = env.call()
    assert len(result["output"]) < 200
    assert result["output"].startswith("beginning-") and result["output"].endswith("-end")


def test_luna_passthrough_threshold_and_zero_override(execute_env):
    env = execute_env
    env.rt.settings["execute.passthrough_chars"] = 7
    assert env.call()["output"] == "example"
    assert not env.digested
    env.host_result["output"] += "!"
    assert env.call()["digest"] == PAYLOAD
    env.host_result["output"] = ""
    env.rt.settings["execute.passthrough_chars"] = 0
    assert env.call()["digest"] == PAYLOAD
    assert len(env.digested) == 2


def test_digest_failure_falls_back_to_capture_shape(execute_env, monkeypatch):
    env = execute_env

    def fail(*args, **kwargs):
        raise digest.DigestError("Malformed JSON", model="served-luna")

    monkeypatch.setattr(digest, "digest", fail)
    assert (result := env.call())["output"] == "example"
    assert result["digest_error"] == "Malformed JSON"
    assert receipts(env)[0]["digest_error"] == "Malformed JSON"
    assert receipts(env)[0]["digest_model"] == "served-luna"
    assert len(env.dispatched) == 1


@pytest.mark.parametrize("interrupted", [True, False])
def test_exit_130_uses_interrupt_marker_from_real_host_formatter(execute_env, interrupted):
    from tools.terminal_tool_result import finalize_foreground_result

    env = execute_env
    output = "partial\n[Command interrupted]" if interrupted else "intentional exit"
    host = json.loads(finalize_foreground_result(
        command="printf test", result={"output": output, "returncode": 130, "hermes_interrupted": interrupted},
        env=SimpleNamespace(), env_type="local", effective_task_id="child-task",
        task_id="child-task", session_id="child", session_key="child", workdir=None,
        command_cwd=None, approval_note=None,
    ))
    assert host["exit_code"] == 130 and host["error"] is None
    assert "hermes_interrupted" not in host
    env.host_result.clear()
    env.host_result.update(host)
    result = env.call()
    row, = receipts(env)
    assert len(env.dispatched) == 1
    assert result["exit_code"] == 130
    if interrupted:
        assert result == {**host, "status": "interrupted"}
        assert row["status"] == "interrupted" and row["complete"] == "partial"
        assert not env.digested
    else:
        assert row["status"] == "completed" and result["digest"] == PAYLOAD


def test_stock_native_refuses_even_with_terminal_enabled(execute_env):
    env = execute_env
    env.caller.harness.tools = None
    assert "native" in env.call()["error"].lower()
    assert not env.dispatched and not env.exec_dir.exists()


def test_original_command_only_goes_to_terminal_not_receipt(execute_env):
    env = execute_env
    fixture_value = "synthetic-command-fixture-0987654"
    command = f"curl -H 'Authorization: Bearer {fixture_value}' https://example.invalid"
    env.call(command=command)
    assert env.dispatched[0][1]["command"] == command
    assert fixture_value not in receipts(env)[0]["command"]


def test_receipt_scrubs_opaque_bearers_and_urls_without_corrupting_prose(execute_env):
    env = execute_env
    token = 'abcdefghijklmno1234567890'
    command = f"echo 'bearer of bad news; πBEARER {token} https://demo.invalid/?access_token={token}'"
    env.call(command=command)
    persisted = receipts(env)[0]['command']
    assert token not in persisted and 'bearer of bad news' in persisted


def test_unavailable_redactor_records_only_hash_and_length(execute_env, monkeypatch):
    env = execute_env
    command = "printf synthetic-fallback-fixture"
    monkeypatch.delattr(env.rt.ctx, "redact_text")
    env.call(command=command)
    assert env.dispatched[0][1]["command"] == command
    row, = receipts(env)
    assert row["command"] == {"sha256": sha256(command.encode()).hexdigest(), "chars": len(command)}
    assert command not in (env.exec_dir / "receipts.jsonl").read_text()


def test_digest_import_failure_preserves_exit_output_and_receipt(execute_env, monkeypatch):
    env = execute_env
    original_import = builtins.__import__

    def without_digest(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 1 and "digest" in (fromlist or ()):
            raise ImportError("optional digest unavailable")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", without_digest)
    env.host_result["exit_code"] = 23
    result = env.call()
    assert result["exit_code"] == 23 and result["output"] == "example"
    assert "ImportError" in result["digest_error"]
    row, = receipts(env)
    assert row["exit_code"] == 23 and row["digest_error"] == result["digest_error"]
    assert not env.digested


def test_bad_terminal_result_reports_one_dispatch_not_execution_attempts(execute_env, monkeypatch):
    env = execute_env
    calls = []

    def bad(*a, **k):
        calls.append(a)
        return "not a terminal envelope"

    monkeypatch.setattr(env.rt.ctx, "dispatch_tool", bad)
    result = env.call()
    assert len(calls) == 1
    assert "one dispatch" in result["error"] and "attempt count are unknown" in result["error"]
    assert "do not rerun automatically" in result["error"]
    assert "was not retried" not in result["error"]


def test_config_read_error_still_honors_outer_deadline(monkeypatch):
    from agent import tool_executor
    from hermes_cli import config
    monkeypatch.delattr(tool_executor, '_resolve_sequential_tool_timeout')
    monkeypatch.setattr(config, 'load_config_readonly', lambda: (_ for _ in ()).throw(OSError()))
    monkeypatch.setenv('HERMES_CONCURRENT_TOOL_TIMEOUT_S', '75')
    assert execute._outer_deadline() == 75


def test_unavailable_foreground_bound_refuses_not_promotes(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'tools.terminal_tool', None)
    assert execute._foreground_limit() == 0


def test_config_nan_falls_through_but_env_nan_disables_deadline(monkeypatch):
    from agent.tool_executor import _resolve_sequential_tool_timeout
    from hermes_cli import config
    monkeypatch.setattr(config, 'load_config_readonly', lambda: {'timeouts': {'tools': {'sequential_call': float('nan')}}})
    monkeypatch.setenv('HERMES_CONCURRENT_TOOL_TIMEOUT_S', 'nan')
    assert execute._outer_deadline() == _resolve_sequential_tool_timeout() is None


def test_deadline_clamps_extreme_settings_like_host(monkeypatch):
    from agent.deadline import MAX_SAFE_TIMEOUT_S
    from agent.tool_executor import _resolve_sequential_tool_timeout
    from hermes_cli import config

    for configured in (MAX_SAFE_TIMEOUT_S * 2, float("inf")):
        monkeypatch.setattr(config, "load_config_readonly", lambda: {"timeouts": {"tools": {"sequential_call": configured}}})
        assert execute._outer_deadline() == _resolve_sequential_tool_timeout() == MAX_SAFE_TIMEOUT_S


def test_deadline_fallback_retains_config_and_platform_cap(monkeypatch):
    from agent.deadline import MAX_SAFE_TIMEOUT_S
    from hermes_cli import config

    original_import = builtins.__import__

    def without_resolver(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "agent.tool_executor" and "_resolve_sequential_tool_timeout" in (fromlist or ()):
            raise ImportError("older host")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", without_resolver)
    knobs = {"concurrent_batch": float("inf")}
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"timeouts": {"tools": knobs}})
    assert execute._outer_deadline() == MAX_SAFE_TIMEOUT_S
    knobs["sequential_call"] = 0
    assert execute._outer_deadline() is None


def test_failed_publication_retains_staged_evidence(execute_env, monkeypatch):
    def unavailable(_):
        raise OSError("lock unavailable")

    env = execute_env
    monkeypatch.setattr(execute, "_receipt_lock", unavailable)
    result = env.call()
    assert result["exit_code"] == 0 and result["storage_error"]
    assert Path(result["artifact"]).read_bytes() == b"example"
    assert not (env.exec_dir / "receipts.jsonl").exists()


def test_allocation_and_append_hold_real_flock_across_installs(execute_env, monkeypatch):
    import fcntl

    env = execute_env
    env.caller.harness.execute = "direct"
    registration = {}
    separate_ctx = SimpleNamespace(dispatch_tool=env.rt.ctx.dispatch_tool,
                                   register_tool=lambda **kwargs: registration.update(kwargs))
    execute.install(separate_ctx, env.rt)
    second_handler = registration["handler"]
    take_seq = execute._next_sequence
    append = execute._append_receipt
    flock_calls = []
    real_flock = fcntl.flock

    def observed_flock(fd, operation):
        if operation == fcntl.LOCK_EX:
            flock_calls.append(fd)
        return real_flock(fd, operation)

    monkeypatch.setattr(fcntl, "flock", observed_flock)

    def verify_locked(directory):
        path = directory / ".receipts.lock"
        with path.open("rb") as contender, pytest.raises(BlockingIOError):
            real_flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def checked_seq(directory, receipt):
        verify_locked(directory)
        return take_seq(directory, receipt)

    def checked_append(receipt, row):
        verify_locked(receipt.parent)
        append(receipt, row)

    monkeypatch.setattr(execute, "_next_sequence", checked_seq)
    monkeypatch.setattr(execute, "_append_receipt", checked_append)

    def invoke(i):
        if i % 2:
            return env.call(command=f"first-{i}")
        return json.loads(second_handler({"command": f"second-{i}"}, task_id="child-task", session_id="child"))

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(invoke, range(16)))
    assert all(result["exit_code"] == 0 and "storage_error" not in result for result in results)
    assert [row["seq"] for row in receipts(env)] == list(range(1, 17))
    assert len(flock_calls) == 16


def test_slow_digest_does_not_hold_receipt_lock(execute_env, monkeypatch):
    env = execute_env
    entered, release = Event(), Event()

    def summarize(rt, *, expect, **kw):
        if expect == "slow":
            entered.set()
            assert release.wait(5)
        return digest._DigestResult(PAYLOAD, "served-luna")

    monkeypatch.setattr(digest, "digest", summarize)
    with ThreadPoolExecutor(max_workers=2) as pool:
        slow = pool.submit(env.call, command="slow command", expect="slow")
        try:
            assert entered.wait(5)
            fast = pool.submit(env.call, command="fast command").result(timeout=3)
            assert fast["digest"] == PAYLOAD
            assert [row["command"] for row in receipts(env)] == ["fast command"]
        finally:
            release.set()
        assert slow.result()["digest"] == PAYLOAD
    assert [row["seq"] for row in receipts(env)] == [1, 2]
