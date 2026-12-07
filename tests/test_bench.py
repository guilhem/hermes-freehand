import json
import subprocess
from pathlib import Path

import pytest

from bench import report, run


def test_plan_interleaves_variants_for_each_task_and_rotates_each_round():
    assert list(run.plan(["t1", "t2"], ["native", "a1"], 2)) == [
        (1, "t1", "native"), (1, "t1", "a1"),
        (1, "t2", "native"), (1, "t2", "a1"),
        (2, "t1", "a1"), (2, "t1", "native"),
        (2, "t2", "a1"), (2, "t2", "native"),
    ]


@pytest.mark.parametrize(("stdout", "stderr", "expected"), [
    ("greeting\nSession:        20261207_014203_abc123\nDuration: 2s\n", "", "20261207_014203_abc123"),
    ("Session:        local-short\nMessages: 2\n", "Session: local-full-with-suffix\n", "local-full-with-suffix"),
    ("early Session: fake\n\x1b[2mSession:\x1b[0m root-id\r\n", "", "root-id"),
    ("Session: invalid words\n", "", None),
    ("Session:\nDuration: 2s\n", "", None),
])
def test_parse_session_id(stdout, stderr, expected):
    assert run.parse_session_id(stdout, stderr) == expected


def usage_fields(calls, uncached, cached, output):
    return dict(calls=calls, input_tokens=uncached, cache_read_tokens=cached, output_tokens=output)


def usage_node(session, parent, **kinds):
    return {"session_id": session, "parent_session_id": parent,
            "own": {"by_kind": kinds, "agents": 1, "by_model": {}}}


class Stub:
    def __init__(self):
        self.calls = []
        self.config = {run.FORCE_KEY: "executor", run.ENGINE_KEY: "custom"}
        self.error = None
        self.fail_engine_change = False
        self.tree = [
            usage_node("root-id", None, agent=usage_fields(2, 100, 25, 30), digest=usage_fields(1, 10, 0, 4)),
            usage_node("child-id", "root-id", agent=usage_fields(3, 30, 2, 6), advisor=usage_fields(1, 4, 2, 1)),
            usage_node("deep-id", "child-id", agent=usage_fields(1, 1, 1, 1), digest=usage_fields(1, 3, 1, 1)),
        ]

    def __call__(self, cmd, *, cwd=None, timeout=None):
        self.calls.append((cmd, cwd, timeout))
        if cmd[:3] == ["hermes", "-p", "fhbench"]:
            match cmd[3:]:
                case ["config", "get", key, "--json"]:
                    if key not in self.config:
                        return subprocess.CompletedProcess(cmd, 2, "", f"Config key not set: {key}\n")
                    return subprocess.CompletedProcess(cmd, 0, json.dumps(self.config[key]), "note on stderr")
                case ["config", "set", key, value]:
                    if self.fail_engine_change and key == run.ENGINE_KEY and value != "custom":
                        raise RuntimeError("could not set engine")
                    self.config[key] = value
                case ["chat", "-q", "Complete the fixture."]:
                    assert (cwd / "ready").is_file()
                    assert timeout == 14
                    assert self.config == {run.FORCE_KEY: "native", run.ENGINE_KEY: "compressor"}
                    if self.error:
                        raise self.error
                    return subprocess.CompletedProcess(cmd, 0, "Chat answer\nSession:        root-id\n", "gateway note\n")
                case ["freehand", "usage", "--json", "--session", "root-id"]:
                    return subprocess.CompletedProcess(cmd, 0, json.dumps(self.tree), "")
                case _:
                    pytest.fail(f"Unexpected Hermes command: {cmd}")
        elif cmd == ["bash", "-eu", "-c", "touch ready"]:
            assert list(cwd.iterdir()) == []
            (cwd / "ready").touch()
        elif cmd == ["bash", "-eu", "-c", "test -f ready"]:
            assert (cwd / "ready").is_file()
        else:
            pytest.fail(f"Unexpected command: {cmd}")
        return subprocess.CompletedProcess(cmd, 0, "", "")


@pytest.fixture
def cli_args(tmp_path):
    task_path = tmp_path / "fixture.json"
    task_path.write_text(json.dumps({
        "name": "fixture", "prompt": "Complete the fixture.", "setup": "touch ready",
        "verify": "test -f ready", "timeout_s": 14,
    }))
    return ["--profile", "fhbench", "--variants", "native", "--tasks", str(task_path),
            "--out", str(tmp_path / "out")]


@pytest.mark.parametrize("error", [RuntimeError("chat crashed"), KeyboardInterrupt()])
def test_restores_original_config_after_exception(cli_args, error):
    stub = Stub()
    original = stub.config.copy()
    stub.error = error
    with pytest.raises(type(error)):
        run.main(cli_args, runner=stub)
    assert stub.config == original


def test_restores_after_partial_variant_write(cli_args):
    stub = Stub()
    original = stub.config.copy()
    stub.fail_engine_change = True
    with pytest.raises(RuntimeError, match="could not set engine"):
        run.main(cli_args, runner=stub)
    assert stub.config == original


def test_result_line_buckets_and_log(cli_args):
    stub = Stub()
    stub.config.clear()
    assert run.main(cli_args, runner=stub) == 0
    assert stub.config == {run.FORCE_KEY: "", run.ENGINE_KEY: "compressor"}
    out = Path(cli_args[-1])
    lines = (out / "results.jsonl").read_text().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["timestamp"].endswith("+00:00")
    assert (row["round"], row["task"], row["variant"]) == (1, "fixture", "native")
    assert row["passed"] is True and row["timed_out"] is False
    assert row["wall_s"] >= 0 and row["session_id"] == "root-id"
    assert row["agents"] == 3 and row["usage_tree"] == stub.tree
    assert row["tokens"] == {
        "root_agent": usage_fields(2, 100, 25, 30),
        "sub_agents": usage_fields(4, 31, 3, 7),
        "digest": usage_fields(2, 13, 1, 5),
        "advisor": usage_fields(1, 4, 2, 1),
    }
    log = (out / "logs/1-fixture-native.log").read_text()
    assert "Chat answer\n" in log and "gateway note\n" in log
    assert all(not cwd.exists() for _, cwd, _ in stub.calls if cwd is not None)


def test_timeout_keeps_partial_log_and_does_not_guess_session(cli_args):
    stub = Stub()
    stub.error = subprocess.TimeoutExpired("chat", 14, output=b"partial\n", stderr=b"warning\n")
    assert run.main(cli_args, runner=stub) == 0
    out = Path(cli_args[-1])
    row = json.loads((out / "results.jsonl").read_text())
    assert row["timed_out"] and row["passed"]
    assert row["session_id"] is None and row["tokens"] is None
    assert not any(cmd[3:5] == ["freehand", "usage"] for cmd, _, _ in stub.calls)
    log = (out / "logs/1-fixture-native.log").read_text()
    assert "partial\n" in log and "warning\n" in log


def test_refuses_default_before_running_commands(cli_args, capsys):
    cli_args[1] = "default"
    with pytest.raises(SystemExit) as exc:
        run.main(cli_args, runner=lambda *a, **k: pytest.fail("must not execute"))
    assert exc.value.code == 2
    assert "--allow-default" in capsys.readouterr().err


def test_dry_run_creates_nothing(cli_args, capsys):
    cli_args[3] = "native,a1"
    assert run.main(cli_args + ["--dry-run"], runner=lambda *a, **k: pytest.fail("must not execute")) == 0
    text = capsys.readouterr().out
    assert text.index("Round 1 / fixture / native") < text.index("Round 1 / fixture / a1")
    assert "hermes -p fhbench chat -q 'Complete the fixture.'" in text
    assert "bash -eu -c 'test -f ready'" in text
    assert f"hermes -p fhbench config set {run.FORCE_KEY} prompt=freehand,tools=native,execute=direct" in text
    assert "hermes -p fhbench freehand usage --json --session '<session-id>'" in text
    assert not Path(cli_args[-1]).exists()


def test_report_per_task_and_overall_counts_missing_usage_separately(cli_args, capsys):
    stub = Stub()
    run.main(cli_args, runner=stub)
    source = Path(cli_args[-1]) / "results.jsonl"
    row = json.loads(source.read_text())
    row["wall_s"] = 2.0
    second = row | {"task": "another", "passed": False, "wall_s": 6.0, "tokens": None}
    source.write_text(json.dumps(row) + "\n" + json.dumps(second) + "\n")
    assert report.main([str(source)]) == 0
    text = capsys.readouterr().out
    assert "## another" in text and "## fixture" in text
    assert "| native | 1 | 0 | 0.0% | 6.00 | — | — | — | — | — | — |" in text
    assert "## Overall" in text
    assert "| native | 2 | 1 | 50.0% | 4.00 | 179.0 | 17.3% | 43.0 | 41.0 | 19.0 | 9.0 |" in text


def test_appending_preserves_existing_trial_and_log(cli_args):
    stub = Stub()
    run.main(cli_args, runner=stub)
    run.main(cli_args, runner=stub)
    out = Path(cli_args[-1])
    rows = (out / "results.jsonl").read_text().splitlines()
    assert [json.loads(row)["round"] for row in rows] == [1, 2]
    assert sorted(log.name for log in (out / "logs").iterdir()) == [
        "1-fixture-native.log", "2-fixture-native.log",
    ]


def test_empty_ledger_keeps_pass_but_does_not_count_zero_usage(cli_args):
    stub = Stub()
    stub.tree = []
    run.main(cli_args, runner=stub)
    row = json.loads((Path(cli_args[-1]) / "results.jsonl").read_text())
    assert row["passed"] and row["session_id"] == "root-id"
    assert row["usage_tree"] == [] and row["tokens"] is None and row["agents"] is None


@pytest.mark.parametrize("name", ["log-analysis", "bug-fix", "rename-refactor", "long-wait"])
def test_shipped_fixture_is_deterministic_and_verifiable(tmp_path, name):
    task = run.load_tasks(str(run.HERE / "tasks" / f"{name}.json"))[name]
    work, duplicate = tmp_path / "work", tmp_path / "duplicate"
    work.mkdir()
    duplicate.mkdir()
    for directory in (work, duplicate):
        setup = run.command(run.shell(task["setup"]), cwd=directory, timeout=5)
        assert setup.returncode == 0, setup.stderr
    def snapshot(directory):
        return {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    assert snapshot(work) == snapshot(duplicate)
    verify = run.shell(task["verify"])
    assert run.command(verify, cwd=work, timeout=5).returncode != 0

    if name == "log-analysis":
        lines = (work / "service.log").read_text().splitlines()
        assert len(lines) == 20_000
        from collections import Counter
        counts = Counter(line.split()[2] for line in lines if line.split()[1] == "ERROR")
        [top] = counts.most_common(1)
        (work / "answer.txt").write_text(
            f"error_lines={sum(counts.values())}\ndistinct_error_codes={len(counts)}\n"
            f"most_common_error_code={top[0]}\nmost_common_error_count={top[1]}\n"
        )
    elif name == "bug-fix":
        package = work / "parcels" / "__init__.py"
        package.write_text(package.read_text().replace("items // capacity", "(items + capacity - 1) // capacity"))
    elif name == "rename-refactor":
        for path in work.rglob("*.py"):
            path.write_text(path.read_text().replace("normalize_label", "clean_label"))
    else:
        # Exercise the verifier without sleeping in the test suite.
        assert "sleep 75\n" in (work / "build_result.sh").read_text()
        for path in ("result.txt", "answer.txt"):
            (work / path).write_text("status=ready batch=731\n")
    result = run.command(verify, cwd=work, timeout=5)
    assert result.returncode == 0, result.stderr
