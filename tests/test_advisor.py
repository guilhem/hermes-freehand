"""Offline tests of the tool as registered with Hermes."""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from agent.auxiliary_task_config import session_auxiliary_scope
from agent.plugin_llm import PluginLlmCompleteResult, PluginLlmUsage, _extract_usage


def test_missing_route_resolver_refuses_before_charging(runtime, monkeypatch):
    monkeypatch.setitem(sys.modules, 'agent.auxiliary_task_config', None)
    result = json.loads(runtime.ctx.tool['handler']({'question': 'Which?'}, session_id='root'))
    assert result['error'] == 'advisor_unconfigured'
    assert not runtime.ledger.reservations and not runtime.ctx.llm.calls


class FakeLedger:
    def __init__(self) -> None:
        self.parents = {"child-a": "root", "child-b": "root"}
        self.reservations: dict[str, set[str]] = defaultdict(set)
        self.usage: list[tuple[str, str, dict[str, Any]]] = []

    def root_of(self, session_id: str) -> str:
        return self.parents.get(session_id, session_id)

    def reserve_consult(self, root_session_id: str, limit: int, request_id: str) -> tuple[bool, int]:
        requests = self.reservations[root_session_id]
        if request_id in requests:
            return True, len(requests)
        if len(requests) >= limit:
            return False, len(requests)
        requests.add(request_id)
        return True, len(requests)

    def consults_used(self, root_session_id: str) -> int:
        return len(self.reservations[root_session_id])

    def add_usage(self, session_id: str, kind: str, **kwargs: Any) -> None:
        self.usage.append((session_id, kind, kwargs))


class FakeLLM:
    def __init__(self) -> None:
        self.calls: list[tuple[list[dict[str, str]], dict[str, Any]]] = []
        self.result = PluginLlmCompleteResult(
            text="  Keep option A.\n\n- Rationale: café\n", provider="openrouter",
            model="advisor-model", agent_id="default",
            usage=PluginLlmUsage(input_tokens=42, output_tokens=7, total_tokens=49,
                                 cache_read_tokens=8, cache_write_tokens=2),
        )

    def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> PluginLlmCompleteResult:
        self.calls.append((messages, kwargs))
        return self.result


class FakeContext:
    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd
        self.llm = FakeLLM()
        self.tool: dict[str, Any] = {}
        self.auxiliary: dict[str, Any] = {}

    def session_cwd(self) -> str:
        return str(self.cwd)

    def register_tool(self, name: str, toolset: str, schema: dict, handler: Any) -> None:
        self.tool = {"name": name, "toolset": toolset, "schema": schema, "handler": handler}

    def register_auxiliary_task(self, key: str, **kwargs: Any) -> None:
        self.auxiliary = {"key": key, **kwargs}


class FakeSettings(dict):
    def reload(self) -> None:
        pass


class FakeRuntime:
    def __init__(self, cwd: Path) -> None:
        self.ctx = FakeContext(cwd)
        self.ledger = FakeLedger()
        self.settings = FakeSettings()
        self.allowed = True
        self.model = "caller-model"

    def caller(self, session_id: str | None = None, *, model: str | None = None,
               provider: str | None = None) -> SimpleNamespace:
        return SimpleNamespace(
            session_id=session_id, model=model or self.model, provider=provider,
            parent_session_id=self.ledger.parents.get(session_id) if session_id is not None else None,
            depth=1, agent=None,
            harness=SimpleNamespace(advisor=self.allowed),
        )


@pytest.fixture
def runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeRuntime:
    from freehand import advisor

    monkeypatch.setenv("TERMINAL_ENV", "local")
    rt = FakeRuntime(tmp_path)
    advisor.install(rt.ctx, rt)
    return rt


def consult(rt: FakeRuntime, *, session_id: str | None = "child-a",
            route: dict | None = None, **args: Any) -> dict:
    if route is None:
        route = {"provider": "openrouter", "model": "advisor-model"}
    with session_auxiliary_scope({"freehand_advisor": route}):
        return json.loads(rt.ctx.tool["handler"]({"question": "Which option?", **args}, session_id=session_id))


def test_registers_tool_and_auxiliary_task_without_default_model(runtime: FakeRuntime) -> None:
    tool = runtime.ctx.tool
    assert tool["name"] == tool["schema"]["name"] == "consult_advisor"
    assert tool["toolset"] == "freehand"
    parameters = tool["schema"]["parameters"]
    assert parameters["required"] == ["question"]
    assert list(parameters["properties"]) == ["question", "context", "alternatives", "constraints", "files"]
    auxiliary = runtime.ctx.auxiliary
    assert auxiliary["key"] == "freehand_advisor"
    assert not (auxiliary.get("defaults") or {}).get("model")
    assert not auxiliary.get("inherit_from")


def test_harness_refuses_before_reservation(runtime: FakeRuntime) -> None:
    runtime.allowed = False
    assert consult(runtime)["error"] == "advisor_not_allowed"
    assert not runtime.ledger.reservations
    assert not runtime.ctx.llm.calls


@pytest.mark.parametrize("route", [
    {},
    {"provider": "auto", "model": ""},
    {"provider": " AUTO ", "model": "advisor-model"},
    {"provider": "openrouter", "model": " AUTO "},
    {"provider": "openrouter", "model": None},
    {"provider": "openrouter"},
    {"model": "advisor-model"},
])
def test_unconfigured_route_never_falls_back(runtime: FakeRuntime, route: dict) -> None:
    result = consult(runtime, route=route)
    assert result["error"] == "advisor_unconfigured"
    assert "auxiliary.freehand_advisor" in result["hint"]
    assert not runtime.ledger.reservations
    assert not runtime.ctx.llm.calls


def test_same_model_is_refused_even_on_a_different_provider(runtime: FakeRuntime) -> None:
    result = consult(runtime, route={"provider": "openrouter", "model": " caller-model "})
    assert result["error"] == "advisor_same_model"
    assert not runtime.ledger.reservations
    assert not runtime.ctx.llm.calls


def test_unknown_session_cannot_spend(runtime: FakeRuntime) -> None:
    assert consult(runtime, session_id=None)["error"] == "advisor_session_unknown"
    assert not runtime.ledger.reservations
    assert not runtime.ctx.llm.calls


def test_zero_budget_exhausted_without_a_model_call(runtime: FakeRuntime) -> None:
    runtime.settings["advisor.max_consults"] = 0
    assert consult(runtime) == {"error": "advisor_budget_exhausted", "used": 0, "limit": 0}
    assert not runtime.ctx.llm.calls


def test_failed_call_stays_reserved(runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime.settings["advisor.max_consults"] = 1
    at_dispatch = []

    def fail(messages: list[dict[str, str]], **kwargs: Any) -> PluginLlmCompleteResult:
        at_dispatch.append(runtime.ledger.consults_used("root"))
        raise TimeoutError("provider timed out")

    monkeypatch.setattr(runtime.ctx.llm, "complete", fail)
    assert consult(runtime)["error"] == "advisor_failed"
    assert at_dispatch == [1]
    assert runtime.ledger.consults_used("root") == 1
    assert consult(runtime) == {"error": "advisor_budget_exhausted", "used": 1, "limit": 1}
    assert not runtime.ledger.usage


def test_root_budget_pools_distinct_children(runtime: FakeRuntime) -> None:
    runtime.settings["advisor.max_consults"] = 2
    assert consult(runtime, session_id="child-a")["consults_used"] == 1
    assert consult(runtime, session_id="child-b")["consults_used"] == 2
    assert consult(runtime, session_id="child-a") == {"error": "advisor_budget_exhausted", "used": 2, "limit": 2}
    assert list(runtime.ledger.reservations) == ["root"]
    assert len(runtime.ctx.llm.calls) == 2


def test_completion_uses_owned_task_records_usage_and_preserves_reply(runtime: FakeRuntime) -> None:
    runtime.settings.update({"advisor.max_output_tokens": 350, "advisor.timeout_s": 12})
    result = consult(runtime, session_id="child-b", constraints=["One week"],
                     alternatives=["A", "B"], context="Known facts")
    assert result == {
        "advice": runtime.ctx.llm.result.text, "model": "advisor-model", "consults_used": 1,
        "consults_limit": 5, "usage": {
            "input_tokens": 42, "output_tokens": 7, "total_tokens": 49,
            "cache_read_tokens": 8, "cache_write_tokens": 2, "cost_usd": None,
        }, "files_attached": [], "notes": [],
    }
    [(messages, kwargs)] = runtime.ctx.llm.calls
    assert kwargs == {"task": "freehand_advisor", "max_tokens": 350, "timeout": 12, "purpose": "advisor"}
    assert [row["role"] for row in messages] == ["system", "user"]
    assert messages[1]["content"] == (
        "## Question\nWhich option?\n\n## Context\nKnown facts\n\n## Alternatives\n- A\n- B\n\n## Constraints\n- One week"
    )
    [(session_id, kind, usage)] = runtime.ledger.usage
    assert (session_id, kind) == ("child-b", "advisor")
    assert usage == {
        "model": "advisor-model", "provider": "openrouter", "input_tokens": 32,
        "output_tokens": 7, "cache_read_tokens": 8, "cache_write_tokens": 2, "cost_usd": None,
    }


@pytest.mark.parametrize("provider, raw, expected_input", [
    ("anthropic", {"input_tokens": 42, "cache_read_input_tokens": 5,
                    "cache_creation_input_tokens": 3, "output_tokens": 7}, 42),
    ("AnThRoPiC-vertex", {"input_tokens": 42, "cache_read_input_tokens": 5,
                           "cache_creation_input_tokens": 3, "output_tokens": 7}, 42),
    ("openai-codex", {"prompt_tokens": 42, "cache_read_tokens": 5,
                       "cache_write_tokens": 3, "completion_tokens": 7}, 34),
])
def test_digest_and_advisor_record_identical_facade_usage(
    runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch, provider: str, raw: dict, expected_input: int,
) -> None:
    from freehand import digest

    completion = runtime.ctx.llm.result
    completion.usage = _extract_usage(SimpleNamespace(usage=raw))
    completion.provider = provider  # must take precedence over the configured OpenRouter route
    monkeypatch.setattr(runtime.ctx.llm, "complete_structured", lambda **kw: SimpleNamespace(
        parsed={"summary": "facts", "facts": [], "errors": [], "needs_attention": []},
        model=completion.model, provider=completion.provider, usage=completion.usage,
    ), raising=False)

    advice = consult(runtime)
    assert advice["usage"]["input_tokens"] == 42  # the public envelope remains the facade's raw report
    digest.digest(runtime, session_id="child-a", command="make test", exit_code=0,
                  expect=None, output="evidence", artifact=None)
    row = {"provider": provider, "model": "advisor-model", "cost_usd": None,
           "input_tokens": expected_input, "cache_read_tokens": 5, "cache_write_tokens": 3, "output_tokens": 7}
    assert runtime.ledger.usage == [("child-a", "advisor", row), ("child-a", "digest", row)]


def test_advisor_uses_configured_provider_when_result_has_no_provider(runtime: FakeRuntime) -> None:
    runtime.ctx.llm.result.provider = ""
    result = consult(runtime, route={"provider": "anthropic", "model": "advisor-model"})
    assert "advice" in result and result["notes"] == []
    _, _, row = runtime.ledger.usage[0]
    assert row["provider"] == "anthropic" and row["input_tokens"] == 42


def test_advisor_records_raw_usage_with_note_when_normalizer_unavailable(
    runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "freehand.digest", None)
    result = consult(runtime)
    assert result["advice"] == runtime.ctx.llm.result.text
    assert any("raw token counters" in note for note in result["notes"])
    assert runtime.ledger.usage == [("child-a", "advisor", {
        "provider": "openrouter", "model": "advisor-model", "cost_usd": None,
        "input_tokens": 42, "cache_read_tokens": 8, "cache_write_tokens": 2, "output_tokens": 7,
    })]


@pytest.mark.parametrize("served_model", ["caller-model", "main-agent-fallback"])
def test_unexpected_served_model_is_counted_but_not_presented_as_advice(
    runtime: FakeRuntime, served_model: str,
) -> None:
    runtime.settings["advisor.max_consults"] = 1
    runtime.ctx.llm.result.model = served_model
    result = consult(runtime)
    assert result["error"] == "advisor_model_mismatch"
    assert result["model"] == served_model
    assert result["configured_model"] == "advisor-model"
    assert result["consults_used"] == 1
    assert result["usage_recorded"] is True
    assert "advice" not in result
    assert runtime.ledger.usage[0][2]["model"] == served_model
    assert consult(runtime, session_id="child-b") == {"error": "advisor_budget_exhausted", "used": 1, "limit": 1}
    assert len(runtime.ctx.llm.calls) == 1


def test_attachments_are_utf8_fenced_and_placed_last(runtime: FakeRuntime) -> None:
    whole = runtime.ctx.cwd / "whole.txt"
    whole.write_bytes(b"byte:\xff\n```\n")
    ranged = runtime.ctx.cwd / "ranged.txt"
    ranged.write_text("exclude-before\nsecond\nthird\nexclude-after\n", encoding="utf-8")
    result = consult(runtime, files=[str(whole), "ranged.txt:2-3"], constraints=["C"],
                     alternatives=["A"], context="F")
    message = runtime.ctx.llm.calls[0][0][1]["content"]
    headings = [line for line in message.splitlines() if line.startswith("## ")]
    assert headings == ["## Question", "## Context", "## Alternatives", "## Constraints", "## Files"]
    assert f'"{whole}" (lines 1-2)\n````\nbyte:�\n```\n````' in message
    assert f'"{ranged}" (lines 2-3)\n```\nsecond\nthird\n```' in message
    assert "exclude-before" not in message and "exclude-after" not in message
    assert [file["path"] for file in result["files_attached"]] == [str(whole), str(ranged)]
    assert result["notes"] == []


def test_actual_host_read_deny_rule_blocks_symlink(runtime: FakeRuntime) -> None:
    restricted = runtime.ctx.cwd / ".env"
    restricted.write_text("refused contents", encoding="utf-8")
    (runtime.ctx.cwd / "alias.txt").symlink_to(restricted)
    result = consult(runtime, files=["alias.txt"])
    assert result["files_attached"] == []
    assert len(result["notes"]) == 1
    assert "alias.txt" in result["notes"][0] and "Access denied" in result["notes"][0]
    assert "refused contents" not in runtime.ctx.llm.calls[0][0][1]["content"]


def test_unavailable_read_guard_does_not_read_file(runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch) -> None:
    (runtime.ctx.cwd / "sample.txt").write_text("unchecked contents", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "agent.file_safety", None)
    result = consult(runtime, files=["sample.txt"])
    assert result["files_attached"] == []
    assert len(result["notes"]) == 1
    assert "sample.txt" in result["notes"][0] and "safety" in result["notes"][0]
    assert "unchecked contents" not in runtime.ctx.llm.calls[0][0][1]["content"]


def test_shared_character_cap_reports_partial_and_skipped_files(runtime: FakeRuntime) -> None:
    runtime.settings["advisor.max_file_chars"] = 6
    for name, text in [("first.txt", "é猫\n"), ("partial.txt", "β7890"), ("skipped.txt", "skip this")]:
        (runtime.ctx.cwd / name).write_text(text, encoding="utf-8")
    result = consult(runtime, files=["first.txt", "partial.txt", "skipped.txt"])
    files = result["files_attached"]
    assert [Path(file["path"]).name for file in files] == ["first.txt", "partial.txt"]
    assert [file["chars"] for file in files] == [3, 3]
    assert [file["truncated"] for file in files] == [False, True]
    assert len(result["notes"]) == 2
    assert "partial.txt" in result["notes"][0] and "truncated" in result["notes"][0]
    assert "skipped.txt" in result["notes"][1] and "cap" in result["notes"][1]
    message = runtime.ctx.llm.calls[0][0][1]["content"]
    assert "é猫\n" in message and "β78\n" in message
    assert "90" not in message and "skip this" not in message


def test_long_lines_can_be_skipped_without_affecting_the_cap(runtime: FakeRuntime) -> None:
    runtime.settings["advisor.max_file_chars"] = 4
    (runtime.ctx.cwd / "long.txt").write_text("L" * 20000 + "\nend\nother\n", encoding="utf-8")
    result = consult(runtime, files=["long.txt:2-2"])
    assert result["notes"] == []
    assert result["files_attached"][0]["chars"] == 4
    assert not result["files_attached"][0]["truncated"]
    message = runtime.ctx.llm.calls[0][0][1]["content"]
    assert "end\n" in message and "other" not in message and "LLL" not in message


def test_invalid_ranges_and_unavailable_files_are_reported(runtime: FakeRuntime) -> None:
    (runtime.ctx.cwd / "short.txt").write_text("one\ntwo\n", encoding="utf-8")
    result = consult(runtime, files=["short.txt:0-2", "missing.txt", "short.txt:3-4", "short.txt:2-5"])
    assert [file["start_line"] for file in result["files_attached"]] == [2]
    assert [file["end_line"] for file in result["files_attached"]] == [2]
    assert len(result["notes"]) == 4
    for note, fragment in zip(result["notes"], ["short.txt:0-2", "missing.txt", "short.txt:3-4", "short.txt:2-5"]):
        assert fragment in note


def test_remote_terminal_paths_are_not_read_on_the_host(runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch) -> None:
    host_file = runtime.ctx.cwd / "sample.txt"
    host_file.write_text("host-only contents", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    result = consult(runtime, files=[str(host_file)])
    assert result["files_attached"] == []
    assert len(result["notes"]) == 1
    assert "local terminal" in result["notes"][0]
    assert "host-only contents" not in runtime.ctx.llm.calls[0][0][1]["content"]


def test_configuration_only_remote_backend_blocks_attachments(
    runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch, _isolated_home: Path,
) -> None:
    monkeypatch.delenv("TERMINAL_ENV")
    (_isolated_home / "config.yaml").write_text("terminal:\n  backend: docker\n", encoding="utf-8")
    host_file = runtime.ctx.cwd / "sample.txt"
    host_file.write_text("harmless local fixture contents", encoding="utf-8")
    result = consult(runtime, files=[str(host_file)])
    assert result["files_attached"] == []
    assert len(result["notes"]) == 1
    assert "local terminal" in result["notes"][0]
    assert "harmless local fixture contents" not in runtime.ctx.llm.calls[0][0][1]["content"]
    assert "TERMINAL_ENV" not in os.environ


@pytest.mark.parametrize("policy, attached", [({"TERMINAL_ENV": "local"}, True), ({}, False)])
def test_bound_terminal_policy_is_authoritative(
    runtime: FakeRuntime, _isolated_home: Path, policy: dict[str, str], attached: bool,
) -> None:
    from terminal_backends.terminal_scope import reset_terminal_scope, set_terminal_scope

    (_isolated_home / "config.yaml").write_text("terminal:\n  backend: docker\n", encoding="utf-8")
    host_file = runtime.ctx.cwd / "sample.txt"
    host_file.write_text("harmless local fixture contents", encoding="utf-8")
    token = set_terminal_scope(policy)
    try:
        result = consult(runtime, files=[str(host_file)])
    finally:
        reset_terminal_scope(token)
    message = runtime.ctx.llm.calls[0][0][1]["content"]
    assert bool(result["files_attached"]) is attached
    assert ("harmless local fixture contents" in message) is attached
