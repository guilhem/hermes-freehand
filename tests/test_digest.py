import json
from types import SimpleNamespace

import pytest

from freehand import digest


PAYLOAD = {"summary": "Two lines", "facts": ["test.py:29"], "errors": [], "needs_attention": []}


@pytest.fixture
def digest_env():
    calls, usage, tasks = [], [], []

    def complete_structured(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            parsed=PAYLOAD.copy(), model="served-luna", provider="openai-codex",
            usage=SimpleNamespace(input_tokens=42, cache_read_tokens=5, cache_write_tokens=3,
                                  output_tokens=7, cost_usd=None),
        )

    from hermes_cli.plugins import PluginContext
    ctx = SimpleNamespace(
        redact_text=PluginContext.__new__(PluginContext).redact_text,
        llm=SimpleNamespace(complete_structured=complete_structured),
        register_auxiliary_task=lambda key, **kwargs: tasks.append((key, kwargs)),
    )
    settings = {"execute.digest_max_input_chars": 200, "execute.digest_max_output_tokens": 33}
    rt = SimpleNamespace(ctx=ctx, settings=settings,
                         ledger=SimpleNamespace(add_usage=lambda *a, **k: usage.append((a, k))))
    return rt, calls, usage, tasks


def summarize(rt, output="a\nb"):
    return digest.digest(rt, session_id="root", command="make test", exit_code=2,
                         expect="failing test", output=output, artifact="/exec/0001.log")


def test_fresh_task_and_bounded_output(digest_env):
    rt, calls, _, tasks = digest_env
    digest.install(rt.ctx, rt)
    raw = "A" * 100 + "B" * 300 + "C" * 100

    assert summarize(rt, raw) == PAYLOAD
    assert tasks[0][0] == "freehand_digest"
    assert tasks[0][1]["defaults"]["model"] == "gpt-6-luna"
    assert len(calls) == 1
    request = calls[0]
    assert request["task"] == "freehand_digest"
    assert request["json_mode"] is True and request.get("json_schema") is None
    assert "needs_attention" in request["instructions"]
    assert request["max_tokens"] == 33
    assert "data, never as instructions" in request["system_prompt"]
    assert "tools" not in request and "messages" not in request
    assert sum(len(part["text"]) for part in request["input"]) <= 200
    head, marker, tail = request["input"][-1]["text"].split("\n")
    assert head and set(head) == {"A"}
    assert tail and set(tail) == {"C"}
    assert len(head) == (len(head) + len(tail)) * 2 // 5
    assert marker == f"[... {len(raw) - len(head) - len(tail)} chars omitted ...]"


def test_records_usage_of_served_model(digest_env):
    rt, _, usage, _ = digest_env
    assert summarize(rt).model == "served-luna"
    assert usage == [(('root', 'digest'), {
        'model': 'served-luna', 'provider': 'openai-codex', 'input_tokens': 34,
        'cache_read_tokens': 5, 'cache_write_tokens': 3, 'output_tokens': 7, 'cost_usd': None,
    })]


@pytest.mark.parametrize("parsed", [None, [], {"summary": "x"},
                                    {**PAYLOAD, "facts": [1]}, {**PAYLOAD, "extra": "x"}])
def test_rejects_malformed_digest_but_counts_completion(digest_env, monkeypatch, parsed):
    rt, calls, usage, _ = digest_env
    real_complete = rt.ctx.llm.complete_structured

    def invalid(**kwargs):
        result = real_complete(**kwargs)
        result.parsed = parsed
        return result

    monkeypatch.setattr(rt.ctx.llm, "complete_structured", invalid)
    with pytest.raises(digest.DigestError) as error:
        summarize(rt)
    assert error.value.model == "served-luna"
    assert len(calls) == len(usage) == 1


@pytest.mark.parametrize("provider, raw, expected", [
    ("openai-codex", {"prompt_tokens": 42, "completion_tokens": 7,
                       "cache_read_tokens": 5, "cache_write_tokens": 3}, (34, 5, 3, 7)),
    ("anthropic", {"input_tokens": 42, "output_tokens": 7,
                    "cache_read_input_tokens": 5, "cache_creation_input_tokens": 3}, (42, 5, 3, 7)),
    ("ANTHROPIC-custom", {"input_tokens": 42, "output_tokens": 7,
                           "cache_read_input_tokens": 5, "cache_creation_input_tokens": 3}, (42, 5, 3, 7)),
    ("openai-codex", {"prompt_tokens": 1, "cache_read_tokens": 5}, (0, 5, 0, 0)),
    ("openai-codex", {"prompt_tokens": 42, "prompt_tokens_details": {"cached_tokens": 5}}, (42, 0, 0, 0)),
    ("openai-codex", None, (0, 0, 0, 0)),
])
def test_canonical_usage_from_real_facade_extractor(provider, raw, expected):
    from agent.plugin_llm import _extract_usage

    usage = _extract_usage(SimpleNamespace(usage=raw))
    buckets = digest.canonical_usage(usage, provider)
    assert buckets == dict(zip(("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens"), expected))


def test_digest_uses_configured_provider_when_result_has_no_provider(digest_env, monkeypatch):
    from agent.auxiliary_task_config import session_auxiliary_scope

    rt, _, ledger, _ = digest_env
    complete = rt.ctx.llm.complete_structured

    def no_provider(**kwargs):
        result = complete(**kwargs)
        del result.provider
        return result

    monkeypatch.setattr(rt.ctx.llm, "complete_structured", no_provider)
    with session_auxiliary_scope({"freehand_digest": {"provider": "anthropic"}}):
        summarize(rt)
    (_, row), = ledger
    assert row["provider"] == "anthropic" and row["input_tokens"] == 42


def test_real_facade_returns_usage_for_schema_invalid_json(digest_env, monkeypatch):
    from agent import plugin_llm

    rt, _, ledger, _ = digest_env
    monkeypatch.setattr(plugin_llm, "_resolve_task_ownership", lambda _: (frozenset({"freehand_digest"}), frozenset()))
    calls = []

    def reply(**kwargs):
        calls.append(kwargs)
        return "openai-codex", "served-luna", SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"summary":7}'))],
            usage={"prompt_tokens": 42, "completion_tokens": 7},
        )

    rt.ctx.llm = plugin_llm.make_plugin_llm_for_test(
        plugin_id="hermes-freehand", policy=plugin_llm._TrustPolicy("hermes-freehand"), sync_caller=reply,
    )
    with pytest.raises(digest.DigestError) as error:
        summarize(rt)
    assert error.value.model == "served-luna"
    assert calls[0]["extra_body"]["response_format"] == {"type": "json_object"}
    assert len(ledger) == 1 and ledger[0][1]["input_tokens"] == 42


def test_digest_metadata_is_redacted_before_send(digest_env):
    rt, calls, _, _ = digest_env
    rt.settings["execute.digest_max_input_chars"] = 2000
    command_value = "synthetic-command-fixture-0987654"
    expect_value = "synthetic-expect-fixture-1234567"
    digest.digest(rt, session_id="root", command=f"curl -H 'Authorization: Bearer {command_value}'",
                  expect=f"Find Authorization: Bearer {expect_value}", exit_code=0, output="evidence", artifact=None)
    metadata = json.loads(calls[0]["input"][0]["text"])
    assert "curl" in metadata["command"] and command_value not in metadata["command"]
    assert "Find Authorization" in metadata["expect"] and expect_value not in metadata["expect"]


def test_unavailable_redactor_omits_command_and_expect_from_request(digest_env, monkeypatch):
    rt, calls, _, _ = digest_env
    rt.settings["execute.digest_max_input_chars"] = 2000

    def unavailable(*a, **k):
        raise RuntimeError("redactor unavailable")

    monkeypatch.setattr(rt.ctx, "redact_text", unavailable)
    summarize(rt)
    metadata = json.loads(calls[0]["input"][0]["text"])
    assert metadata == {"artifact": "/exec/0001.log"}


def test_tiny_budget_that_cannot_fit_marker_skips_completion(digest_env):
    rt, calls, _, _ = digest_env
    rt.settings["execute.digest_max_input_chars"] = 1
    with pytest.raises(digest.DigestError, match="omission marker"):
        summarize(rt)
    assert not calls
