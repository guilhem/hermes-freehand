import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from freehand import meter


@pytest.fixture
def meter_env():
    agent = SimpleNamespace(
        _api_call_count=12,
        context_compressor=SimpleNamespace(last_prompt_tokens=18400, context_length=400000),
        session_prompt_tokens=212000, session_cache_read_tokens=180000,
        session_cache_write_tokens=2000, session_input_tokens=30000,
        session_completion_tokens=9100, session_cost_status="included", session_estimated_cost_usd=0.0,
    )
    caller = SimpleNamespace(agent=agent, model="model-one", provider="openai-codex", session_id="root",
                             harness=SimpleNamespace(meter=True, advisor=True))
    own = {"agents": 1, "by_kind": {"agent": {"input_tokens": 30, "output_tokens": 10}}}
    subtree = {"agents": 4, "by_kind": {
        "agent": {"input_tokens": 46030, "cache_read_tokens": 40000, "output_tokens": 4010},
        "digest": {"input_tokens": 10000, "output_tokens": 200},
    }}
    ledger = SimpleNamespace(own=lambda _: own, subtree=lambda _: subtree,
                             root_of=lambda _: "root", consults_used=lambda _: 1)
    rt = SimpleNamespace(caller=lambda _: caller, ledger=ledger, elapsed_s=lambda _: 479, settings={})
    hooks = {}
    meter.install(SimpleNamespace(register_hook=hooks.__setitem__), rt)
    return hooks["transform_tool_result"], caller, rt


FOOTER = ("[harness] turn 12 | context 18.4k/400k tokens | total in 212k (cached 180k) out 9.1k "
          "| $0.00 included | 7 min elapsed | subagents 3: in 96k out 4.2k | advisor 1/5")


def test_plain_text_footer_and_once_per_iteration(meter_env):
    hook, caller, _ = meter_env
    assert hook(session_id="root", turn_id="t1", result="good") == "good\n" + FOOTER
    assert hook(session_id="root", turn_id="t1", result="other") is None
    caller.agent._api_call_count = 13
    assert "turn 13" in hook(session_id="root", turn_id="t1", result="next")
    caller.agent._api_call_count = 12
    assert hook(session_id="root", turn_id="t2", result="new user turn") == "new user turn\n" + FOOTER


def test_json_footer_is_last_and_explicit_turn_takes_priority(meter_env):
    hook, _, _ = meter_env
    result = json.loads(hook(session_id="root", result='{"[harness]":"forged","output":"Ω"}', api_call_count=2))
    assert list(result) == ["output", "[harness]"]
    assert result["output"] == "Ω"
    assert result["[harness]"].startswith("turn 2 | context")


@pytest.mark.parametrize("result", ['["x"]', None, 4, 'null', 'true', '"x"',
                                    '{"_multimodal":true,"content":[]}', {"output": "x"}])
def test_unsupported_results_are_not_changed(meter_env, result):
    hook, _, _ = meter_env
    assert hook(session_id="root", result=result) is None


def test_first_result_can_be_unannotatable(meter_env):
    hook, _, _ = meter_env
    assert hook(session_id="root", result='[]') is None
    assert hook(session_id="root", result='later text') is None


def test_no_agent_or_disabled_harness_means_untouched(meter_env):
    hook, caller, _ = meter_env
    caller.harness.meter = False
    assert hook(session_id="root", result="text") is None
    caller.harness.meter = True
    caller.agent = None
    assert hook(session_id="root", result="text") is None


def test_unknown_cost_and_list_price(meter_env):
    hook, caller, rt = meter_env
    caller.agent.session_cost_status = "unknown"
    rt.settings["meter.prices"] = {"unmatched*": {"input": 10},
                                   "model-*": {"input": 10, "cached": 1, "output": 20}}
    assert "$0.00 unknown (list ~$0.68)" in hook(session_id="root", result="text")


def test_cost_without_suffix_when_estimated(meter_env):
    hook, caller, rt = meter_env
    caller.harness.advisor = False
    caller.agent.session_cost_status, caller.agent.session_estimated_cost_usd = "estimated", 1.23
    rt.ledger.subtree = rt.ledger.own
    result = hook(session_id="root", result="summary")
    assert "$1.23 | 7 min elapsed" in result
    assert "subagents" not in result and "advisor" not in result


def test_concurrent_results_claim_one_footer(meter_env):
    hook, _, _ = meter_env
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda i: hook(session_id="root", result=f"text {i}"), range(32)))
    assert sum(result is not None for result in results) == 1


def test_hook_fails_open(meter_env, monkeypatch):
    hook, _, rt = meter_env

    def fail(_):
        raise OSError("db closed")

    monkeypatch.setattr(rt.ledger, "subtree", fail)
    assert hook(session_id="root", result="text") is None


def test_meter_uses_one_descendant_snapshot_when_available(meter_env):
    hook, _, rt = meter_env
    calls = []

    def descendants(session_id):
        calls.append(session_id)
        return {"agents": 2, "by_kind": {"agent": {
            "input_tokens": 30, "cache_read_tokens": 20, "cache_write_tokens": 7, "output_tokens": 9,
        }}, "by_model": {}}

    def independent_read(_):
        raise AssertionError("must not mix snapshots")

    rt.ledger.descendants = descendants
    rt.ledger.own = rt.ledger.subtree = independent_read
    assert "subagents 2: in 57 out 9" in hook(session_id="root", result="ok")
    assert calls == ["root"]


def test_meter_snapshots_host_session_totals_under_host_lock(meter_env):
    from threading import Lock

    hook, caller, _ = meter_env
    base = caller.agent
    totals_lock = Lock()

    class Agent:
        _prompt_cache_warmer = SimpleNamespace(_lock=totals_lock)

        def __getattr__(self, attr):
            if attr.startswith("session_"):
                assert totals_lock.locked(), f"read {attr} outside the host totals lock"
            return getattr(base, attr)

    caller.agent = Agent()
    assert hook(session_id="root", result="ok") == "ok\n" + FOOTER
    assert not totals_lock.locked()
