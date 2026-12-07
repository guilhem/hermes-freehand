"""Annotate the first tool result of each model iteration with live counters."""

from __future__ import annotations

import json
import logging
import math
from collections import OrderedDict
from contextlib import nullcontext
from fnmatch import fnmatchcase
from threading import Lock
from typing import Any

log = logging.getLogger("hermes_freehand")
_LABEL = "[harness]"


def _short(tokens: int) -> str:
    for scale, suffix in ((1_000_000_000, "G"), (1_000_000, "M"), (1_000, "k")):
        if tokens >= scale:
            return f"{tokens / scale:.1f}".removesuffix(".0") + suffix
    return str(tokens)


def _count(obj: Any, attr: str, default: int = 0) -> int:
    return max(0, int(getattr(obj, attr, default) or 0))


def _list_price(prices: Any, model: str | None, fresh: int, cached: int, output: int) -> float | None:
    if not model or not isinstance(prices, dict):
        return None
    for glob, price in prices.items():
        if not isinstance(glob, str) or not fnmatchcase(model, glob):
            continue
        try:
            # There is no separate cache-write rate in the operator's table.
            rates = [float(price[key]) for key in ("input", "cached", "output")]
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        if all(math.isfinite(rate) and rate >= 0 for rate in rates):
            return sum(count * rate for count, rate in zip((fresh, cached, output), rates)) / 1_000_000
        return None
    return None


def _ledger_totals(row: dict[str, Any]) -> tuple[int, int]:
    kinds = row["by_kind"].values()
    return (
        sum(usage.get(key, 0) for usage in kinds
            for key in ("input_tokens", "cache_read_tokens", "cache_write_tokens")),
        sum(usage.get("output_tokens", 0) for usage in kinds),
    )


def _descendant_totals(ledger: Any, session_id: str) -> tuple[int, int, int]:
    descendants = getattr(ledger, "descendants", None)
    if callable(descendants):
        snapshot: dict[str, Any] = ledger.descendants(session_id)
        input_tokens, output_tokens = _ledger_totals(snapshot)
        return snapshot["agents"], input_tokens, output_tokens
    # Older ledgers expose only independent own/subtree reads.
    subtree, own = ledger.subtree(session_id), ledger.own(session_id)
    total_in, total_out = _ledger_totals(subtree)
    own_in, own_out = _ledger_totals(own)
    return subtree["agents"] - own["agents"], max(0, total_in - own_in), max(0, total_out - own_out)


def _footer(rt: Any, caller: Any, session_id: str | None, turn: int) -> str:
    agent = caller.agent
    try:
        from agent.prompt_cache_lifecycle import session_totals_lock
    except ImportError:
        # No public coherent snapshot. Show best-effort counters without a lock,
        # not invented usage or a lock that the writer does not hold.
        lock = nullcontext()
    else:
        lock = session_totals_lock(agent)
    with lock:
        compressor = getattr(agent, "context_compressor", None)
        context = _count(compressor, "last_prompt_tokens")
        capacity = _count(compressor, "context_length")
        prompt = _count(agent, "session_prompt_tokens")
        cached = _count(agent, "session_cache_read_tokens")
        output = _count(agent, "session_completion_tokens")
        cost = getattr(agent, "session_estimated_cost_usd", None)
        status = getattr(agent, "session_cost_status", None)
    cost_text = f"${cost or 0:.2f}"
    if status == "included":
        cost_text += " included"
    elif cost is None or status in (None, "", "unknown"):
        cost_text += " unknown"
    estimate = _list_price(rt.settings.get("meter.prices", {}), caller.model, max(0, prompt - cached), cached, output)
    if estimate is not None:
        cost_text += f" (list ~${estimate:.2f})"
    parts = [
        f"turn {turn}",
        f"context {_short(context)}/{_short(capacity)} tokens",
        f"total in {_short(prompt)} (cached {_short(cached)}) out {_short(output)}",
        cost_text,
        f"{int(rt.elapsed_s(session_id) // 60)} min elapsed",
    ]
    if session_id:
        n, child_in, child_out = _descendant_totals(rt.ledger, session_id)
        if n > 0:
            parts.append(f"subagents {n}: in {_short(child_in)} out {_short(child_out)}")
        if caller.harness.advisor:
            used = rt.ledger.consults_used(rt.ledger.root_of(session_id))
            limit = rt.settings.get("advisor.max_consults", 5)
            parts.append(f"advisor {used}/{limit}")
    return " | ".join(parts)


def install(ctx: Any, rt: Any) -> None:
    lock = Lock()
    seen: OrderedDict[tuple[str | None, str | None, int], None] = OrderedDict()

    def transform(*, result: Any = None, session_id: str | None = None,
                  api_call_count: int | None = None, turn_id: str | None = None, **kw: Any) -> str | None:
        try:
            caller = rt.caller(session_id or None)
            if caller.agent is None or not caller.harness.meter:
                return None
            sid = caller.session_id or session_id or None
            count = api_call_count if api_call_count is not None else getattr(caller.agent, "_api_call_count", None)
            if type(count) is not int:
                return None
            # The live API count restarts on a new user turn. The host hook sends
            # turn_id but not api_call_count; distinguish those repeated counts.
            key = (sid, turn_id or None, count)
            with lock:
                if key in seen:
                    return None
                seen[key] = None
                if len(seen) > 4096:
                    seen.popitem(last=False)

            if not isinstance(result, str):
                return None
            try:
                parsed = json.loads(result)
            except json.JSONDecodeError:
                return f"{result}\n{_LABEL} {_footer(rt, caller, sid, count)}"
            if not isinstance(parsed, dict) or parsed.get("_multimodal") is True:
                return None
            parsed.pop(_LABEL, None)
            parsed[_LABEL] = _footer(rt, caller, sid, count)
            return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
        except Exception as exc:
            log.warning("Could not annotate tool result (%s)", type(exc).__name__)
            return None

    ctx.register_hook("transform_tool_result", transform)
