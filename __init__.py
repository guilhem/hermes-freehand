"""Hermes loader entry point for the Freehand plugin."""

from __future__ import annotations

import logging
import os
from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .freehand.runtime import Runtime

_LOG = logging.getLogger("hermes_freehand")


def _install_observers(ctx: Any, rt: Runtime) -> None:
    def subagent_start(*, parent_session_id: str | None = None, child_session_id: str | None = None,
                       **kw: Any) -> None:
        try:
            if not child_session_id:
                return
            parent_session_id = parent_session_id or None
            parent_depth = rt.caller(parent_session_id).depth if parent_session_id else None
            child_depth = parent_depth + 1 if parent_depth is not None else None
            rt.note_lineage(child_session_id, parent_session_id, child_depth)
            rt.ledger.note_agent(child_session_id, parent_session_id=parent_session_id, depth=child_depth)
        except Exception:
            _LOG.warning("Freehand subagent_start observation failed", exc_info=True)

    def pre_llm_call(*, session_id: str | None = None, parent_session_id: str | None = None,
                     model: str | None = None, **kw: Any) -> None:
        try:
            if not session_id:
                return
            rt.note_lineage(session_id, parent_session_id, None)
            caller = rt.caller(session_id, model=model)
            rt.note_lineage(session_id, caller.parent_session_id, caller.depth)
            rt.note_route(session_id, caller.model, caller.provider)
            rt.ledger.note_agent(session_id, parent_session_id=caller.parent_session_id, model=caller.model,
                                 provider=caller.provider, harness=caller.harness.name, depth=caller.depth)
        except Exception:
            _LOG.warning("Freehand pre_llm_call observation failed", exc_info=True)

    def post_api_request(*, session_id: str | None = None, model: str | None = None,
                         provider: str | None = None, usage: dict[str, Any] | None = None,
                         **kw: Any) -> None:
        try:
            if not session_id or usage is None:
                return
            caller = rt.caller(session_id, model=model, provider=provider)
            rt.note_route(session_id, caller.model, caller.provider)
            rt.ledger.note_agent(session_id, parent_session_id=caller.parent_session_id, model=caller.model,
                                 provider=caller.provider, harness=caller.harness.name, depth=caller.depth)
            # No per-response amount is exposed; the matching live agent can confirm inclusion.
            included = getattr(caller.agent, "session_cost_status", None) == "included"
            rt.ledger.add_usage(
                session_id, "agent", model=caller.model, provider=caller.provider,
                input_tokens=usage.get("input_tokens", 0), output_tokens=usage.get("output_tokens", 0),
                cache_read_tokens=usage.get("cache_read_tokens", 0),
                cache_write_tokens=usage.get("cache_write_tokens", 0),
                reasoning_tokens=usage.get("reasoning_tokens", 0),
                cost_usd=0.0 if included else None,
                cost_status="included" if included else None,
            )
        except Exception:
            _LOG.warning("Freehand post_api_request observation failed", exc_info=True)

    for name, observe in (("subagent_start", subagent_start), ("pre_llm_call", pre_llm_call),
                          ("post_api_request", post_api_request)):
        try:
            ctx.register_hook(name, observe)
        except Exception:
            _LOG.warning("Could not register Freehand %s observer", name, exc_info=True)


def register(ctx: Any) -> None:
    disabled = os.environ.get("FREEHAND_DISABLE") == "1"
    from .freehand.ledger import Ledger
    from .freehand.runtime import Runtime
    from .freehand.settings import Settings

    rt = Runtime(ctx, Settings(ctx.get_config), Ledger())
    if not disabled:
        _install_observers(ctx, rt)
    try:
        cli = import_module(".freehand.cli", __name__)
        cli.install(ctx, rt, cli_only=disabled)
    except Exception:
        _LOG.warning("Could not install Freehand commands", exc_info=True)
    if disabled:
        return
    for name in ("wire", "execute", "meter", "advisor", "engine", "digest"):
        try:
            module = import_module(f".freehand.{name}", __name__)
            if name != "digest" or hasattr(module, "install"):
                module.install(ctx, rt)
        except Exception:
            _LOG.warning("Could not install Freehand %s; other features remain available", name, exc_info=True)
