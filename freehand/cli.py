"""Offline status and accounting commands for the Freehand plugin."""

from __future__ import annotations

import json
import logging
import os
import sys
from argparse import ArgumentParser, Namespace
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from .policy import BUILTIN_PRESETS, _force_spec, _model_rules, _resolve_preset
from .runtime import Runtime
from .settings import DEFAULTS

_LOG = logging.getLogger("hermes_freehand")


def _prompt_misses(rt: Runtime) -> str:
    unavailable = "Prompt replacement misses: unavailable in this process."
    try:
        if getattr(rt, "_freehand_wire", None) is None:
            return unavailable
        from .wire import status as wire_status

        misses = wire_status(rt)["prompt_misses"]
        if misses:
            return f"Prompt replacement misses in this process: {misses}"
        return "Prompt replacement misses: none recorded in this process."
    except Exception:
        _LOG.warning("Freehand prompt-replacement diagnostics unavailable", exc_info=True)
        return unavailable


def _status(rt: Runtime) -> str:
    rt.settings.reload(throttled=True)
    resolved = {key: rt.settings.get(key) for key in DEFAULTS}
    presets = resolved["harness"].get("presets")
    names = dict.fromkeys((*BUILTIN_PRESETS, *(presets if isinstance(presets, Mapping) else ())))
    resolved["harness"]["presets"] = {
        name: asdict(_resolve_preset(rt.settings, name)) for name in names if isinstance(name, str)
    }
    lines = ["Freehand settings:", json.dumps(resolved, indent=2, ensure_ascii=False),
             "Model -> harness (first match wins):"]
    for pattern, preset in _model_rules(rt.settings):
        harness = _resolve_preset(rt.settings, preset)
        lines.append(f"  {pattern} -> {harness.name}")
    default = _resolve_preset(rt.settings, rt.settings.get("harness.default"))
    lines.append(f"  (default) -> {default.name}")
    if os.environ.get("FREEHAND_DISABLE") == "1":
        lines.append("FREEHAND_DISABLE=1: all models use stock native.")
    else:
        force, source = _force_spec(rt.settings, os.environ)
        if force:
            lines.append(f"{source} (root only): {force}")
        elif source == "FREEHAND_FORCE":
            lines.append("FREEHAND_FORCE is empty: no forced harness.")
    lines.append(_prompt_misses(rt))
    return "\n".join(lines)


def _format_summary(summary: dict[str, Any]) -> str:
    lines = [f"{summary['agents']} agent(s)"]
    for kind, usage in summary["by_kind"].items():
        if usage["cost_unknown"]:
            cost = "unknown"
        elif usage.get("cost_included") and usage["cost_usd"] == 0:
            cost = "included"
        else:
            cost = f"${usage['cost_usd']:.6g}"
        lines.append(
            f"{kind}: {usage['calls']} call(s), {usage['input_tokens']} uncached in, "
            f"{usage['cache_read_tokens']} cache read, {usage['cache_write_tokens']} cache write, "
            f"{usage['output_tokens']} out ({usage['reasoning_tokens']} reasoning); {cost}"
        )
    return "\n".join(lines)


def _format_tree(tree: list[dict[str, Any]]) -> str:
    if not tree:
        return "No Freehand usage sessions found."
    lines: list[str] = []
    depth: dict[str, int] = {}
    for node in tree:
        session_id = node["session_id"]
        level = depth.get(node["parent_session_id"], -1) + 1
        depth[session_id] = level
        indent = "  " * level
        model = node["model"] or "unknown model"
        harness = node["harness"] or "unknown harness"
        lines.append(f"{indent}{session_id} ({model}, {harness})")
        lines.extend(f"{indent}  {line}" for line in _format_summary(node["own"]).splitlines()[1:])
    return "\n".join(lines)


def install(ctx: Any, rt: Runtime, *, cli_only: bool = False) -> None:
    def setup(parser: ArgumentParser) -> None:
        try:
            commands = parser.add_subparsers(dest="freehand_command")
            commands.add_parser("status", help="Show effective settings and model routing")
            usage = commands.add_parser("usage", help="Show usage for a root session and its descendants")
            usage.add_argument("--session", metavar="ID", help="Session ID; defaults to the most recent root")
            usage.add_argument("--json", action="store_true", help="Output machine-readable JSON")
            parser.set_defaults(freehand_help=parser.print_help)
        except Exception:
            _LOG.warning("Could not set up Freehand CLI arguments", exc_info=True)

    def handle(args: Namespace) -> None:
        try:
            command = getattr(args, "freehand_command", None)
            if command == "status":
                print(_status(rt))
            elif command == "usage":
                root = rt.ledger.root_of(args.session) if args.session is not None else rt.ledger.latest_root()
                if args.json:
                    print(json.dumps(rt.ledger.tree(root) if root is not None else [], indent=2, ensure_ascii=False))
                else:
                    print(_format_tree(rt.ledger._tree(root, display=True) if root is not None else []))
            elif show_help := getattr(args, "freehand_help", None):
                show_help()
        except Exception:
            _LOG.warning("Freehand CLI command failed", exc_info=True)
            print("Freehand status or usage is unavailable.", file=sys.stderr)

    def slash(raw_args: str, *, session_id: str | None = None) -> str | None:
        try:
            caller = rt.caller(session_id or None)
            heading = f"Freehand harness: {caller.harness.name}"
            if caller.session_id:
                usage = _format_summary(rt.ledger._subtree_for_display(caller.session_id))
            else:
                usage = "No active session."
            return f"{heading}\n{usage}\n{_prompt_misses(rt)}"
        except Exception:
            _LOG.warning("Freehand slash command failed", exc_info=True)
            return None

    ctx.register_cli_command(name="freehand", help="Freehand harness settings and usage",
                             setup_fn=setup, handler_fn=handle, description="Inspect Freehand settings and usage.")
    if not cli_only:
        ctx.register_command("freehand", slash, description="Show this session's Freehand harness and subtree usage")
