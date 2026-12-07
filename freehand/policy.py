"""Resolve a Freehand harness from a Hermes route model."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from types import MappingProxyType
from typing import Any

from .settings import Settings


@dataclass(frozen=True)
class Harness:
    name: str
    prompt: str
    tools: tuple[str, ...] | None
    execute: str
    meter: bool
    context: str
    advisor: bool


BUILTIN_PRESETS: Mapping[str, Harness] = MappingProxyType({
    "native": Harness("native", "native", None, "direct", False, "native", False),
    "executor": Harness(
        "executor", "executor", ("terminal", "process_manage", "read_file", "write_file", "patch", "search_files"),
        "capture", False, "native", False,
    ),
    "freehand": Harness("freehand", "freehand", ("execute",), "direct", True, "self", False),
    "hybrid": Harness(
        "hybrid", "hybrid", ("execute", "delegate_task", "consult_advisor", "clarify"),
        "luna", True, "self", True,
    ),
})
_NATIVE = BUILTIN_PRESETS["native"]
_OPTIONS = MappingProxyType({
    "prompt": ("native", "freehand", "hybrid", "executor"),
    "execute": ("direct", "capture", "luna"),
    "context": ("native", "self"),
})


def _overlay(base: Harness, values: Mapping[str, Any], *, name: str) -> Harness:
    overrides: dict[str, Any] = {"name": name}
    for key, value in values.items():
        if key in _OPTIONS:
            if value not in _OPTIONS[key]:
                raise ValueError(f"invalid {key}")
        elif key in ("meter", "advisor"):
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be a boolean")
        elif key == "tools":
            if value is None or value == "native":
                value = None
            elif isinstance(value, (list, tuple)) and all(isinstance(item, str) and item for item in value):
                value = tuple(value)
            else:
                raise ValueError("tools must be a list of non-empty patterns or native")
        else:
            raise ValueError("unknown harness option")
        overrides[key] = value
    return replace(base, **overrides)


def _resolve_preset(settings: Settings, name: Any) -> Harness:
    user_presets = settings.get("harness.presets")
    if not isinstance(user_presets, Mapping):
        user_presets = {}
    if not isinstance(name, str) or name not in BUILTIN_PRESETS and name not in user_presets:
        settings._warn_once(f"Unknown Freehand harness preset {name!r}; using native")
        return _NATIVE
    base = BUILTIN_PRESETS.get(name, _NATIVE)
    if name not in user_presets:
        return base
    try:
        override = user_presets[name]
        if not isinstance(override, Mapping):
            raise ValueError("expected a mapping")
        return _overlay(base, override, name=name)
    except ValueError as exc:
        settings._warn_once(f"Invalid Freehand harness preset {name!r} ({exc}); using native")
        return _NATIVE


def _parse_force(spec: str) -> Harness:
    values: dict[str, Any] = {}
    for entry in spec.split(","):
        key, sep, value = (part.strip() for part in entry.partition("="))
        if not sep or not value or key in values:
            raise ValueError("expected unique key=value pairs")
        if key in ("meter", "advisor"):
            if value not in ("on", "off"):
                raise ValueError(f"{key} needs on or off")
            values[key] = value == "on"
        elif key == "tools" and value != "native":
            values[key] = [pattern.strip() for pattern in value.split("+")]
        else:
            values[key] = value
    return _overlay(_NATIVE, values, name="forced")


def _model_rules(settings: Settings) -> tuple[tuple[str, Any], ...]:
    rules = settings.get("harness.models")
    if not isinstance(rules, (list, tuple)):
        settings._warn_once("Invalid Freehand harness.models; expected a list of rules")
        return ()
    result = []
    for rule in rules:
        if not isinstance(rule, Mapping) or not isinstance(rule.get("match"), str):
            settings._warn_once("Ignoring malformed Freehand model mapping; expected match and use")
            continue
        result.append((rule["match"], rule.get("use")))
    return tuple(result)


def _force_spec(settings: Settings, env: Mapping[str, str]) -> tuple[str, str]:
    if "FREEHAND_FORCE" in env:
        return env["FREEHAND_FORCE"].strip(), "FREEHAND_FORCE"
    configured = settings.get("harness.force", "")
    if not isinstance(configured, str):
        settings._warn_once("Ignoring invalid harness.force; expected a string")
        return "", "harness.force"
    return configured.strip(), "harness.force"


def resolve_harness(settings: Settings, model: str | None, *, depth: int | None,
                    env: Mapping[str, str] = os.environ) -> Harness:
    if env.get("FREEHAND_DISABLE") == "1":
        return _NATIVE
    if not model:
        settings._warn_once("No Freehand caller model available; using native")
        return _NATIVE
    settings.reload(throttled=True)
    if depth in (0, None):
        force, source = _force_spec(settings, env)
        if force:
            if "=" not in force:
                return _resolve_preset(settings, force)
            try:
                return _parse_force(force)
            except ValueError as exc:
                settings._warn_once(f"Invalid {source} ({exc}); using native")
                return _NATIVE
    suffix = model.rsplit("/", 1)[-1]
    for pattern, preset in _model_rules(settings):
        if fnmatchcase(model, pattern) or (suffix != model and fnmatchcase(suffix, pattern)):
            return _resolve_preset(settings, preset)
    return _resolve_preset(settings, settings.get("harness.default"))
