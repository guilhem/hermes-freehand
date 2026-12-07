"""Defaults and snapshots of profile-local Freehand settings."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from copy import deepcopy
from threading import Lock
from time import monotonic
from typing import Any

DEFAULTS: dict[str, Any] = {
    "harness": {
        "default": "native",
        "force": "",
        "models": [
            {"match": "claude-mythos-*", "use": "freehand"},
            {"match": "gpt-6.2-astra*", "use": "hybrid"},
            {"match": "gpt-6*-sol*", "use": "native"},
            {"match": "gpt-6-luna*", "use": "executor"},
        ],
        "presets": {},
    },
    "prompt": {"include_memory": True, "append": ""},
    "execute": {
        "default_timeout_s": 120,
        "max_timeout_s": 86400,
        "passthrough_chars": 2000,
        "inline_chars": 6000,
        "head_lines": 20,
        "tail_lines": 40,
        "digest_max_input_chars": 120000,
        "digest_max_output_tokens": 700,
    },
    "advisor": {"max_consults": 5, "max_output_tokens": 2500, "max_file_chars": 60000, "timeout_s": 180},
    "meter": {"prices": {}},
    "context": {"emergency_threshold": 0.95},
}


def _merge(defaults: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(dict(defaults))
    for key, value in overrides.items():
        base = result.get(key)
        result[key] = _merge(base, value) if isinstance(base, Mapping) and isinstance(value, Mapping) else deepcopy(value)
    return result


class Settings:
    def __init__(self, getter: Callable[[str, Any], Any]):
        self._getter = getter
        self._lock = Lock()
        self._reload_lock = Lock()
        self._next_reload = 0.0
        self._warned: set[str] = set()
        self._values: dict[str, Any] = {}
        self.reload()

    def get(self, dotted: str, default: Any = None) -> Any:
        value: Any = self._values
        for key in dotted.split("."):
            if not isinstance(value, Mapping) or key not in value:
                return default
            value = value[key]
        return deepcopy(value)

    def reload(self, *, throttled: bool = False) -> None:
        """Refresh from the live host getter; hot paths share one refresh per second."""
        with self._reload_lock:
            if throttled and monotonic() < self._next_reload:
                return
            try:
                loaded = {}
                for key, defaults in DEFAULTS.items():
                    overrides = self._getter(key, None)
                    if overrides is not None and not isinstance(overrides, Mapping):
                        self._warn_once(f"Ignoring Freehand setting {key!r}: expected a mapping")
                    loaded[key] = _merge(defaults, overrides if isinstance(overrides, Mapping) else {})
                # Publish one snapshot only after all reads succeed.
                self._values = loaded
            except Exception:
                if not throttled:
                    raise
                self._warn_once("Could not refresh Freehand settings; retaining the last snapshot")
            finally:
                self._next_reload = monotonic() + 1.0

    def _warn_once(self, message: str) -> None:
        with self._lock:
            if message in self._warned:
                return
            self._warned.add(message)
        logging.getLogger("hermes_freehand").warning("%s", message)
