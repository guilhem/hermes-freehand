"""Shared runtime state and per-call Hermes route identity."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import RLock
from time import monotonic
from typing import TYPE_CHECKING, Any

from .policy import BUILTIN_PRESETS, Harness, resolve_harness
from .settings import Settings

if TYPE_CHECKING:
    from .ledger import Ledger

PLUGIN_ID = "hermes-freehand"
_LOG = logging.getLogger("hermes_freehand")


def _get_active_agent() -> Any | None:
    from agent.subagent_lifecycle import get_active_subagent_parent

    return get_active_subagent_parent()


@dataclass(frozen=True)
class Caller:
    session_id: str | None
    model: str | None
    provider: str | None
    parent_session_id: str | None
    depth: int | None
    agent: Any | None
    harness: Harness


class Runtime:
    def __init__(self, ctx: Any, settings: Settings, ledger: Ledger):
        self.ctx = ctx
        self.settings = settings
        self.ledger = ledger
        self._lock = RLock()
        self._routes: dict[str, tuple[str | None, str | None]] = {}
        self._lineage: dict[str, tuple[str | None, int | None]] = {}
        self._started: dict[str | None, float] = {}
        self._transcripts: dict[str, Path] = {}

    def _seen(self, session_id: str | None) -> None:
        # Called with the runtime lock held.
        if session_id not in self._started:
            self._started[session_id] = monotonic()

    def caller(self, session_id: str | None = None, *, model: str | None = None,
               provider: str | None = None) -> Caller:
        agent = None
        live_model = live_provider = parent = None
        depth = None
        try:
            active = _get_active_agent()
            if active is not None and (session_id is None or session_id == active.session_id):
                live_model = getattr(active, "model", None)
                live_provider = getattr(active, "provider", None)
                parent = getattr(active, "_parent_session_id", None) or None
                depth = getattr(active, "_delegate_depth", None)
                session_id = active.session_id
                agent = active
        except Exception:
            _LOG.warning("Could not look up the live Freehand caller", exc_info=True)

        try:
            with self._lock:
                self._seen(session_id)
                cached_model = cached_provider = None
                if session_id is not None:
                    cached_model, cached_provider = self._routes.get(session_id, (None, None))
                    cached_parent, cached_depth = self._lineage.get(session_id, (None, None))
                    parent = parent or cached_parent
                    if depth is None:
                        depth = cached_depth
            if depth is None and parent:
                # A known child is never a candidate for root-only overrides.
                depth = 1
            model = model or live_model or cached_model
            provider = provider or live_provider or cached_provider
            harness = resolve_harness(self.settings, model, depth=depth)
        except Exception:
            _LOG.warning("Could not resolve the Freehand caller; using native", exc_info=True)
            harness = BUILTIN_PRESETS["native"]
        return Caller(session_id, model, provider, parent, depth, agent, harness)

    def note_route(self, session_id: str, model: str | None, provider: str | None) -> None:
        with self._lock:
            self._seen(session_id)
            self._routes[session_id] = (model, provider)

    def note_lineage(self, session_id: str, parent_session_id: str | None,
                     depth: int | None) -> None:
        """Retain observed ancestry when the live agent is absent from context."""
        with self._lock:
            self._seen(session_id)
            old_parent, old_depth = self._lineage.get(session_id, (None, None))
            self._lineage[session_id] = (
                parent_session_id or old_parent,
                old_depth if depth is None else depth,
            )

    def data_dir(self) -> Path:
        from plugins.plugin_storage import plugin_data_dir

        return plugin_data_dir(PLUGIN_ID)

    def session_dir(self, session_id: str | None) -> Path:
        if session_id is None:
            safe = "_unknown"
        else:
            safe = re.sub(r"[^A-Za-z0-9._-]", "_", session_id)
            # Keep raw IDs out of the generated-name namespace as well.
            reserved = safe in ("", ".", "..", "_unknown") or re.fullmatch(r".{0,80}-[0-9a-f]{16}", safe)
            if safe != session_id or reserved or len(safe) > 255:
                digest = sha256(session_id.encode("utf-8", errors="surrogatepass")).hexdigest()[:16]
                safe = f"{safe[:80]}-{digest}"
        parent = self.data_dir() / "sessions"
        parent.mkdir(mode=0o700, exist_ok=True)
        path = parent / safe
        if parent.is_symlink() or path.is_symlink():
            raise ValueError("Freehand session directories cannot be symlinks")
        path.mkdir(mode=0o700, exist_ok=True)
        path.chmod(0o700)
        with self._lock:
            self._seen(session_id)
        return path

    def elapsed_s(self, session_id: str | None) -> float:
        with self._lock:
            now = monotonic()
            return now - self._started.setdefault(session_id, now)

    def set_transcript_path(self, session_id: str, path: Path | None) -> None:
        with self._lock:
            self._seen(session_id)
            if path is None:
                self._transcripts.pop(session_id, None)
            else:
                self._transcripts[session_id] = path

    def transcript_path(self, session_id: str | None) -> Path | None:
        with self._lock:
            return self._transcripts.get(session_id) if session_id is not None else None
