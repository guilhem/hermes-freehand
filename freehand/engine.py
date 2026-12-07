"""Request-only, per-session context projections for the local terminal backend.

The host compressor remains responsible for durable history and its safeguards.
Only the request copy and private projection files are edited here.

Native-context agents use the stock compression methods, but Freehand reads the
on-disk profile rather than receiving the agent's resolved constructor settings.
If they differ, protected rows, threshold caps and summary-failure policy can
differ, changing whether durable compaction runs. The plugin receives the
effective window, not the configured window pin. Before the owner is bound,
the output reservation and quiet mode can also differ; binding recovers those
two settings, not the frozen policy. Even though native selection returns no
replacement, the overridden hook makes Hermes clone the full
history and incoming message first; the stock path skips those copies.

Gateway manual /compress treats a resident Freehand engine as stock and uses
a separate compressor. A no-op cannot invalidate the resident projection; the
next selection detects a committed history rewrite. On a cold gateway path a
plugin clone can be selected, but the same type check skips plugin end/DB cleanup.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import stat
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Iterator, Self
from weakref import ref

if TYPE_CHECKING:
    from agent.context_compressor import ContextCompressor as _HostBase
else:
    # The host type is supplied by create_engine, only when registration needs it.
    _HostBase = object

Rows = list[dict[str, Any]]
log = logging.getLogger('hermes_freehand')
# Allow inline images and large windows, but never allocate according to an unchecked file size.
_MAX_TRANSCRIPT_BYTES = 16 * 1024 * 1024
_MAX_STATE_BYTES = 32 * 1024 * 1024
_VERSION = 2


class ViewError(ValueError):
    """The proposed projection cannot be sent safely."""


def _json(value: Any, *, pretty: bool = False, sort: bool = False) -> bytes:
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=sort,
                      indent=1 if pretty else None, separators=None if pretty else (',', ':'))
    return text.encode('utf-8', 'backslashreplace')


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse(data: bytes) -> Any:
    try:
        value = json.loads(data)
        # Do not let recursive copying or serialization run on arbitrarily nested metadata.
        def check(item: Any, depth: int) -> None:
            if depth > 64:
                raise ViewError('JSON nesting limit exceeded')
            if isinstance(item, float) and not math.isfinite(item):
                raise ViewError('invalid JSON number')
            if isinstance(item, (dict, list)):
                for child in item.values() if isinstance(item, dict) else item:
                    check(child, depth + 1)
        check(value, 0)
        return value
    except (ValueError, RecursionError) as err:
        raise ViewError('invalid JSON or nesting limit exceeded') from err


def _valid_part(part: Any) -> bool:
    if not isinstance(part, dict):
        return False
    kind = part.get('type')
    if kind in ('text', 'input_text', 'output_text'):
        return isinstance(part.get('text'), str)
    if kind == 'image_url':
        image = part.get('image_url')
        return isinstance(image, dict) and isinstance(image.get('url'), str) and bool(image['url'])
    if kind == 'input_audio':
        audio = part.get('input_audio')
        return isinstance(audio, dict) and all(isinstance(audio.get(k), str) for k in ('format', 'data'))
    # Other provider-specific structured parts must carry a payload, not just a tag.
    return isinstance(kind, str) and bool(kind) and len(part) > 1


def _size(rows: Rows) -> int:
    return (len(_json(rows)) + 2) // 3


def validate_view(rows: Any, *, context_length: int, open_tail: Rows | None = None) -> Rows:
    if not isinstance(rows, list) or not rows:
        raise ViewError('expected a non-empty array')
    pending: set[str] = set()
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or row.get('role') not in ('user', 'assistant', 'tool'):
            raise ViewError('invalid message or role')
        role = row['role']
        if pending and role != 'tool':
            raise ViewError('tool results must immediately follow their assistant call')
        calls = row.get('tool_calls')
        if calls is None:
            calls = []
        if not isinstance(calls, list) or (calls and role != 'assistant'):
            raise ViewError('invalid tool_calls')
        for call in calls:
            ident = call.get('id') if isinstance(call, dict) else None
            fn = call.get('function') if isinstance(call, dict) else None
            if (not isinstance(ident, str) or not ident.strip() or ident in seen or
                call.get('type', 'function') != 'function' or not isinstance(fn, dict) or
                not isinstance(fn.get('name'), str) or not fn['name'].strip() or
                not isinstance(fn.get('arguments'), str)):
                raise ViewError('invalid or duplicate tool call')
            seen.add(ident)
            pending.add(ident)
        if role == 'tool':
            ident = row.get('tool_call_id')
            if not isinstance(ident, str) or ident not in pending:
                raise ViewError('unmatched tool result')
            pending.remove(ident)
        content = row.get('content')
        if not (isinstance(content, str) or (content is None and calls) or
                (isinstance(content, list) and all(_valid_part(p) for p in content))):
            raise ViewError('invalid message content')
    if pending:
        raise ViewError('missing tool result')
    # The host owns the unfinished frame. Reserve its IDs even when the file
    # was not edited this time; its results need not have arrived yet.
    if open_tail:
        for call in open_tail[0]['tool_calls']:
            if call['id'] in seen:
                raise ViewError('duplicate live tool call')
            seen.add(call['id'])
    if context_length > 0 and _size(rows) >= context_length:
        raise ViewError('edit exceeds context length')
    return rows


def _read(path: Path, limit: int) -> bytes | None:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, 'rb') as stream:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError('expected regular context file')
        if st.st_size > limit:
            raise ViewError('file exceeds byte limit')
        data = stream.read(limit + 1)
        if len(data) > limit:
            raise ViewError('file exceeds byte limit')
        return data


@contextmanager
def _locked(directory: Path) -> Iterator[None]:
    # Separate opens serialize both threads/clones and processes on the same local filesystem.
    import fcntl
    fd = os.open(directory / '.engine.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _stamp(path: Path) -> tuple[int, int, int, int] | None:
    try:
        st = path.lstat()
        return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
    except FileNotFoundError:
        return None


def _publish(state: Path, generation: _State, transcript: Path, text: bytes,
             observed: tuple | None, announce: Callable[[], None]) -> None:
    pending = _json(vars(generation))
    committed = _json({**vars(generation), 'previous': None})
    if len(text) > _MAX_TRANSCRIPT_BYTES or max(len(pending), len(committed)) > _MAX_STATE_BYTES:
        raise ViewError('generated projection exceeds file byte limit')
    directory = state.parent
    steps = ((state, 'pending', pending), (transcript, 'transcript', text), (state, 'committed', committed))
    with TemporaryDirectory(dir=directory, ignore_cleanup_errors=True) as stage, ExitStack() as undo:
        for _, name, data in steps:
            with Path(stage, name).open('xb') as f:
                os.fchmod(f.fileno(), 0o600)
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        if _stamp(transcript) != observed:
            raise OSError('transcript changed during selection')
        dfd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            # Accept the previous transcript only between the first and last
            # state renames. Once committed, the same bytes can be a new edit.
            for path, name, _ in steps:
                backup = Path(stage, name + '.previous')
                try:
                    os.link(path, backup, follow_symlinks=False)
                except FileNotFoundError:
                    backup = None
                os.replace(Path(stage, name), path)
                if backup is None:
                    undo.callback(path.unlink, missing_ok=True)
                else:
                    undo.callback(os.replace, backup, path)
                os.fsync(dfd)
            announce()
            undo.pop_all()
        finally:
            os.close(dfd)


@dataclass
class _State:
    version: int
    session_id: str
    base: list[str]
    view: Rows
    written: str
    previous: str | None
    edited: bool
    rebuild: bool = False

    @classmethod
    def load(cls, path: Path, sid: str) -> _State | None:
        data = _read(path, _MAX_STATE_BYTES)
        if data is None:
            return None
        try:
            s = cls(**_parse(data))
            if (s.version != _VERSION or s.session_id != sid or type(s.edited) is not bool or type(s.rebuild) is not bool or
                not isinstance(s.base, list) or not all(isinstance(h, str) and re.fullmatch('[a-f0-9]{64}', h)
                                                        for h in s.base) or
                (s.previous is not None and not re.fullmatch('[a-f0-9]{64}', s.previous))):
                raise ViewError('invalid state identity or cursor')
            validate_view(s.view, context_length=0)  # a resumed session may now have a smaller window
            if s.written != _hash(_json(s.view, pretty=True)):
                raise ViewError('state transcript checksum mismatch')
            return s
        except (ValueError, TypeError, RecursionError) as err:
            raise ViewError('invalid saved state') from err


def _last_user(rows: Rows) -> dict | None:
    return next((row for row in reversed(rows) if row['role'] == 'user'), None)


def _note(rows: Rows, message: str) -> None:
    suffix = '\n[harness] ' + message
    if isinstance(rows[-1].get('content'), list):
        rows[-1]['content'].append({'type': 'text', 'text': suffix})
    else:
        rows[-1]['content'] = (rows[-1].get('content') or '') + suffix


def _cut_open_frame(body: Rows) -> int:
    """An incomplete trailing host frame is live but not editable until its results arrive."""
    i = len(body) - 1
    while i >= 0 and body[i]['role'] == 'tool':
        i -= 1
    if i >= 0 and body[i]['role'] == 'assistant' and (calls := body[i].get('tool_calls')):
        if len(calls) > len(body) - i - 1:
            return i
    return len(body)


def _select(directory: Path, sid: str, rows: Rows, window: int, force: bool,
            announce: Callable[[], None]) -> tuple[Rows | None, int, bool]:
    path, statepath = directory / 'transcript.json', directory / 'engine-state.json'
    observed = _stamp(path)
    recovery = False
    try:
        state = _State.load(statepath, sid)
        recovery = state is None and observed is not None
    except ViewError:
        state, recovery = None, True
    oversized = False
    try:
        data = _read(path, _MAX_TRANSCRIPT_BYTES)
    except ViewError:
        data, oversized = None, True
    digest = _hash(data) if data is not None else None
    offset = next((i for i, row in enumerate(rows) if row['role'] not in ('system', 'developer')), len(rows))
    head, body = rows[:offset], rows[offset:]
    end = _cut_open_frame(body)
    body, tail = body[:end], body[end:]
    if not body:
        return None, _size(rows), False
    hashes = [_hash(_json(row, sort=True)) for row in body]
    pending = state is not None and (oversized or (digest is not None and digest not in (state.written, state.previous)))
    rebuilt = not state or state.rebuild or force or hashes[:len(state.base)] != state.base
    notice = ''
    edited = False

    def fits(view: Rows) -> bool:
        return not window or _size(head + view + tail) < window

    if rebuilt:
        view = deepcopy(body)
        if recovery:
            notice = 'saved context state invalid or missing; rebuilt from host history'
        elif state and (state.edited or pending):
            notice = 'context was rebuilt by the host; earlier edits were dropped'
    else:
        assert state is not None  # missing/invalid state always takes the rebuild branch
        new = body[len(state.base):]
        view = state.view + deepcopy(new)
        edited = state.edited
        if pending:
            try:
                if oversized:
                    raise ViewError('file exceeds byte limit')
                assert data is not None
                proposed = validate_view(_parse(data), context_length=0)
                candidate = validate_view(proposed + deepcopy(new), context_length=0, open_tail=tail)
                if not fits(candidate):
                    raise ViewError('edit exceeds context length')
                anchor = _last_user(state.view)
                if anchor is not None and _last_user(proposed) != anchor:
                    raise ViewError('most recent user row changed or missing')
                view, edited = candidate, True
            except ViewError as err:
                notice = f'transcript edit rejected: {err}; previous context kept'
        try:
            validate_view(view, context_length=0, open_tail=tail)
            if edited and not fits(view):
                raise ViewError('projected request exceeds context length')
        except ViewError:
            view, edited = deepcopy(body), False
            rebuilt = True
            notice = 'previous projection no longer fits live history; host context restored'
    validate_view(view, context_length=0, open_tail=tail)
    if notice:
        _note(view, notice)
    # Even annotations consume space. Never return an oversize edited replacement;
    # a large canonical baseline is still published so it can be shortened next time.
    if not fits(view) and edited:
        view, edited = deepcopy(body), False
    text = _json(view, pretty=True)
    generation = _State(_VERSION, sid, hashes, view, _hash(text), digest, edited)
    _publish(statepath, generation, path, text, observed, announce)
    selected = head + view + tail
    tokens = _size(selected)
    return (deepcopy(selected) if not window or tokens < window else None,
            tokens, rebuilt or pending)


def _output_reservation(route: SimpleNamespace) -> int | None:
    if route.max_tokens is not None:
        return route.max_tokens
    from providers import get_provider_profile
    from agent.gemini_urls import is_native_gemini_base_url
    from agent.gemini_model_family import GEMINI_DEFAULT_MAX_OUTPUT_TOKENS
    try:
        profile = get_provider_profile(route.provider)
        if profile is not None:
            reserve = profile.implicit_max_output_tokens(model=route.model, base_url=route.base_url)
            if reserve is not None:
                return reserve
    except Exception:
        # The stock compressor falls back to native endpoint detection too.
        log.debug('No provider output reservation; checking endpoint', exc_info=True)
    return GEMINI_DEFAULT_MAX_OUTPUT_TOKENS if is_native_gemini_base_url(route.base_url) else None


def _compressor_options(model: str, context_length: int, base_url: str, api_key: Any,
                        provider: str, api_mode: str, agent: Any, max_tokens: int | None) -> dict[str, Any]:
    # update_model disables compaction on binding failure; never invent durable
    # history policy if the stock parser is unavailable.
    from agent.agent_init import _parse_compression_config
    from hermes_cli.config import get_compatible_custom_providers, load_config_readonly
    cfg = load_config_readonly()
    route = SimpleNamespace(model=model, provider=provider, api_mode=api_mode, base_url=base_url,
                            max_tokens=max_tokens if max_tokens is not None else getattr(agent, 'max_tokens', None))
    cs = _parse_compression_config(route, cfg)
    return dict(model=model, threshold_percent=cs.threshold, protect_first_n=cs.protect_first,
        protect_last_n=cs.protect_last, summary_target_ratio=cs.target_ratio, summary_model_override=None,
        quiet_mode=getattr(agent, 'quiet_mode', True), base_url=base_url, api_key=api_key,
        config_context_length=context_length, provider=provider, api_mode=api_mode,
        abort_on_summary_failure=cs.abort_on_summary_failure, max_tokens=_output_reservation(route),
        model_thresholds=cs.model_thresholds, threshold_tokens_cap=cs.threshold_tokens,
        proactive_prune_tokens=cs.proactive_prune_tokens, proactive_prune_min_result_chars=cs.proactive_prune_min_chars,
        proactive_prune_min_reclaim_tokens=cs.proactive_prune_min_reclaim, min_tail_user_messages=cs.min_tail_users,
        tail_mode=cs.tail_mode, custom_providers=get_compatible_custom_providers(cfg))


class _Engine(_HostBase):
    """Mixin on the real ContextCompressor, not a proxy. All host accounting lives on self."""

    @property
    def name(self) -> str:
        return 'freehand'

    def __init__(self, rt: Any) -> None:
        self._rt = rt
        self._fh_model = ''
        self._fh_sid: str | None = None
        self._fh_directory: Path | None = None
        self._fh_self = self._fh_configured = self._fh_failed = False
        self._fh_rebuild = False
        self._fh_estimate = self._fh_measured = 0
        # A registered prototype must be a fully formed compressor; its actual route
        # and per-agent settings arrive on the first update_model, before session bind.
        super().__init__(model='', quiet_mode=True)

    def clone_for_agent(self) -> Self:
        return type(self)(self._rt)

    def __getattribute__(self, key: str) -> Any:
        if key in ('_micro_compact_enabled', 'prepared_compaction') and self._fh_self:
            return False if key == '_micro_compact_enabled' else None
        return super().__getattribute__(key)

    def _owner(self, model: str, provider: str) -> tuple[Any, Any]:
        caller = self._rt.caller(self._fh_sid or self._session_id or None, model=model, provider=provider)
        agent = caller.agent
        return caller, agent if getattr(agent, 'context_compressor', None) is self else None

    def _release_path(self) -> None:
        directory = self._fh_directory
        if directory is not None and self._fh_sid:
            with _locked(directory):
                owners = vars(self._rt).setdefault('_freehand_engine_owners', {})
                owner = owners.get(directory)
                if owner is not None and owner() is self:
                    self._rt.set_transcript_path(self._fh_sid, None)
                    owners.pop(directory, None)
        self._fh_directory = None

    def _refresh(self) -> bool:
        try:
            caller, agent = self._owner(self._fh_model, self.provider)
            if agent is not None:
                self.quiet_mode = getattr(agent, 'quiet_mode', self.quiet_mode)
                # Init has no agent in its plugin kwargs. Recover its actual output
                # reservation before the pressure decision, without resetting real usage.
                reserved = getattr(agent, 'max_tokens', None)
                if type(reserved) is int and reserved > 0 and self.max_tokens != reserved:
                    self.max_tokens = reserved
                    self._base_threshold_percent, self.threshold_percent, self.threshold_tokens = self._derive_trigger(
                        self.model, self.context_length, self.provider)
                    self._apply_threshold_tokens_cap()
                    self._tail_token_budget = None
            mode = caller.harness.context == 'self'
            if not mode and self._fh_self:
                self._release_path()
            self._fh_self = mode
        except Exception:
            self._fh_self = False
            log.warning('Could not resolve editable context; using host policy', exc_info=True)
        return self._fh_self

    def update_model(self, model: str, context_length: int, base_url: str = '', api_key: Any = '',
                     provider: str = '', api_mode: str = '', max_tokens: int | None = None) -> None:
        self._fh_model = model
        try:
            if not self._fh_configured:
                self._fh_configured = True
                _, agent = self._owner(model, provider)
                opts = _compressor_options(model, context_length, base_url, api_key, provider, api_mode, agent, max_tokens)
                if self.model_thresholds:
                    opts['model_thresholds'] = self.model_thresholds
                super().__init__(**opts)
            super().update_model(model, context_length, base_url, api_key, provider, api_mode, max_tokens)
            self._fh_measured = 0
        except Exception as err:
            self._fh_failed = True
            self.context_length = context_length
            self.model, self.provider = model, provider
            log.warning('Host compressor could not bind route (%s); compaction disabled', type(err).__name__)
        self._refresh()

    def on_session_start(self, session_id: str, **kwargs: Any) -> None:
        try:
            if self._fh_sid != session_id:
                self._release_path()
            self._fh_sid = session_id
            self._fh_model = kwargs.get('model') or self._fh_model
            if kwargs.get('boundary_reason') == 'compression':
                self._fh_rebuild = True
            if not self._fh_configured and kwargs.get('model'):
                self.update_model(kwargs['model'], kwargs.get('context_length', 0))
            super().on_session_start(session_id, **kwargs)
            if self._refresh():
                directory = self._rt.session_dir(session_id)
                with _locked(directory):
                    state = _State.load(directory / 'engine-state.json', session_id)
                    self._fh_estimate = _size(state.view) if state else 0
        except ViewError:
            self._fh_estimate = 0  # selection replaces an invalid generation using the live body
        except Exception as err:
            log.warning('Context session start failed (%s)', type(err).__name__)

    def _end(self) -> None:
        self._release_path()
        self._fh_sid = None
        self._fh_self = False
        self._fh_estimate = self._fh_measured = 0

    def on_session_end(self, session_id: str, messages: Rows) -> None:
        try:
            if self._fh_sid == session_id:
                self._end()
            super().on_session_end(session_id, messages)
        except Exception as err:
            log.warning('Context session end failed (%s)', type(err).__name__)

    def on_session_reset(self) -> None:
        try:
            self._end()
            self._fh_rebuild = False
            super().on_session_reset()
        except Exception as err:
            log.warning('Context reset failed (%s)', type(err).__name__)

    def select_context(self, request_messages: Rows, *, conversation_messages: Rows | None = None,
                       incoming_message: dict | None = None, budget_tokens: int = 0) -> Rows | None:
        if not self._refresh() or not (sid := self._fh_sid):
            return None
        try:
            directory = self._rt.session_dir(sid)
            window = budget_tokens or self.context_length
            if window:
                window = max(1, window - max(0, self.max_tokens or 0))
            def announce() -> None:
                self._rt.set_transcript_path(sid, directory / 'transcript.json')
                vars(self._rt).setdefault('_freehand_engine_owners', {})[directory] = ref(self)
                self._fh_directory = directory
            with _locked(directory):
                selected, estimate, changed = _select(directory, sid, request_messages, window, self._fh_rebuild, announce)
            self._fh_rebuild, self._fh_estimate = False, estimate
            if changed:
                self._fh_measured = 0
            return selected
        except Exception as err:
            log.warning('Context selection failed (%s); using host request', type(err).__name__)
            return None

    def update_from_response(self, usage: dict[str, Any]) -> None:
        try:
            super().update_from_response(usage)
            self._fh_measured = max(0, usage.get('prompt_tokens') or 0)
        except Exception as err:
            log.warning('Context usage update failed (%s)', type(err).__name__)

    def _emergency(self) -> bool:
        pressure = self._fh_measured or self._fh_estimate
        threshold = float(self._rt.settings.get('context.emergency_threshold', .95))
        return self.context_length > 0 and pressure > self.context_length * threshold

    def should_compress_info(self, prompt_tokens: int | None = None) -> tuple[bool, str | None]:
        try:
            if self._fh_failed:
                return False, None
            if not self._refresh():
                return super().should_compress_info(prompt_tokens)
            if not self._emergency():
                return False, None
            if self._automatic_compression_blocked():
                return False, self._compression_block_reason() or 'blocked'
            return True, None
        except Exception as err:
            log.warning('Context pressure check failed (%s)', type(err).__name__)
            return False, None

    def should_defer_preflight_to_real_usage(self, rough_tokens: int) -> bool:
        return False if self._refresh() or self._fh_failed else super().should_defer_preflight_to_real_usage(rough_tokens)

    def _invalidate(self) -> None:
        self._fh_rebuild = True
        sid = self._fh_sid or self._session_id  # cold gateway /compress binds without session start
        if not sid or not self._fh_self:
            return
        directory = self._rt.session_dir(sid)
        path = directory / 'engine-state.json'
        with _locked(directory):
            state = _State.load(path, sid)
            if state is not None:
                state.rebuild = True
                with TemporaryDirectory(dir=directory) as stage:
                    temp = Path(stage, path.name)
                    fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                    with os.fdopen(fd, 'wb') as stream:
                        stream.write(_json(vars(state)))
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temp, path)
                    dfd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
                    try:
                        os.fsync(dfd)
                    finally:
                        os.close(dfd)
                self._fh_rebuild = False  # whichever clone selects first consumes the invalidation

    def compress(self, messages: Rows, current_tokens: int | None = None, focus_topic: str | None = None,
                 force: bool = False, memory_context: str = '', bypass_cooldown: bool = False) -> Rows:
        mode = self._refresh()
        try:
            self._invalidate()
        except Exception as err:
            log.warning('Could not persist projection invalidation (%s); rebuilding locally', type(err).__name__)
        try:
            if self._fh_failed or (mode and not (force or bypass_cooldown or self._emergency())):
                return messages
        except Exception as err:
            log.warning('Emergency check failed (%s)', type(err).__name__)
            return messages
        # Native cancellation/deadline exceptions belong to the host's attempt fence.
        return super().compress(messages, current_tokens=current_tokens, focus_topic=focus_topic,
                                force=force, memory_context=memory_context, bypass_cooldown=bypass_cooldown)

    def prune_tool_results_only(self, messages: Rows, current_tokens: int | None = None, *,
                                cold_cache: bool = False, turn_start: int | None = None) -> tuple[Rows, int]:
        try:
            if not (self._refresh() or self._fh_failed):
                return super().prune_tool_results_only(messages, current_tokens=current_tokens,
                                                       cold_cache=cold_cache, turn_start=turn_start)
        except Exception as err:
            log.warning('Host result pruning failed (%s)', type(err).__name__)
        return messages, 0


def create_engine(rt: Any) -> _Engine:
    from agent.context_compressor import ContextCompressor

    class FreehandEngine(_Engine, ContextCompressor):
        pass

    return FreehandEngine(rt)


def install(ctx: Any, rt: Any) -> None:
    try:
        engine = create_engine(rt)
    except ImportError:
        # Do not substitute the public ContextEngine ABC: the host gates native
        # compaction safeguards on isinstance(ContextCompressor). Leave it stock.
        log.warning('Freehand context engine unavailable; leaving the host engine registered')
        return
    ctx.register_context_engine(engine)
