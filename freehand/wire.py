"""A model-selected harness boundary, not a sandbox: execute is a shell.

Middleware edits the top-level prepared request. Explicit SDK body overrides
and host-derived cache routing keys stay intact. Provider-specific tool aliases
are resolved for Anthropic OAuth, not for alternate Chat/Responses endpoints.
Injected Chat schemas use the standard function shape, not Kimi-specific normalization.
"""

import logging
import re
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from fnmatch import fnmatchcase
from threading import RLock
from typing import Any

log = logging.getLogger('hermes_freehand')


def _allowed(name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(name, pattern) for pattern in patterns)


def _is_oauth(mode: str, request: dict) -> bool:
    system = request.get('system')
    if mode != 'anthropic_messages' or not isinstance(system, list) or not system:
        return False
    # request_hook guards all OAuth imports as one atomic rewrite: preserving
    # the full host request is safer than guessing at an identity block or alias.
    from agent.anthropic_adapter import _CLAUDE_CODE_SYSTEM_PREFIX
    first = system[0]
    return isinstance(first, dict) and first.get('text') == _CLAUDE_CODE_SYSTEM_PREFIX


def _name(tool: Any, mode: str) -> str | None:
    if not isinstance(tool, dict):
        return None
    definition = tool.get('function') if mode == 'chat_completions' else tool
    name = definition.get('name') if isinstance(definition, dict) else None
    return name if isinstance(name, str) and name else None


def _missing(agent: Any, visible: list[str], patterns: tuple[str, ...]) -> list[dict]:
    """Only restore tools the caller reaches through the host's deferral bridge."""
    eager = set(getattr(agent, 'valid_tool_names', ()) or ())
    seen = set(visible)
    if 'tool_call' not in eager or not patterns or all(pattern in seen for pattern in patterns):
        return []

    from .host import deferred_definitions
    candidates = {name: item for name, item in deferred_definitions(agent).items()
                  if name not in eager and name not in seen and _allowed(name, patterns)}
    return [candidates[n] for n in sorted(candidates)]


def _wire_defs(defs: list[dict], mode: str, oauth: bool, occupied: set[str]) -> list[dict]:
    if mode in ('codex_responses', 'anthropic_messages'):
        from agent.transports import get_transport
        transport = get_transport(mode)
        if transport is None:
            return []  # Never inject schemas in a guessed wire format.
        tools = transport.convert_tools(defs) or []
        if oauth and mode == 'anthropic_messages':
            from agent.anthropic_adapter import _apply_oauth_prose_aliases, _oauth_wire_namer
            to_wire = _oauth_wire_namer([*({'name': n} for n in occupied), *tools])
            tools = [{**t, 'name': to_wire(t['name']),
                      'description': _apply_oauth_prose_aliases(t['description'])} for t in tools]
        return tools
    return defs


_PLUGIN_TOOLS = frozenset(('execute', 'consult_advisor'))


# Distinguish an unsatisfiable selector from an absent (or null) tool_choice.
_CHOICE_CONFLICT = object()


def _choice(choice: Any, kept: list[dict], mode: str) -> Any:
    if isinstance(choice, str):
        if choice in ('auto', 'none') or (kept and choice in ('required', 'any')):
            return choice
        return choice if any(_name(t, mode) == choice for t in kept) else _CHOICE_CONFLICT
    if not isinstance(choice, dict):
        return choice
    kind = choice.get('type')
    if kind == 'allowed_tools':
        group = choice.get('allowed_tools', choice)
        if not isinstance(group, dict) or not isinstance(group.get('tools'), list):
            return _CHOICE_CONFLICT
        allowed = [t for t in group['tools'] if isinstance(t, dict)
                   and _choice(t, kept, mode) is not _CHOICE_CONFLICT]
        if not allowed:
            return _CHOICE_CONFLICT
        group = {**group, 'tools': allowed}
        return {**choice, 'allowed_tools': group} if 'allowed_tools' in choice else group
    if name := _name(choice, mode):
        return choice if any(_name(t, mode) == name and (mode == 'anthropic_messages'
                             or t.get('type') == kind) for t in kept) else _CHOICE_CONFLICT
    if kind in ('auto', 'none') or (kept and kind in ('any', 'required')):
        return choice
    if kind and kind not in ('function', 'tool') and any(t.get('type') == kind for t in kept):
        return choice
    return _CHOICE_CONFLICT


def _has_anthropic_tool_history(request: dict, mode: str) -> bool:
    if mode != 'anthropic_messages':
        return False
    return any(isinstance(block, dict) and block.get('type') in ('tool_use', 'tool_result')
               for msg in request.get('messages', ()) if isinstance(msg, dict) and isinstance(msg.get('content'), list)
               for block in msg['content'])


def _tools(out: dict, mode: str, caller: Any, oauth: bool, state: '_WireState') -> list[str]:
    patterns = caller.harness.tools
    original = out.get('tools')
    if not isinstance(original, list) or not original:
        return []  # The host intentionally sends some requests without tools.
    kept, visible = [], []
    has_bridge = False
    offered = getattr(caller.agent, 'valid_tool_names', ()) or ()
    for tool in original:
        name = _name(tool, mode)
        if oauth and name and name.startswith('mcp__'):
            # Same inverse and collision precedence used by the response parser.
            from agent.transports.anthropic import _unprefix_oauth_tool_name
            name = _unprefix_oauth_tool_name(name, offered)
        has_bridge = has_bridge or name == 'tool_call'
        if (patterns is None and name not in _PLUGIN_TOOLS) or (patterns is not None and name and _allowed(name, patterns)):
            kept.append(tool)
            if name:
                visible.append(name)
    if patterns is None and len(kept) == len(original):
        return visible  # Native is byte-for-byte stock, including provider-native tools.

    tail = original[-1]
    tail_index = len(kept) - 1 if kept and kept[-1] is tail else None
    choice = out.get('tool_choice')
    choice_kind = choice.get('type') if isinstance(choice, dict) else choice
    missing = _missing(caller.agent, visible, patterns) if patterns and has_bridge and choice_kind != 'none' else []
    if missing:
        wire_names = {_name(tool, mode) for tool in kept}
        for definition, tool in zip(missing, _wire_defs(missing, mode, oauth, set(offered).union(visible))):
            wire_name = _name(tool, mode)
            if wire_name not in wire_names:
                kept.append(tool)
                wire_names.add(wire_name)
                visible.append(definition['function']['name'])
    choice = _choice(out.get('tool_choice'), kept, mode)
    if choice is _CHOICE_CONFLICT:
        # Request middleware cannot reject a turn. Never drop a disjoint choice
        # while leaving callable tools (including provider-executed tools).
        log.warning('Host tool_choice conflicts with the Freehand harness for session %r; '
                     'disabling tool calls for this request.', caller.session_id)
        out.pop('parallel_tool_calls', None)
        if _has_anthropic_tool_history(out, mode):
            # Keep declarations for replay, but prohibit any new call.
            out['tool_choice'] = {'type': 'none'}
        else:
            out.pop('tools', None)
            out.pop('tool_choice', None)
        return []
    if kept:
        if kept[-1] is not tail and isinstance(tail, dict) and 'cache_control' in tail:
            if tail_index is not None:
                kept[tail_index] = {k: v for k, v in tail.items() if k != 'cache_control'}
            kept[-1] = {**kept[-1], 'cache_control': tail['cache_control']}
        out['tools'] = kept
        if 'tool_choice' in out:
            if choice is None:
                out.pop('tool_choice')
            else:
                out['tool_choice'] = choice
    elif original and (patterns is not None or _has_anthropic_tool_history(out, mode)):
        # Removing the last schema can invalidate already-converted tool history.
        # Preserve the host array and choices; dispatch still checks every call.
        state.warn_empty(caller.session_id)
    else:
        # C1: a stock caller whose only schemas were ours gets no plugin tools
        # at all, unless the M1 replay constraint above requires a declaration.
        for key in ('tools', 'tool_choice', 'parallel_tool_calls'):
            out.pop(key, None)
    return visible


# A run is adjacent text in one system carrier. Paths let us copy only branches
# we change, without deep-copying the conversation or mutating host-owned data.
_Path = tuple[str | int, ...]
_Run = list[tuple[_Path, str]]


def _runs(content: Any, path: _Path, skip: int = 0) -> Iterator[_Run]:
    if isinstance(content, str) and content.strip():
        yield [(path, content)]
    elif isinstance(content, list):
        run: _Run = []
        for i, part in enumerate(content[skip:], skip):
            if (isinstance(part, dict) and part.get('type') in ('text', 'input_text')
                    and isinstance(part.get('text'), str) and part['text']):
                run.append(((*path, i, 'text'), part['text']))
            elif run:
                yield run
                run = []
        if run:
            yield run


def _carriers(mode: str, req: dict, oauth: bool) -> Iterator[_Run]:
    if mode == 'anthropic_messages':
        yield from _runs(req.get('system'), ('system',), skip=int(oauth))
    elif mode == 'codex_responses':
        yield from _runs(req.get('instructions'), ('instructions',))
        for i, row in enumerate(req.get('input') or []):
            if (isinstance(row, dict) and row.get('role') == 'developer'
                    and row.get('type') in (None, 'message')):
                yield from _runs(row.get('content'), ('input', i, 'content'))
    elif mode == 'chat_completions':
        rows = req.get('messages')
        if (isinstance(rows, list) and rows and isinstance(rows[0], dict)
                and rows[0].get('role') in ('system', 'developer')):
            yield from _runs(rows[0].get('content'), ('messages', 0, 'content'))


def _canonical(agent: Any, oauth: bool) -> list[str]:
    base = getattr(agent, '_cached_system_prompt', None)
    if not isinstance(base, str) or not base.strip():
        return []
    tail = getattr(agent, 'ephemeral_system_prompt', None)
    texts = [(base + '\n\n' + tail).strip(), base] if tail else [base]
    if oauth:
        # The adapter transforms prose before middleware. Apply the same transform
        # to scratch text, not the live system blocks, tools or history.
        from agent.anthropic_adapter import _apply_claude_code_identity
        texts = [_apply_claude_code_identity(t, [], [], str)[1]['text'] for t in texts]
    return texts


def _matches(runs: list[_Run], canonical: list[str]) -> Iterator[tuple[_Run, int, int]]:
    found = False
    for run in runs:
        joined = ''.join(value for _, value in run)
        for text in canonical:  # effective prompt first; base alone on overrides
            if text != canonical[0] and joined != text:
                continue  # A transformed ephemeral tail must not survive a base-only match.
            start = joined.find(text)
            if start != -1:
                found = True
                yield run, start, start + len(text)
                break
    if not found and len(runs) == 1:
        # A cache split doesn't make extra carriers. Disjoint text runs around
        # nontext content, or multiple developer/system containers, are ambiguous.
        yield runs[0], 0, sum(len(text) for _, text in runs[0])


def _set(obj: Any, path: _Path, value: str) -> Any:
    if not path:
        return value
    key = path[0]
    clone = obj.copy()
    clone[key] = _set(obj[key], path[1:], value)
    return clone


def _replace(out: dict, run: _Run, start: int, end: int, rendered: str) -> dict:
    # Keep unrelated text, marker count and block order. Blank text at a cache
    # breakpoint is invalid on Anthropic, so divide at deterministic word boundaries.
    offset = 0
    touched = []
    for path, text in run:
        if offset < end and start < offset + len(text):
            touched.append((path, text[:max(0, start - offset)], text[end-offset:]))
        offset += len(text)
    n = len(touched)
    cuts = [0]
    if n > 1:
        words = [m.start() for m in re.finditer(r'\S+', rendered)]
        if len(words) < n:
            raise ValueError('Too many prompt blocks to preserve cache breakpoints')
        cuts.extend(words[i * len(words) // n] for i in range(1, n))
    cuts.append(len(rendered))
    for i, (path, prefix, suffix) in enumerate(touched):
        out = _set(out, path, prefix + rendered[cuts[i]:cuts[i+1]] + suffix)
    return out


@dataclass
class _Session:
    signature: tuple | None = None
    rendered: str = ''
    missed: bool = False
    empty: bool = False


class _WireState:
    def __init__(self) -> None:
        self.lock = RLock()
        self.sessions: OrderedDict[str | None, _Session] = OrderedDict()
        self.misses = 0

    def _session(self, sid: str | None) -> _Session:
        # Called under lock. Warning IDs expire alongside the cached prompt.
        if sid not in self.sessions:
            if len(self.sessions) >= 512:
                self.sessions.popitem(last=False)
            self.sessions[sid] = _Session()
        self.sessions.move_to_end(sid)
        return self.sessions[sid]

    def miss(self, sid: str | None, mode: str) -> None:
        with self.lock:
            self.misses += 1
            session = self._session(sid)
            if not session.missed:
                session.missed = True
                log.warning('No identifiable host prompt for session %r (%s); leaving request unchanged', sid, mode)

    def warn_empty(self, sid: str | None) -> None:
        with self.lock:
            session = self._session(sid)
            if not session.empty:
                session.empty = True
                log.warning('No schemas left for session %r; keeping host tools for replay. Dispatch guard still applies.', sid)

    def prompt(self, rt: Any, caller: Any, names: list[str]) -> str:
        from .prompts import render_snapshot
        sid, h = caller.session_id, caller.harness
        path = rt.transcript_path(sid) if h.context == 'self' else None
        if not sid:  # No identity: never share another caller's memory.
            return render_snapshot(rt, caller, names, path)
        signature = (h.name, h.prompt, tuple(names), path, h.meter, h.execute, h.advisor)
        with self.lock:
            session = self._session(sid)
            if session.signature != signature:
                session.rendered = render_snapshot(rt, caller, names, path)
                session.signature = signature
            return session.rendered


def status(rt: Any) -> dict[str, int]:
    """Misses for this installation only; separate profiles do not share counters."""
    state = rt._freehand_wire
    with state.lock:
        return {'prompt_misses': state.misses}


def install(ctx: Any, rt: Any) -> None:
    state = rt._freehand_wire = _WireState()

    def request_hook(*, request: dict, model: str | None = None, provider: str | None = None,
                     session_id: str = '', api_mode: str = '', **kw: Any) -> dict | None:
        try:
            rt.note_route(session_id, model, provider)
            caller = rt.caller(session_id, model=model, provider=provider)
            if api_mode not in ('chat_completions', 'anthropic_messages', 'codex_responses'):
                if caller.harness.prompt != 'native':
                    state.miss(caller.session_id, api_mode)
                return None
            out = dict(request)
            oauth = _is_oauth(api_mode, out)
            if caller.harness.prompt != 'native':
                runs = list(_carriers(api_mode, out, oauth))
                matches = list(_matches(runs, _canonical(caller.agent, oauth)))
                if not matches:
                    state.miss(caller.session_id, api_mode)
                    return None
                names = _tools(out, api_mode, caller, oauth, state)
                rendered = state.prompt(rt, caller, names)
                for run, start, end in matches:
                    out = _replace(out, run, start, end, rendered)
            else:
                _tools(out, api_mode, caller, oauth, state)
                if caller.harness.tools is None and out == request:
                    return None
            return {'request': out, 'source': 'hermes-freehand', 'reason': caller.harness.name}
        except ImportError as exc:
            # In particular, do not guess an OAuth prefix, alias, or transformed
            # prompt. Keep the whole original request; the dispatch guard still runs.
            log.warning('Freehand wire adapter unavailable (%s); preserving request', exc.name)
        except Exception:
            log.exception('Freehand request middleware skipped')
        return None

    def guard(*, tool_name: str, session_id: str | None = None, **kw: Any) -> dict | None:
        try:
            caller = rt.caller(session_id)
            if caller.model is None and tool_name not in _PLUGIN_TOOLS:
                return None
            h = caller.harness
            if h.tools is None and tool_name in _PLUGIN_TOOLS:
                return {'action': 'block', 'message':
                        f"Freehand tool '{tool_name}' is not available in the '{h.name}' harness."}
            if h.tools is not None and not _allowed(tool_name, h.tools):
                return {'action': 'block', 'message':
                        f"Tool '{tool_name}' is not available in the '{h.name}' harness. "
                        f"Available: {', '.join(h.tools)}."}
        except Exception:
            log.exception('Freehand pre_tool_call guard skipped')
        return None

    ctx.register_middleware('llm_request', request_hook)
    ctx.register_hook('pre_tool_call', guard)
