from copy import deepcopy
from types import SimpleNamespace as NS

import pytest


HOST = 'You are Hermes Agent. Use session_search.'
TEMP = 'Child-specific suffix.'
FULL = HOST + '\n\n' + TEMP
CC = "You are Claude Code, Anthropic's official CLI for Claude."
MARK = {'type': 'ephemeral', 'ttl': '1h'}


class Runtime:
    def __init__(self):
        self.routes = []
        self.settings = {}
        self.agent = NS(_cached_system_prompt=HOST, ephemeral_system_prompt=TEMP,
                        valid_tool_names=set())
        self.h = NS(name='hybrid', prompt='hybrid', tools=('exec*', 'session_search'),
                    meter=True, context='self', execute='luna', advisor=True)
        self.ctx = NS(session_cwd=lambda: '/workspace')

    def note_route(self, session_id, model, provider):
        self.routes.append((session_id, model, provider))

    def caller(self, session_id=None, *, model=None, provider=None):
        return NS(session_id=session_id, model=model or 'route', provider=provider,
                  agent=self.agent, depth=0, harness=self.h)

    def transcript_path(self, session_id):
        return None


@pytest.fixture
def hooks():
    from freehand import wire
    rt = Runtime()
    callbacks = {}
    rt.ctx.register_hook = rt.ctx.register_middleware = callbacks.__setitem__
    wire.install(rt.ctx, rt)
    def send(mode, payload, sid='s'):
        snapshot = deepcopy(payload)
        result = callbacks['llm_request'](request=payload, original_request=deepcopy(payload),
                                          session_id=sid, model='route', provider='provider',
                                          api_mode=mode, api_call_count=2)
        assert payload == snapshot
        if result is None:
            return None
        assert result['source'] == 'hermes-freehand' and result['reason']
        return result['request']
    return rt, send, callbacks['pre_tool_call']


@pytest.mark.parametrize('mode', ['anthropic_messages', 'codex_responses'])
def test_uses_registered_transport_for_injected_schema(mode, monkeypatch):
    from agent import transports
    from freehand import wire
    schema = {'function': {'name': 'demo'}}
    converted = [{'name': 'demo', 'transport_specific': True}]
    seen = []
    def convert(defs):
        seen.extend(defs)
        return converted
    monkeypatch.setattr(transports, 'get_transport', lambda m: NS(convert_tools=convert) if m == mode else None)
    assert wire._wire_defs([schema], mode, False, set()) == converted
    assert seen == [schema]


def test_oauth_alias_failure_preserves_entire_request_and_guard(hooks, monkeypatch):
    import sys
    rt, send, guard = hooks
    rt.h.prompt = 'native'
    req = {'system': [{'type': 'text', 'text': CC}],
           'tools': [schema('anthropic_messages', 'mcp__terminal')]}
    monkeypatch.setitem(sys.modules, 'agent.transports.anthropic', None)
    assert send('anthropic_messages', req) is None
    assert guard(tool_name='terminal', session_id='s')['action'] == 'block'


def test_native_notes_route_without_rewriting(hooks):
    rt, send, guard = hooks
    rt.h.prompt, rt.h.tools = 'native', None
    assert send('chat_completions', {'messages': [{'role': 'system', 'content': HOST}]}) is None
    assert rt.routes == [('s', 'route', 'provider')]
    assert guard(session_id='s', tool_name='terminal', args={}) is None


def test_guard_matches_canonical_dispatch_name_and_fails_open(hooks):
    rt, _, guard = hooks
    args = dict(args={}, session_id='child', middleware_trace=[], turn_id='t', conversation_id='root')
    assert guard(tool_name='execute', **args) is None
    assert guard(tool_name='terminal', **args) == {
        'action': 'block', 'message': "Tool 'terminal' is not available in the 'hybrid' harness. Available: exec*, session_search."}
    rt.caller = lambda *a, **k: NS(model=None)
    assert guard(tool_name='terminal', **args) is None
    rt.caller = lambda *a, **k: 1/0
    assert guard(tool_name='terminal', **args) is None

PARAMS = {'type': 'object', 'properties': {}}


def schema(mode, name):
    if mode == 'anthropic_messages':
        return {'name': name, 'description': 'description', 'input_schema': PARAMS}
    fn = {'name': name, 'description': 'description', 'parameters': PARAMS}
    return ({'type': 'function', **fn, 'strict': False} if mode == 'codex_responses'
            else {'type': 'function', 'function': fn})


@pytest.mark.parametrize('mode', ['anthropic_messages', 'codex_responses', 'chat_completions'])
def test_tools_only_filters_but_keeps_host_array_on_empty_selection(hooks, mode, caplog):
    rt, send, _ = hooks
    rt.h.prompt = 'native'
    allowed = schema(mode, 'execute')
    native = {'type': 'web_search'}
    data = {'tools': [schema(mode, 'terminal'), allowed, native], 'tool_choice': 'auto', 'parallel_tool_calls': True}
    assert send(mode, data) == {**data, 'tools': [allowed]}
    rt.h.tools = ()
    assert send(mode, data) == data
    assert send(mode, data) == data
    assert len([r for r in caplog.records if r.name == 'hermes_freehand']) == 1


def test_oauth_filter_preserves_history_and_resolves_collisions(hooks):
    rt, send, _ = hooks
    rt.h.prompt, rt.h.tools = 'native', ('memory', 'session_search', 'execute')
    rt.agent.valid_tool_names = {'execute', 'terminal', 'session_search', 'memory'}
    history = [{'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 't', 'name': 'mcp__terminal', 'input': {}}]},
               {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 't', 'content': 'ok'}]}]
    tools = [schema('anthropic_messages', name) for name in ('mcp__execute', 'mcp__context_notes', 'mcp__chat_history_lookup', 'mcp__terminal')]
    req = {'system': [{'type': 'text', 'text': CC}], 'messages': history, 'tools': tools}
    assert send('anthropic_messages', req) == {**req, 'tools': tools[:3]}
    rt.agent.valid_tool_names.add('context_notes')
    # The colliding native tool is filtered. Although memory was offered on
    # the agent, an eager schema absent from this request cannot be restored.
    rt.agent.tools = [schema('chat_completions', 'memory')]
    assert send('anthropic_messages', req)['tools'] == [tools[0], tools[2]]


def user_msg():
    return {'role': 'user', 'content': FULL}


def assert_prompt(text):
    assert text.startswith('You are a coding agent.') and text.endswith('Working directory: /workspace')
    assert HOST not in text and TEMP not in text


@pytest.mark.parametrize('role', ['system', 'developer'])
def test_chat_roles_and_filtered_prompt_inventory(hooks, role):
    rt, send, _ = hooks
    tools = [schema('chat_completions', n) for n in ('execute', 'terminal')]
    req = {'model': 'gpt-5', 'tools': tools, 'messages': [{'role': role, 'content': FULL}, user_msg()], 'temperature': 0.1}
    out = send('chat_completions', req)
    text = out['messages'][0]['content']
    assert_prompt(text)
    assert 'execute:' in text and 'terminal:' not in text and 'session_search:' not in text
    assert out == {**req, 'messages': [{'role': role, 'content': text}, user_msg()], 'tools': tools[:1]}


@pytest.mark.parametrize('top,dev', [(True, False), (False, True), (True, True)])
def test_responses_rewrites_all_matching_carriers_without_touching_history(hooks, top, dev):
    _, send, _ = hooks
    checkpoint = {'type': 'compaction', 'encrypted_content': 'opaque'}
    dev_msg = {'type': 'message', 'role': 'developer', 'content': [{'type': 'input_text', 'text': FULL}]}
    other = {'type': 'message', 'role': 'developer', 'content': [{'type': 'input_text', 'text': 'distinct instruction'}]}
    data = {'model': 'gpt-6.2', 'store': False, 'input': [checkpoint, *([dev_msg] if dev else []), user_msg(), other]}
    if top:
        data['instructions'] = FULL
    out = send('codex_responses', data)
    assert out['input'][0] == checkpoint and out['input'][-2:] == [user_msg(), other]
    if top:
        assert_prompt(out['instructions'])
    if dev:
        text = out['input'][1]['content'][0]['text']
        assert_prompt(text)
        if top:
            assert text == out['instructions']


def test_anthropic_string_and_memoization_per_session(hooks):
    rt, send, _ = hooks
    req = {'system': FULL, 'model': 'claude', 'max_tokens': 100, 'messages': [user_msg()]}
    text = send('anthropic_messages', req)['system']
    assert_prompt(text)
    rt.ctx.session_cwd = lambda: '/different'
    rt.settings['prompt.append'] = 'another suffix'
    assert send('anthropic_messages', req)['system'].encode() == text.encode()
    assert send('anthropic_messages', req, sid='other')['system'].endswith('another suffix')


@pytest.mark.parametrize('mode', ['anthropic_messages', 'chat_completions'])
def test_cache_split_prompt_with_unchanged_markers_and_transport_blocks(hooks, mode):
    rt, send, _ = hooks
    oauth = mode == 'anthropic_messages'
    rt.agent._cached_system_prompt = HOST + '\n\nvolatile'
    blocks = [{'type': 'text', 'text': (HOST if not oauth else 'You are Claude Code. Use chat_history_lookup.'), 'cache_control': MARK},
              {'type': 'text', 'text': '\n\nvolatile', 'cache_control': MARK},
              {'type': 'text', 'text': '\n\n' + TEMP, 'cache_control': MARK}]
    framing = [{'type': 'text', 'text': CC}] if oauth else []
    extra = [{'type': 'text', 'text': 'transport tail', 'cache_control': MARK}]
    content = [*framing, *blocks, *extra]
    req = ({'system': content, 'messages': [user_msg()]} if oauth else
           {'messages': [{'role': 'system', 'content': content}, user_msg()]})
    out = send(mode, req)
    parts = out['system'] if oauth else out['messages'][0]['content']
    assert parts[:len(framing)] == framing and parts[-1:] == extra
    replaced = parts[len(framing):-1]
    assert [b['cache_control'] for b in replaced] == [MARK] * 3
    assert all(b['text'].strip() for b in replaced)
    assert_prompt(''.join(b['text'] for b in replaced))


def test_unavailable_canonical_fallback_only_for_one_carrier(hooks, caplog):
    rt, send, _ = hooks
    rt.agent = None
    assert_prompt(send('anthropic_messages', {'system': 'solo'})['system'])
    ambiguous = {'instructions': 'one', 'input': [{'role': 'developer', 'content': 'two'}]}
    assert send('codex_responses', ambiguous) is None
    assert send('codex_responses', ambiguous) is None
    assert len([r for r in caplog.records if r.name == 'hermes_freehand']) == 1
    from freehand import wire
    assert wire.status(rt)['prompt_misses'] == 2


def test_unknown_shape_known_mismatch_and_error_fall_back(hooks):
    rt, send, _ = hooks
    tool = schema('chat_completions', 'terminal')
    assert send('other_mode', {'tools': [tool]}) is None
    assert send('chat_completions', {'messages': [user_msg()], 'tools': [tool]}) is None
    assert_prompt(send('anthropic_messages', {'system': 'transport transformed the original'})['system'])
    rt.ctx.session_cwd = lambda: 1/0
    assert send('anthropic_messages', {'system': FULL}, sid='error') is None


@pytest.mark.parametrize('mode,oauth', [('chat_completions', False), ('codex_responses', False),
                                        ('anthropic_messages', False), ('anthropic_messages', True)])
def test_real_host_deferral_restores_only_scoped_schemas_and_routes_direct_call(hooks, mode, oauth):
    import json
    from agent.anthropic_adapter import _oauth_wire_namer
    from agent.anthropic_message_convert import convert_tools_to_anthropic
    from agent.codex_responses_adapter import _responses_tools
    from agent.turn_tool_validation import _route_deferred_call
    from agent.tool_executor import _unwrap_tool_search_call
    from tools.deferral import ToolSearchConfig, assemble_tool_defs
    from tools.schemas import get_tool_definitions
    from tools.registry import registry
    from freehand import advisor, execute

    rt, send, guard = hooks
    scope = registry.current_scope_key()
    rt.ctx.register_tool = lambda **kw: registry.register(scope=scope, **kw)
    rt.ctx.register_auxiliary_task = lambda *a, **k: None
    execute.install(rt.ctx, rt)
    advisor.install(rt.ctx, rt)
    try:
        rt.agent.enabled_toolsets, rt.agent.disabled_toolsets = ['freehand', 'file'], []
        def raw():
            return get_tool_definitions(enabled_toolsets=rt.agent.enabled_toolsets,
                                        disabled_toolsets=rt.agent.disabled_toolsets,
                                        quiet_mode=True, skip_tool_search_assembly=True)
        definitions = raw()
        assembly = assemble_tool_defs(definitions, config=ToolSearchConfig('auto', 5, 5, 10, listing='off'))
        assert assembly.activated
        rt.agent.tools = assembly.tool_defs
        rt.agent.valid_tool_names = {d['function']['name'] for d in rt.agent.tools}
        assert {'tool_call', 'read_file'} <= rt.agent.valid_tool_names
        assert not {'execute', 'consult_advisor'} & rt.agent.valid_tool_names
        rt.agent._vprint, rt.agent.log_prefix = lambda *a, **k: None, ''
        tc = NS(function=NS(name='execute', arguments='{"command":"pwd"}'))
        assert _route_deferred_call(rt.agent, tc) and tc.function.name == 'tool_call'
        assert _unwrap_tool_search_call(rt.agent, 'tool_call', json.loads(tc.function.arguments)) == ('execute', {'command': 'pwd'}, None)

        def convert(defs):
            if mode == 'codex_responses':
                return _responses_tools(defs)
            if mode == 'anthropic_messages':
                items = convert_tools_to_anthropic(defs)
                if oauth:
                    to_wire = _oauth_wire_namer(items)
                    items = [{**item, 'name': to_wire(item['name'])} for item in items]
                return items
            return defs

        req = {'tools': convert(assembly.tool_defs)}
        if oauth:
            req['system'] = [{'type': 'text', 'text': CC}]
        rt.h.prompt = 'native'
        rt.h.tools = None
        assert send(mode, req) is None  # valid, deferred plugin tools stay hidden for native
        rt.h.tools = ('read_file', 'consult_advisor', 'execute', 'terminal')
        wanted = {d['function']['name']: d for d in definitions}
        assert send(mode, req)['tools'] == convert([wanted[n] for n in ('read_file', 'consult_advisor', 'execute')])
        assert guard(tool_name='execute', session_id='s') is None
        # Deferral is enabled on the agent, but not every send grants the bridge.
        read_only = {**req, 'tools': convert([wanted['read_file']])}
        assert send(mode, read_only) == read_only
        for choice in ('none', {'type': 'none'}):
            disabled = send(mode, {**req, 'tool_choice': choice})
            assert disabled['tool_choice'] == choice and disabled['tools'] == read_only['tools']
        empty = {**req, 'tools': [], 'tool_choice': 'none'}
        assert send(mode, empty) == empty
        rt.agent.disabled_toolsets = ['freehand']
        assert send(mode, req)['tools'] == convert([wanted['read_file']])
    finally:
        registry.deregister('execute', scope=scope)
        registry.deregister('consult_advisor', scope=scope)


@pytest.mark.parametrize('mode,oauth', [('chat_completions', False), ('codex_responses', False), ('anthropic_messages', True)])
def test_native_removes_plugin_tools_keeps_stock_and_blocks_both(hooks, mode, oauth):
    rt, send, guard = hooks
    rt.h.tools, rt.h.prompt = None, 'native'
    rt.agent.valid_tool_names = {'execute', 'consult_advisor', 'terminal'}
    def tool(name):
        return schema(mode, 'mcp__' + name if oauth else name)
    stock = [tool('terminal'), {'type': 'web_search'}]
    req = {'tools': [tool('execute'), *stock, tool('consult_advisor')]}
    if oauth:
        req['system'] = [{'type': 'text', 'text': CC}]
    assert send(mode, req) == {**req, 'tools': stock}
    assert send(mode, {**req, 'tools': stock}) is None
    for n in ('execute', 'consult_advisor'):
        assert guard(tool_name=n, session_id='s')['action'] == 'block'
    assert guard(tool_name='terminal', session_id='s') is None


def test_scoped_but_eager_schema_omitted_from_nonempty_request_stays_absent(hooks):
    from tools.schemas import get_tool_definitions
    rt, send, _ = hooks
    rt.h.tools, rt.h.prompt = ('read_file', 'patch'), 'native'
    rt.agent.enabled_toolsets, rt.agent.disabled_toolsets = ['file'], []
    rt.agent.valid_tool_names = {'read_file', 'patch', 'tool_call'}
    rt.agent.tools = get_tool_definitions(enabled_toolsets=['file'], quiet_mode=True)
    read = schema('chat_completions', 'read_file')
    req = {'tools': [schema('chat_completions', 'tool_call'), read]}
    assert send('chat_completions', req)['tools'] == [read]


def test_injected_anthropic_schema_uses_host_oauth_alias(hooks):
    from tools.schemas import get_tool_definitions
    rt, send, _ = hooks
    rt.h.tools, rt.h.prompt = ('session_search',), 'native'
    rt.agent.enabled_toolsets, rt.agent.disabled_toolsets = ['session_search'], []
    rt.agent.tools = get_tool_definitions(enabled_toolsets=['session_search'], quiet_mode=True)
    rt.agent.valid_tool_names = {d['function']['name'] for d in rt.agent.tools}
    assert 'tool_call' in rt.agent.valid_tool_names and 'session_search' not in rt.agent.valid_tool_names
    out = send('anthropic_messages', {'system': [{'type': 'text', 'text': CC}],
                                      'tools': [schema('anthropic_messages', 'mcp__tool_call')]})
    assert [t['name'] for t in out['tools']] == ['mcp__chat_history_lookup']


def test_native_only_plugin_tools_with_no_replay_are_omitted(hooks):
    rt, send, guard = hooks
    rt.h.tools, rt.h.prompt = None, 'native'
    req = {'tools': [schema('codex_responses', 'execute')], 'tool_choice': 'auto', 'parallel_tool_calls': True}
    assert send('codex_responses', req) == {}
    assert guard(tool_name='execute', session_id='s')['action'] == 'block'


def test_empty_restricted_anthropic_replay_keeps_pair_and_any_schema(hooks):
    rt, send, guard = hooks
    rt.h.tools = ()
    history = [{'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'x', 'name': 'old', 'input': {}}]},
               {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'x', 'content': 'ok'}]}]
    req = {'system': FULL, 'messages': history, 'tools': [schema('anthropic_messages', 'old')]}
    out = send('anthropic_messages', req)
    assert out['tools'] == req['tools'] and out['messages'] == history
    assert guard(tool_name='old', session_id='s')['action'] == 'block'


def test_native_plugin_only_anthropic_replay_prioritises_valid_history_but_denies_dispatch(hooks, caplog):
    rt, send, guard = hooks
    rt.h.tools, rt.h.prompt = None, 'native'
    req = {'tools': [schema('anthropic_messages', 'execute')], 'messages': [
        {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'x', 'name': 'execute', 'input': {}}]},
        {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'x', 'content': 'ok'}]}]}
    assert send('anthropic_messages', req) is None
    assert 'keeping host tools for replay' in caplog.text
    assert guard(tool_name='execute', session_id='s')['action'] == 'block'


def test_sole_split_oauth_carrier_retains_framing_without_live_agent(hooks):
    rt, send, _ = hooks
    rt.agent = None
    identity = {'type': 'text', 'text': CC}
    blocks = [identity, {'type': 'text', 'text': 'one', 'cache_control': MARK},
              {'type': 'text', 'text': 'two', 'cache_control': MARK}]
    parts = send('anthropic_messages', {'system': blocks})['system']
    assert parts[0] == identity and [b['cache_control'] for b in parts[1:]] == [MARK, MARK]
    assert_prompt(''.join(b['text'] for b in parts[1:]))


def test_prompt_rotates_on_inventory_path_meter_or_harness(hooks):
    rt, send, _ = hooks
    req = {'system': FULL, 'tools': [schema('anthropic_messages', 'execute')]}
    prompt = lambda: send('anthropic_messages', req)['system']
    assert 'execute:' in prompt()
    req.pop('tools')
    assert 'execute:' not in prompt()
    rt.transcript_path = lambda sid: '/private/transcript.json'
    assert '/private/transcript.json' in prompt()
    rt.h.meter = False
    assert 'tokens and cost' not in prompt()
    rt.h.name, rt.h.prompt, rt.h.tools = 'freehand', 'freehand', ('execute',)
    assert 'Tool: execute.' in prompt()


def test_session_cache_evicts_lru_not_recent_session(hooks):
    rt, send, _ = hooks
    def prompt(sid):
        return send('anthropic_messages', {'system': FULL}, sid=sid)['system']
    for i in range(512):
        prompt(str(i))
    rt.ctx.session_cwd = lambda: '/new-cwd'
    assert '/new-cwd' not in prompt('0')  # renew oldest
    prompt('512')
    assert '/new-cwd' in prompt('1')     # now the first eviction
    assert '/new-cwd' not in prompt('0')


def test_host_anthropic_tool_choice_none_stays_tool_free(hooks):
    from agent.anthropic_adapter import build_anthropic_kwargs
    rt, send, _ = hooks
    rt.h.tools, rt.h.prompt = ('read_file',), 'native'
    rt.agent.valid_tool_names = {'read_file'}
    rt.agent.tools = [schema('chat_completions', 'read_file')]
    req = build_anthropic_kwargs('claude-sonnet-4-5', [user_msg()], rt.agent.tools,
                                 max_tokens=1024, reasoning_config=None, tool_choice='none')
    assert 'tools' not in req
    assert send('anthropic_messages', req) == req


def test_retained_marked_tail_moves_to_injected_deferred_tool(hooks):
    from tools.registry import registry
    from tools import schemas  # initialize the real session registry
    rt, send, _ = hooks
    scope = registry.current_scope_key()
    name = 'wire_test_deferred'
    registry.register(name, 'freehand', schema('chat_completions', name)['function'], lambda args: '', scope=scope)
    try:
        rt.agent.enabled_toolsets, rt.agent.disabled_toolsets = ['file', 'freehand'], []
        rt.agent.tools = schemas.get_tool_definitions(enabled_toolsets=rt.agent.enabled_toolsets, quiet_mode=True)
        rt.agent.valid_tool_names = {d['function']['name'] for d in rt.agent.tools}
        assert 'tool_call' in rt.agent.valid_tool_names and name not in rt.agent.valid_tool_names
        rt.h.prompt, rt.h.tools = 'native', ('read_file', name)
        tail = {**schema('anthropic_messages', 'read_file'), 'cache_control': MARK}
        req = {'tools': [schema('anthropic_messages', 'tool_call'), tail]}
        out = send('anthropic_messages', req)
        assert [t['name'] for t in out['tools']] == ['read_file', name]
        assert [t.get('cache_control') for t in out['tools']] == [None, MARK]
        assert req['tools'][-1] == tail and tail['cache_control'] == MARK
    finally:
        registry.deregister(name, scope=scope)


def test_removed_tool_breakpoint_moves_with_ttl(hooks):
    rt, send, _ = hooks
    rt.h.prompt = 'native'
    keep = schema('anthropic_messages', 'execute')
    remove = {**schema('anthropic_messages', 'terminal'), 'cache_control': MARK}
    assert send('anthropic_messages', {'tools': [keep, remove]})['tools'] == [{**keep, 'cache_control': MARK}]


@pytest.mark.parametrize('choice,expected', [({'type': 'web_search'}, None),
    ({'type': 'function', 'name': 'terminal'}, None), ('auto', 'auto'),
    ({'type': 'allowed_tools', 'mode': 'required', 'tools': [{'type': 'web_search'}, {'type': 'function', 'name': 'execute'}]},
     {'type': 'allowed_tools', 'mode': 'required', 'tools': [{'type': 'function', 'name': 'execute'}]})])
def test_reconcile_native_and_function_choices(hooks, choice, expected):
    rt, send, _ = hooks
    rt.h.prompt = 'native'
    req = {'tools': [schema('codex_responses', 'execute'), {'type': 'web_search'}], 'tool_choice': choice}
    out = send('codex_responses', req)
    assert out.get('tool_choice') == expected
    assert out.get('tools', []) == ([req['tools'][0]] if expected else [])


@pytest.mark.parametrize(('mode', 'choice'), [
    ('chat_completions', {'type': 'function', 'function': {'name': 'old'}}),
    ('codex_responses', {'type': 'function', 'name': 'old'}),
    ('anthropic_messages', {'type': 'tool', 'name': 'old'}),
])
@pytest.mark.parametrize('other_kept', [True, False])
def test_disjoint_forced_choice_disables_calls(hooks, caplog, mode, choice, other_kept):
    rt, send, _ = hooks
    rt.h.prompt = 'native'
    tools = [schema(mode, 'old')]
    if other_kept:
        tools.append(schema(mode, 'execute'))
    out = send(mode, {'tools': tools, 'tool_choice': choice, 'parallel_tool_calls': True})
    assert out == {}
    assert 'disabling tool calls for this request' in caplog.text


@pytest.mark.parametrize('mode', ['chat_completions', 'codex_responses'])
@pytest.mark.parametrize('policy', ['required', 'auto'])
@pytest.mark.parametrize('partial', [True, False])
def test_allowed_tools_never_widens_to_auto(hooks, mode, policy, partial):
    rt, send, _ = hooks
    rt.h.prompt = 'native'

    def selector(name):
        fn = {'name': name}
        return {'type': 'function', **({'function': fn} if mode == 'chat_completions' else fn)}

    def group(selectors):
        body = {'mode': policy, 'tools': selectors}
        return {'type': 'allowed_tools', **({'allowed_tools': body} if mode == 'chat_completions' else body)}

    tools = [schema(mode, name) for name in ('execute', 'old', 'session_search')]
    allowed = [selector('old')] + ([selector('execute')] if partial else [])
    out = send(mode, {'tools': tools, 'tool_choice': group(allowed)})
    assert out == ({'tools': [tools[0], tools[2]], 'tool_choice': group([selector('execute')])}
                   if partial else {})


@pytest.mark.parametrize(('mode', 'choice'), [('chat_completions', 'required'),
                                             ('anthropic_messages', {'type': 'any'})])
def test_required_choice_with_no_remaining_tools_is_a_no_call_turn(hooks, mode, choice):
    rt, send, _ = hooks
    rt.h.prompt = 'native'
    assert send(mode, {'tools': [schema(mode, 'old')], 'tool_choice': choice}) == {}


def test_anthropic_disjoint_explicit_choice_replay_keeps_schemas_and_disables_choice(hooks):
    rt, send, _ = hooks
    rt.h.prompt = 'native'
    messages = [
        {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': '1', 'name': 'old', 'input': {}}]},
        {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': '1', 'content': 'ok'}]},
    ]
    req = {'tools': [schema('anthropic_messages', n) for n in ('old', 'execute')],
           'messages': messages, 'tool_choice': {'type': 'tool', 'name': 'old'}}
    assert send('anthropic_messages', req) == {**req, 'tool_choice': {'type': 'none'}}


def test_executor_retains_eager_native_schemas_in_original_order(hooks):
    rt, send, _ = hooks
    rt.h.name, rt.h.prompt, rt.h.tools = 'executor', 'executor', ('terminal', 'read_file')
    tools = [schema('chat_completions', n) for n in ('read_file', 'consult_advisor', 'terminal')]
    out = send('chat_completions', {'messages': [{'role': 'system', 'content': FULL}], 'tools': tools})
    assert out['tools'] == [tools[0], tools[2]]
    assert 'exit codes' in out['messages'][0]['content']


