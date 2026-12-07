"""Offline host-contract and durable projection regressions for Hermes v0.23.6."""
from copy import deepcopy
import hashlib
import json
import logging
import time
from types import SimpleNamespace as NS

import pytest


def user(text):
    return {'role': 'user', 'content': text}


def assistant(text):
    return {'role': 'assistant', 'content': text}


def call(ident):
    return {'role': 'assistant', 'content': None, 'tool_calls': [
        {'id': ident, 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{}'}}]}


def result(ident, text='result'):
    return {'role': 'tool', 'tool_call_id': ident, 'content': text}


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_DISABLE_LAZY_INSTALLS', '1')
    from freehand.runtime import Runtime
    from freehand.settings import Settings
    from freehand.engine import install
    from hermes_cli import config
    monkeypatch.setattr(config, 'load_config_readonly', lambda: {'compression': {'protect_last_n': 14}})
    rt = Runtime(None, Settings(lambda *a: None), None)
    monkeypatch.setattr(rt, 'data_dir', lambda: tmp_path)
    registered = []
    install(NS(register_context_engine=registered.append), rt)
    prototype, = registered

    def start(sid='root', model='claude-mythos-test', window=128000):
        e = prototype.clone_for_agent()
        e.update_model(model, window)
        e.bind_session_state(session_id=sid)
        e.on_session_start(sid, platform='cli', model=model, context_length=window, conversation_id=None)
        return e

    return rt, start


def test_effective_output_reservation_uses_public_provider_policy(monkeypatch):
    import providers
    from agent import agent_init
    from agent.gemini_model_family import GEMINI_DEFAULT_MAX_OUTPUT_TOKENS
    from freehand.engine import _compressor_options
    monkeypatch.delattr(agent_init, '_compressor_max_tokens')
    monkeypatch.setattr(providers, 'get_provider_profile', lambda p: NS(implicit_max_output_tokens=lambda **kw: 4096) if p == 'demo' else None)
    def opts(url, provider, cap):
        return _compressor_options('demo', 128000, url, '', provider, '', None, cap)
    assert opts('', 'demo', 256)['max_tokens'] == 256
    assert opts('', 'demo', None)['max_tokens'] == 4096
    assert opts('https://generativelanguage.googleapis.com/v1beta/', '', None)['max_tokens'] == GEMINI_DEFAULT_MAX_OUTPUT_TOKENS
    assert opts('', '', None)['max_tokens'] is None


def test_native_contract(rig, monkeypatch):
    from agent.context_compressor import ContextCompressor
    from agent.conversation_compression import _automatic_compression_gate_blocks, _snapshot_compressor_attempt_state
    from agent.subagents.spawn import _apply_child_compression_cap
    from gateway.session_mutation_compress import _plugin_engine
    from freehand import runtime
    rt, start = rig
    e = start(model='native')
    assert isinstance(e, ContextCompressor) and e.name == 'freehand'
    assert e.select_context([user('plain')]) is None and rt.transcript_path('root') is None
    assert e.protect_last_n == 14 and e.context_length == 128000
    for name in ('get_active_compression_failure_cooldown', '_load_fallback_compression_streak',
                 '_load_ineffective_compression_count', '_automatic_compression_blocked', 'record_completed_compaction'):
        assert getattr(type(e), name) is getattr(ContextCompressor, name)
    agent = NS(context_compressor=e, model='native', session_id='root', provider='', base_url='',
               max_tokens=16384, quiet_mode=False)
    monkeypatch.setattr(runtime, '_get_active_agent', lambda: agent)
    e.update_from_response({'prompt_tokens': 70, 'completion_tokens': 9, 'total_tokens': 79})
    assert not e.should_compress(0)
    assert e.max_tokens == 16384 and e.last_total_tokens == 79 and not e.quiet_mode
    assert e.threshold_tokens == e.preview_threshold_tokens('native', 128000)
    assert _snapshot_compressor_attempt_state(e)['compression_count'] == 0
    type(e).record_completed_compaction(e, used_fallback=False, feasibility_skip=False)
    assert e._verify_compaction_cleared_threshold
    e._structural_no_op_backoff_until = time.monotonic() + 300
    assert _automatic_compression_gate_blocks(agent, False)
    _apply_child_compression_cap(agent, {'compression_threshold_tokens': 35000})
    assert e.pin_task_turn and e.threshold_tokens <= 35000
    assert _plugin_engine(None, None, {}, 'native', {}, agent, 'root', None) is None
    e.on_session_end('root', [])
    e.on_session_reset()
    assert e.last_prompt_tokens == 0


def test_projection_and_resume_preserve_wire_bytes(rig):
    rt, start = rig
    e = start()
    head = [{'role': 'system', 'content': 'private'}, {'role': 'developer', 'content': 'rules'}]
    anchor = user([{'type': 'text', 'text': 'question'}])
    body = [user('old'), assistant('old answer'), anchor]
    original = deepcopy(body)
    assert e.select_context(head + body) == head + body
    path = rt.transcript_path('root')
    assert json.loads(path.read_bytes()) == body and path.read_text().startswith('[\n {\n  ')
    path.write_text(json.dumps([anchor]))
    extended = body + [call('a'), result('a')]
    picked = e.select_context(head + extended)
    assert picked == head + [anchor] + extended[-2:]
    expected = json.dumps(picked)
    picked[2]['content'][0]['text'] = 'client change'
    assert body == original
    assert json.dumps(start().select_context(head + extended)) == expected
    assert start('child').select_context(body) == body
    assert rt.transcript_path('child') != path


@pytest.mark.parametrize('bad,reason', [('{bad', 'JSON'), ([{'role': 'system', 'content': 's'}], 'role'),
    ([result('x')], 'tool'), ([call('x')], 'result'), ([call('x'), user('interrupted'), result('x')], 'result'),
    ([{'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'x'}]}, result('x')], 'tool'),
    ([user([{'type': 'text'}])], 'content'), ('[{"role":"user","content":"keep","cost":NaN}]', 'JSON'),
    ([assistant('x' * 3100), user('keep')], 'context'),
    ([user('changed')], 'user')])
def test_rejected_edits_keep_previous_view(rig, bad, reason):
    rt, start = rig
    e = start(window=1000)
    rows = [user('keep')]
    e.select_context(rows)
    rt.transcript_path('root').write_text(bad if isinstance(bad, str) else json.dumps(bad))
    selected = e.select_context(rows)
    assert selected[-1]['content'].startswith('keep\n[harness] transcript edit rejected:')
    assert reason in selected[-1]['content']
    assert selected == e.select_context(rows) and rows == [user('keep')]


def test_merged_frames_and_size_and_shrink(rig):
    rt, start = rig
    e = start()
    rows = [user('anchor')]
    e.select_context(rows)
    path = rt.transcript_path('root')
    path.write_text(json.dumps(rows + [call('b'), result('b', 'edited')]))
    live = rows + [call('b'), result('b', 'LIVE')]
    out = e.select_context(live)
    assert len(out) == 3 and out[-1]['content'].startswith('LIVE\n[harness] transcript edit rejected:')
    path.write_text(json.dumps([assistant('x' * 300), rows[0], call('b'), result('b', 'smaller')]))
    growing = live + [assistant('y' * 500)]
    out = e.select_context(growing, budget_tokens=340)
    assert out[-1]['content'].startswith('y' * 500) and 'context' in out[-1]['content']
    assert not any('x' * 300 in str(row) for row in out)
    path.write_text(json.dumps([assistant('x' * 500), rows[0]]))
    assert 'x' * 500 in str(e.select_context(growing))
    e.update_model(e.model, 100)
    assert 'x' * 500 not in str(e.select_context(growing))


def test_host_rebuild_beats_pending_edit(rig):
    rt, start = rig
    e = start()
    rows = [user('old'), assistant('answer'), user('current')]
    e.select_context(rows)
    path = rt.transcript_path('root')
    path.write_text(json.dumps([user('current')]))
    fresh = [user('CURRENT'), call('b'), result('b', 'LATEST'), user('final')]
    out = e.select_context(fresh)
    assert out[:-1] == fresh[:-1] and out[-1]['content'].startswith('final\n[harness]')
    assert e.select_context(fresh) == out
    assert e.select_context(fresh + [assistant('ok')])[-1] == assistant('ok')


def test_no_edit_decoration_drift_is_silent(rig):
    _, start = rig
    e = start()
    e.select_context([user('question + hook')])
    assert e.select_context([user('question'), user('next')]) == [user('question'), user('next')]


def test_emergency_uses_projected_pressure_and_forced_noop_rebuilds(rig, monkeypatch):
    from agent.context_compressor import ContextCompressor
    rt, start = rig
    e = start(window=1000)
    rows = [assistant('z' * 2600), user('current')]
    e.select_context(rows)
    path = rt.transcript_path('root')
    path.write_text(json.dumps([rows[-1]]))
    assert e.select_context(rows) == [rows[-1]]
    assert not e.should_compress(999999) and e.should_compress_info(999999) == (False, None)
    assert not e.should_compress_preflight(rows)
    assert e.prune_tool_results_only(rows) == (rows, 0)
    calls = []
    monkeypatch.setattr(ContextCompressor, 'compress', lambda self, messages, **kw: calls.append((messages, kw)) or messages)
    assert e.compress(rows, current_tokens=999999) is rows and not calls
    e.update_from_response({'prompt_tokens': 950})
    assert not e.should_compress(999999)
    e.update_from_response({'prompt_tokens': 951})
    assert e.should_compress(0)
    assert e.compress(rows, current_tokens=2, bypass_cooldown=True) is rows
    assert calls[-1][0] is rows and calls[-1][1]['bypass_cooldown']
    assert e.select_context(rows)[0] == rows[0]


def test_open_tool_frame_is_not_editable_until_complete(rig):
    rt, start = rig
    e = start()
    prefix = [assistant('history'), user('live')]
    partial = prefix + [call('x')]
    assert e.select_context(partial) == partial
    path = rt.transcript_path('root')
    assert json.loads(path.read_bytes()) == prefix
    path.write_text(json.dumps([prefix[-1]]))
    out = e.select_context(partial + [result('x', 'LIVE')])
    assert out == [prefix[-1], call('x'), result('x', 'LIVE')]


def test_retained_tool_id_colliding_with_later_open_frame_restores_live_body(rig):
    rt, start = rig
    e = start()
    live = [assistant('original history'), user('anchor')]
    e.select_context(live)
    path = rt.transcript_path('root')
    edited = [live[-1], call('x'), result('x', 'edited result')]
    path.write_text(json.dumps(edited))
    assert e.select_context(live) == edited

    later = live + [call('x')]
    out = e.select_context(later)  # no new edit on disk
    assert len(out) == len(later) and out[0] == live[0] and out[-1] == later[-1]
    assert out[1]['content'].startswith('anchor\n[harness]')
    assert 'host context restored' in out[1]['content']
    assert json.loads(path.read_bytes()) == out[:-1]
    assert start().select_context(later + [result('x', 'live result')]) == out + [result('x', 'live result')]


def test_noop_compress_invalidates_across_clones(rig, monkeypatch):
    from agent.context_compressor import ContextCompressor
    rt, start = rig
    first, other = start(), start()
    rows = [assistant('history'), user('anchor')]
    first.select_context(rows)
    rt.transcript_path('root').write_text(json.dumps([rows[-1]]))
    assert first.select_context(rows) == [rows[-1]]
    monkeypatch.setattr(ContextCompressor, 'compress', lambda self, messages, **kw: messages)
    assert first.compress(rows, force=True) is rows
    assert other.select_context(rows)[0] == rows[0]


def test_real_host_init_installs_prepare_ahead_and_route_options(rig, monkeypatch):
    from agent import agent_init, model_metadata
    from agent.prepared_compaction import PreparedCompaction
    rt, start = rig
    prototype = start(model='native').clone_for_agent()
    agent = NS(model='native', api_mode='', base_url='', provider='', quiet_mode=True,
               session_id='new-id', api_key='', max_tokens=1024)
    cfg = {'compression': {'prepare_ahead': True, 'micro_compact': True, 'model_thresholds': {'native': .9}}}
    cs = agent_init._parse_compression_config(agent, cfg)
    monkeypatch.setattr(agent_init, '_select_context_engine', lambda _cfg: prototype)
    monkeypatch.setattr(model_metadata, 'get_model_context_length', lambda *args, **kw: 128000)
    agent_init._build_context_engine(agent, cfg, cs, [], 128000, None)
    assert isinstance(prototype.prepared_compaction, PreparedCompaction) and prototype._micro_compact_enabled
    assert prototype.model_thresholds == {'native': .9} and prototype._session_id == 'new-id'
    prototype.update_model('claude-mythos-test', 128000)
    assert prototype.prepared_compaction is None and not prototype._micro_compact_enabled
    prototype.update_model('native', 128000)
    assert isinstance(prototype.prepared_compaction, PreparedCompaction) and prototype._micro_compact_enabled


def test_late_child_lineage_disables_projection(rig, monkeypatch):
    rt, start = rig
    monkeypatch.setenv('FREEHAND_FORCE', 'freehand')
    e = start('child', 'native')
    assert e.select_context([user('a')]) == [user('a')]
    rt.note_lineage('child', 'parent', 1)
    assert e.select_context([user('a')]) is None and rt.transcript_path('child') is None


@pytest.mark.parametrize('corruption', ['wrong session', 'wrong version', 'invalid frame', 'orphan', 'bad JSON'])
def test_invalid_state_rebuilds_live(rig, corruption):
    rt, start = rig
    e = start()
    rows = [user('live')]
    e.select_context(rows)
    path = rt.transcript_path('root')
    state = path.with_name('engine-state.json')
    data = json.loads(state.read_bytes())
    if corruption == 'wrong session':
        data['session_id'] = 'someone else'
    elif corruption == 'wrong version':
        data['version'] = -1
    elif corruption == 'invalid frame':
        data['view'] = [result('orphan')]
    if corruption == 'orphan':
        state.unlink()
    else:
        state.write_text('{' if corruption == 'bad JSON' else json.dumps(data))
    path.write_text(json.dumps([assistant('STALE'), rows[0]]))
    out = start().select_context(rows)
    assert len(out) == 1 and out[0]['content'].startswith('live\n[harness]')
    assert json.loads(state.read_bytes())['session_id'] == 'root'


def test_deliberate_repeat_of_previous_transcript_prunes_new_row(rig):
    rt, start = rig
    e = start()
    rows = [assistant('old answer'), user('anchor')]
    e.select_context(rows)
    path = rt.transcript_path('root')
    anchor_only = json.dumps([rows[-1]]).encode()
    path.write_bytes(anchor_only)
    live = rows + [assistant('new answer')]
    assert e.select_context(live) == live[-2:]
    path.write_bytes(anchor_only)
    assert start().select_context(live) == [rows[-1]]
    assert json.loads(path.read_bytes()) == [rows[-1]]


@pytest.mark.parametrize('published', [1, 2])
def test_crash_between_renames_and_overlapping_clones(rig, monkeypatch, published):
    from freehand import engine
    rt, start = rig
    a, b = start(), start()
    rows = [user('old'), assistant('old answer'), user('current')]
    a.select_context(rows)
    assert b.select_context(rows) == rows
    path = rt.transcript_path('root'); state = path.with_name('engine-state.json')
    old = json.dumps([rows[-1]]).encode()
    path.write_bytes(old)
    live = rows + [call('x'), result('x')]
    snapshots = []
    replace = engine.os.replace
    with monkeypatch.context() as m:
        def record(src, dst):
            replace(src, dst)
            snapshots.append((dst.name, state.read_bytes(), path.read_bytes()))
        m.setattr(engine.os, 'replace', record)
        expected = [rows[-1], *live[-2:]]
        assert a.select_context(live) == expected
    assert [name for name, _, _ in snapshots] == [state.name, path.name, state.name]
    final = json.loads(state.read_bytes())
    assert final['previous'] is None and final['written'] == hashlib.sha256(path.read_bytes()).hexdigest()
    _, interrupted_state, interrupted_text = snapshots[published - 1]
    assert json.loads(interrupted_state)['previous'] == hashlib.sha256(old).hexdigest()
    state.write_bytes(interrupted_state)
    path.write_bytes(interrupted_text)
    assert b.select_context(live) == expected
    assert start().select_context(live) == expected


def test_session_start_model_and_route_changes(rig):
    rt, start = rig
    e = start(model='native')
    e.on_session_start('root', model='claude-mythos-test', context_length=128000)
    rows = [user('test')]
    assert e.select_context(rows) == rows
    e.update_model('native', 128000)
    assert e.select_context(rows) is None and rt.transcript_path('root') is None


def test_concurrent_same_session_selections(rig):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    rt, start = rig
    engines = [start(), start()]
    rows = [user('old'), assistant('old answer'), user('live')]
    engines[0].select_context(rows)
    rt.transcript_path('root').write_text(json.dumps([rows[-1]]))
    live = rows + [call('a'), result('a')]
    barrier = Barrier(2)

    def select(e):
        barrier.wait(timeout=5)
        return e.select_context(live)

    with ThreadPoolExecutor(2) as pool:
        outputs = list(pool.map(select, engines))
    assert outputs == [[rows[-1], *live[-2:]]] * 2
    assert start().select_context(live) == outputs[0]


def test_bounded_files_and_exception_rollback(rig, monkeypatch):
    from freehand import engine
    rt, start = rig
    e = start(); rows = [user('live')]; e.select_context(rows)
    path = rt.transcript_path('root'); state = path.with_name('engine-state.json')
    monkeypatch.setattr(engine, '_MAX_TRANSCRIPT_BYTES', 3000)
    monkeypatch.setattr(engine, '_MAX_STATE_BYTES', 6000)
    path.write_bytes(b' ' * 3001)
    out = e.select_context(rows)
    assert 'edit rejected' in out[-1]['content'] and 'limit' in out[-1]['content']
    state.write_bytes(b' ' * 6001)
    assert 'state' in e.select_context(rows)[-1]['content']
    before = path.read_bytes(), state.read_bytes()
    with monkeypatch.context() as m:
        def fail(*args): raise OSError('publication failed')
        m.setattr(rt, 'set_transcript_path', fail)
        assert e.select_context(rows + [assistant('next')]) is None
    assert (path.read_bytes(), state.read_bytes()) == before


def test_real_builder_selector_sanitizer(rig):
    from agent.turn_context import build_api_messages, compose_user_api_content
    from agent.conversation_loop import _apply_context_engine_selection
    from agent.agent_runtime_helpers import sanitize_api_messages
    rt, start = rig
    e = start()
    agent = NS(context_compressor=e, session_id='root', _current_turn_timestamp=1000,
               ephemeral_system_prompt='', _copy_reasoning_content_for_api=lambda *a: None,
               _should_sanitize_tool_calls=lambda: False)

    def send(rows, idx):
        original = deepcopy(rows)
        request, _ = build_api_messages(agent, rows, current_turn_user_idx=idx, ext_prefetch_cache='recall',
            plugin_user_context='hook', moa_config=None, active_system_prompt='sys')
        selected = _apply_context_engine_selection(agent, request, rows, rows[idx], logger=logging.getLogger('test'))
        wire = sanitize_api_messages(selected)
        assert rows == original
        return wire

    rows = [dict(user('question'), api_content=compose_user_api_content('question', 'recall', 'hook'))]
    first = send(rows, 0)
    rows.extend([call('1'), result('1', 'one')]); one = send(rows, 0)
    assert one[:len(first)] == first and one[-1]['content'] == 'one'
    rt.transcript_path('root').write_text(json.dumps(first[1:]))  # delete a finished exchange
    rows.extend([call('2'), result('2', 'two')]); two = send(rows, 0)
    assert result('1', 'one') not in two and two[-1]['content'] == 'two'
    assert send(rows, 0) == two
    rows.extend([assistant('done'), dict(user('second'), api_content=compose_user_api_content('second', 'recall', 'hook'))])
    assert send(rows, 6)[:len(two)] == two
    path = rt.transcript_path('root'); path.write_text(json.dumps([user('obsolete')]))
    e.on_session_end('root', rows)
    e.on_session_start('root', boundary_reason='compression', old_session_id='root')
    after = send([user('summary'), user('CURRENT'), call('b'), result('b', 'LATEST')], 1)
    assert any('CURRENT' in str(r.get('content')) for r in after) and 'LATEST' in after[-1]['content']
    assert 'obsolete' not in str(after)
