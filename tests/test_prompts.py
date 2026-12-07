from pathlib import Path
from types import SimpleNamespace as NS
import re

import pytest


def render(prompt='freehand', *, context='self', meter=True, path='/session/transcript.json', depth=0,
           append='', agent=None, memory=True, tools=(), execute='luna', allowlist=('execute',)):
    from freehand import prompts
    rt = NS(ctx=NS(session_cwd=lambda: '/work'), transcript_path=lambda sid: path,
            settings={'prompt.include_memory': memory, 'prompt.append': append})
    caller = NS(harness=NS(prompt=prompt, tools=allowlist, context=context, meter=meter, execute=execute, advisor=True),
                session_id='session', depth=depth, agent=agent)
    return prompts.render(rt, caller, tools)


@pytest.mark.parametrize('context,meter,path', [('self', True, '/session/transcript.json'),
                                               ('native', True, '/no'), ('self', False, None)])
def test_freehand_matches_paper(context, meter, path):
    paper = (Path(__file__).resolve().parents[1] / 'docs/research/freehand-paper.md').read_text()
    quote = paper.split('### System prompt, verbatim', 1)[1].split('`{transcript_path}` defaults', 1)[0].strip()
    paragraphs = [' '.join(line.removeprefix('> ') for line in part.splitlines())
                  for part in quote.split('\n>\n')]
    assert paragraphs[1] == 'Tool: bash.'
    paragraphs[1] = 'Tool: execute.'
    if context != 'self' or path is None:
        paragraphs[2] = ''
    else:
        paragraphs[2] = paragraphs[2].format(transcript_path=path, image_part='an image_url content part')
    if not meter:
        paragraphs[-1] = 'When the task is done,' + paragraphs[-1].split('When the task is done,')[1]
    assert render(context=context, meter=meter, path=path) == '\n\n'.join(filter(None, [*paragraphs, 'Working directory: /work']))


@pytest.mark.parametrize('prompt', ['freehand', 'hybrid'])
def test_native_tool_policy_refers_to_schemas_without_an_inventory(prompt):
    text = render(prompt, allowlist=None, tools=('terminal', 'read_file'))
    assert text.split('\n\n')[1] == 'Tools: those listed in the tool schemas.'
    assert not re.search(r'\b(execute|terminal|read_file)\b', text)


@pytest.mark.parametrize('visible,expected', [
    (('write_file', 'read_file'), 'Tools: write_file, read_file.'),
    (('execute',), 'Tools: execute.'),
    ((), 'Tools: none.'),
])
def test_freehand_custom_allowlist_reports_only_actual_request_names(visible, expected):
    text = render(allowlist=('*_file', 'execute'), tools=visible)
    assert text.split('\n\n')[1] == expected


def test_hybrid_describes_visible_capabilities_and_obeys_word_budget():
    tools = ('execute', 'delegate_task', 'consult_advisor', 'clarify', 'read_notes')
    text = render('hybrid', tools=tools, depth=1, append='operator suffix')
    body, end = text.split('Working directory: ')
    assert len(body.split()) <= 260 and not re.search(r'\b(always|never|must)\b', body, re.I)
    assert all(any(line.startswith(name + ':') for line in body.splitlines()) for name in tools)
    assert all(word in body for word in ('digest', 'file', 'path', 'routes', 'schema', 'costlier', 'footer', '/session/transcript.json', 'delegated'))
    assert end == '/work\n\noperator suffix'
    minimal = render('hybrid', tools=('clarify',), context='native', meter=False)
    assert not any(word in minimal for word in ('execute:', 'delegate_task', 'consult_advisor', 'footer', 'editable context'))


def test_memory_uses_host_accessor_and_honors_flags():
    store = NS(format_for_system_prompt=lambda kind: f'  {kind}\nexact  ')
    agent = NS(_memory_store=store, _memory_enabled=True, _user_profile_enabled=True)
    assert '  memory\nexact  \n\n  user\nexact  ' in render('hybrid', agent=agent)
    agent._user_profile_enabled = False
    assert '  user\nexact  ' not in render('hybrid', agent=agent)
    assert '  memory\nexact  ' not in render('hybrid', agent=agent, memory=False)
    assert '  memory\nexact  ' not in render('freehand', agent=agent)


def test_executor_compact_reporting_contract_and_directory_suffix():
    text = render('executor', depth=1, context='native', meter=False, append='suffix')
    body, end = text.split('Working directory: ')
    assert len(body.split()) <= 130
    for word in ('status', 'exit codes', 'exact error messages', 'identifiers', 'paths',
                 'numbers', 'files changed', 'logs', 'design', 'architecture', 'stop', 'returned'):
        assert word in body.lower()
    assert end == '/work\n\nsuffix'


def test_large_hybrid_inventory_capped_independently_of_verbatim_memory():
    names = tuple(f'tool_{i}' for i in range(150))
    memory = ' '.join(['verbatim'] * 300)
    agent = NS(_memory_enabled=True, _memory_store=NS(format_for_system_prompt=lambda k: memory))
    text = render('hybrid', tools=names, agent=agent)
    assert memory in text and 'and 138 more' in text and 'tool_12:' not in text
    assert len([line for line in text.splitlines() if line.startswith('tool_')]) == 12
    assert len(text.replace(memory, '').split('Working directory:')[0].split()) <= 260
