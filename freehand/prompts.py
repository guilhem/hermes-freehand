"""Session-frozen system prompt templates; no host imports or prompt rebuilding."""

from collections.abc import Sequence
from typing import Any

_NATIVE_TOOLS = 'Tools: those listed in the tool schemas.'
_INTRO = (
    'You are a coding agent. You run inside a minimal framework: one loop that sends '
    'this conversation to you, executes the tools you call, and appends their results. '
    'Nothing else is decided for you. How you approach the task, how you use your '
    'context, and so on are all yours to manage. We do not restrict how you complete '
    'the task; your goal is to complete it as efficiently and accurately as possible, '
    'giving it your best effort.'
)
_CONTEXT = (
    'Your editable context is stored in {path}. The framework writes it after every turn. '
    'You can edit it to remove, shorten or reorganize anything; if the file changes, your '
    'version is what gets sent next. Good context management should reduce overhead and '
    'remove irrelevant information from the context so you can stay more focused and do '
    'better work. To view an image, add it as an image_url content part to {path}; you '
    'will see it on the next turn.'
)
_FOOTER = ('After each turn the framework appends one line with the turn number, the current '
           'context size, tokens and cost so far, and elapsed time.')
_DONE = ('When the task is done, reply without calling a tool: that reply ends the task, '
         'so say what was produced and where.')


def _tool_line(name: str, h: Any) -> str:
    if name == 'execute':
        description = 'Runs a shell command.'
        if h.execute == 'luna':
            description += (' Above the size threshold the result is a digest; the full output '
                            'is kept in a file whose path is returned.')
    elif name == 'delegate_task':
        description = 'Delegates a task to another agent; its routes are listed in the tool schema.'
    elif name == 'consult_advisor':
        description = 'Consults a stronger, costlier model.'
        if h.meter and h.advisor:
            description += ' The footer shows consultations used and the limit.'
    elif name == 'clarify':
        description = 'Asks the user a question.'
    else:
        description = 'See tool schema.'
    return f'{name}: {description}'


def _memory_blocks(agent: Any) -> list[str]:
    # The same frozen snapshots used by agent.system_prompt._memory_parts. Do not
    # rebuild the system prompt or consult the external memory provider here.
    blocks = []
    for flag, kind in (('_memory_enabled', 'memory'), ('_user_profile_enabled', 'user')):
        if getattr(agent, flag, False):
            try:
                block = agent._memory_store.format_for_system_prompt(kind)
                if isinstance(block, str) and block:
                    blocks.append(block)
            except Exception:
                pass  # An unavailable optional block doesn't disable the harness.
    return blocks


def render(rt: Any, caller: Any, tools: Sequence[str]) -> str:
    """Render once, from the capabilities observed on this session's first request."""
    path = rt.transcript_path(caller.session_id) if caller.harness.context == 'self' else None
    return render_snapshot(rt, caller, tools, path)


def render_snapshot(rt: Any, caller: Any, tools: Sequence[str], path: Any) -> str:
    """Use the same capability snapshot as the wire cache key."""
    h = caller.harness
    if h.prompt == 'freehand':
        if h.tools is None:
            inventory_line = _NATIVE_TOOLS
        elif h.tools == ('execute',):
            inventory_line = 'Tool: execute.'
        else:
            inventory_line = f"Tools: {', '.join(tools) or 'none'}."
        parts = [_INTRO, inventory_line]
        if path:
            parts.append(_CONTEXT.format(path=path))
        parts.append((_FOOTER + ' ' if h.meter else '') + _DONE)
    elif h.prompt == 'hybrid':
        parts = ['You are a coding agent. A loop sends you this conversation, runs the tools '
                 'you call, and appends their results. A reply without a tool call ends the task.']
        if h.tools is None:
            parts.append(_NATIVE_TOOLS)
        elif tools:
            inventory = [_tool_line(name, h) for name in tools[:12]]
            if len(tools) > 12:
                inventory.append(f'and {len(tools) - 12} more')
            parts.append('\n'.join(inventory))
        if path:
            parts.append(f'Your editable context is stored in {path}. The framework writes it '
                         'after each turn. If you edit it, your version is sent next. You can '
                         'include an image_url content part to view an image.')
        if h.meter:
            parts.append(_FOOTER)
        if rt.settings.get('prompt.include_memory', True):
            parts.extend(_memory_blocks(caller.agent))
    elif h.prompt == 'executor':
        parts = ['Execute the requested operation. Report its status compactly: include exit codes, '
                 'exact error messages, identifiers, paths and numbers that matter. List files changed '
                 'and paths of any logs kept. Do not make design or architecture decisions. If the '
                 'request admits several readings or an unexpected blocker arises, report the options '
                 'and stop. Your reply is returned to the agent that asked.']
    else:
        raise ValueError(f'Unsupported prompt template: {h.prompt}')
    if h.prompt != 'executor' and (caller.depth or 0) >= 1:
        parts.append('Your final reply is returned to the agent that delegated to you.')
    parts.append(f'Working directory: {rt.ctx.session_cwd()}')
    if append := rt.settings.get('prompt.append', ''):
        parts.append(append)
    return '\n\n'.join(parts)
