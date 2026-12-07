"""Read-only host seams with no equivalent on both supported plugin APIs.

Catalog rule 9 inventory (v0.23.6 / main). These are reads, not overrides:

* Here: session-effective auxiliary config; missing config means no advisor
  and no configured-provider fallback for digest accounting. The schema and
  deferral modules supply the live authorized catalog. Absent catalog means
  neither schema injection nor dispatch against a merely deferred terminal.
* advisor: resolving a pinned route without constructing a client requires
  ``_resolve_task_provider_model``; otherwise refuse before charging/sending.
  ``hosted_scope``, ``get_terminal_scope`` and ``terminal_env`` establish the
  actual backend. If it is not positively local, omit all file attachments.
* execute: ``FOREGROUND_MAX_TIMEOUT`` is the bound frozen by the live host;
  the launch environment may since have changed. No bound means no dispatch.
* meter: ``session_totals_lock`` supplies an atomic view of the live counters;
  without it, their displayed snapshot is best effort.
* wire: Anthropic's OAuth identity prefix, prose transform and aliases, and
  collision-sensitive forward/inverse tool naming have no public codec for an
  already assembled request. Missing codec means leave the request untouched;
  pre_tool_call still checks the canonical name at dispatch.
* engine: the host gates compaction safeguards by ``isinstance(ContextCompressor)``.
  Without that base, don't register. Without the host compression-policy parser,
  disable compaction rather than guessing which history may be rewritten.
"""

import logging
from typing import Any

log = logging.getLogger('hermes_freehand')


def auxiliary_task_config(task: str) -> dict:
    # ctx.get_config is plugin-relative. Reading global YAML would ignore the
    # current session's bypass policy, inherited tasks and registered defaults.
    try:
        from agent.auxiliary_task_config import _get_auxiliary_task_config
        return _get_auxiliary_task_config(task)
    except Exception as exc:
        log.debug('Auxiliary route unavailable (%s)', type(exc).__name__)
        return {}  # No advisor dispatch; digest accounting has no fallback provider.


def deferred_definitions(agent: Any) -> dict[str, dict]:
    """The active bridge's scoped catalog, never the global registry."""
    if 'tool_call' not in (getattr(agent, 'valid_tool_names', ()) or ()):
        return {}
    try:
        from tools.schemas import get_tool_definitions
        from tools.deferral import scoped_deferrable_names
        catalog = get_tool_definitions(enabled_toolsets=agent.enabled_toolsets,
                                       disabled_toolsets=agent.disabled_toolsets,
                                       quiet_mode=True, skip_tool_search_assembly=True)
        deferred = scoped_deferrable_names(catalog)
        return {name: item for item in catalog if (name := item.get('function', {}).get('name')) in deferred}
    except Exception as exc:
        # Fail closed for execute and for schema restoration. Never guess which
        # tools are authorized from an unscoped registry or a missing attribute.
        log.debug('Deferred tool inventory unavailable (%s)', type(exc).__name__)
        return {}
