# Hermes Agent v0.23.6: Freehand development loop
Source paths are relative to the `hermes-agent/` checkout at tag `v0.23.6`.

## 1. Run one query in the invoking process

- `hermes chat -q` always uses a gateway. Classic chat sends `prompt.submit` via `GatewayAgent`;
  stream-JSON/config-bypass chat uses the transport directly. `HERMES_TUI_GATEWAY_URL` selects a
  remote gateway; otherwise Hermes attaches to the profile's owner (possibly the multiplexer),
  or starts a service/separate daemon if absent. Failure does not fall back to a local agent.
  (`hermes_cli/main.py:1473–1484,1541–1562`; `hermes_cli/cli_agent_setup_mixin.py:645`; `hermes_cli/gateway_agent.py:792–795`;
  `hermes_cli/gateway_connection.py:339–364`; `hermes_cli/gateway_client.py:334–385`; `hermes_cli/gateway_runtime.py:318–347,487–545`.)
- No supported flag or env var forces that frontend in-process. Top-level `-z PROMPT` /
  `--oneshot PROMPT` prints only the answer and goes straight to the gateway client. Chat's
  boolean `--oneshot`, `-Q` (also quiet), and non-TTY stdio make `-q` answer and exit; otherwise
  `-q` seeds the REPL. `--source` tags the session; `--cli` selects the classic UI, not the backend.
  The shell variables aren't forwarded. Rendered both help parsers directly to avoid dotenv startup.
  (`hermes_cli/_parser.py:150–156,218–219,239–253,275–279,322–328,385–399`;
  `hermes_cli/main.py:542–550,1511–1516,2774–2780`; `hermes_cli/gateway_chat.py:43–46,185–195`.)
- Use the installed **legacy direct runner** (it takes `HERMES_HOME`, not `-p`):

  ```sh
  HERMES_HOME="$HOME/.hermes/profiles/freehand" HERMES_DUMP_REQUESTS=1 FREEHAND_FORCE=freehand hermes-agent -q 'Your prompt'
  ```
  It constructs `AIAgent`, imports enabled plugins afresh, and sees shell variables (profile dotenv
  can override them). (`hermes_cli/_launchers.py:590–603`; `agent/legacy_cli.py:29–43,60–93`;
  `run_agent.py:93–97,1598–1627`; `hermes_constants.py:208–215,257–266`;
  `hermes_cli/env_loader.py:966–967,1057–1076`; `agent/agent_init.py:983–984`.)

## 2. Reload edited plugin code

- Python-only edits do not trigger rediscovery. A real disable/enable change calls `reload-plugins`
  on the serving gateway, scoped to Freehand; an already-enabled `enable` is not a reload.
  Force discovery unloads the profile's manager registrations and rescans; it also restores
  config-owned hooks, reconciles MCP servers, and can rewire live adapters on the loaded event.
  (`hermes_cli/plugins_discovery.py:128–135`; `hermes_cli/plugins_cmd.py:774–784,801–814`;
  `hermes_cli/plugins_activation.py:186–200`; `gateway/run_plugin_rewire.py:84–124,134–161`;
  `hermes_cli/plugins.py:483–526`; `hermes_cli/plugins_loader.py:359–367`.)
- The ledger disposes old registrations before rebuilding tools, hooks, middleware, the context-engine
  prototype, auxiliary tasks and CLI/slash command tables. Slash commands, transforms and hooks
  dispatch live; existing argparse parsers are not rebuilt, and Python tool inventories and prompt
  sections are deferred to a new session. Directory plugins evict `hermes_plugins.<slug>` **and its
  submodules** from `sys.modules` before importing again, including through a symlink. Imports outside
  that namespace (and pip entry-point modules) are not evicted by that loader.
  (`hermes_cli/plugins_ledger.py:239–246,261–287,295–338`; `hermes_cli/plugins_context.py:495–537,553–572`;
  `hermes_cli/plugins_loader.py:156–170,332–346,859–902`.)
- Normal hooks/middleware do **not** accumulate old and new callbacks; work already executing may
  hold old references. The disable warning is about **native adapter callbacks**: the adapter keeps
  callbacks wired to its current client, skipping the same plugin/qualified factory name, not replacing
  it. A renamed/new factory can coexist with old callbacks. An existing agent also keeps its engine
  clone. After a reload, start a new session for the new engine/tools; for a complete clean reload
  (including native/client references and other imports), restart the **host process** when idle.
  (`hermes_cli/plugins_ledger.py:319–338`; `hermes_cli/middleware.py:162–171`;
  `hermes_cli/plugins_activation.py:205–211`; `gateway/platforms/base.py:2178–2217`;
  `agent/agent_init.py:1736–1764`.)

## 3. Restart impact on other profiles and Desktop

- Plain host `hermes gateway restart` checks live work first: lists it and asks y/N in a TTY,
  or refuses without a TTY. `-y`/`--interrupt` bypasses the guard, not necessarily the backend's
  idle wait. Healthy Linux systemd uses SIGUSR1: keeps accepting work until idle, then exits and
  relaunches. This includes other profiles' turns and Desktop turns on that gateway: they finish in
  the old PID, not resume in the new one. `agent.restart_after_turn_timeout` only warns; wedged
  turns/loops and the unmanaged stop/start fallback are not covered by that guarantee.
  (`hermes_cli/gateway.py:5349–5388,5423–5435,3625–3695`; `hermes_cli/gateway_lifecycle_guards.py:97–129`;
  `gateway/run.py:4573–4583`; `gateway/restart_when_idle.py:96–137,191–213`;
  `gateway/run_shutdown.py:1536–1556`; `apps/desktop/src/api/client.ts:32–55`.)
- No CLI `--drain` flag. Gateway `/restart` explicitly waits for idle; the dashboard's authenticated
  `POST /api/gateway/drain` instead blocks new turns while existing ones finish, without restarting.
  A served secondary's `hermes -p freehand gateway restart` unserves/re-serves only that profile:
  after the same guard it stops that profile's turns, leaves others running, and does not clear Python
  imports. (`hermes_cli/subcommands/gateway.py:181–195`; `gateway/slash_commands.py:622–633`;
  `hermes_cli/web_routers/actions.py:193–235`; `gateway/run_shutdown.py:720–769`;
  `hermes_cli/gateway_profile_lifecycle.py:140–172`; `gateway/run_runtime.py:419–445`; `gateway/run_adapters.py:1147–1155`.)

## 4. Request dumps

`$HERMES_HOME/sessions/request_dump_<safe-session-id>_<YYYYMMDD_HHMMSS_microseconds>.json`
(`~/.hermes/profiles/freehand/sessions/` here), not `logs/`. The executing agent writes a redacted
`preflight` dump **after** `llm_request` middleware and `pre_api_request`, before provider execution.
(`agent/agent_init.py:1051–1052`; `agent/agent_runtime_helpers.py:1072–1113`; `agent/turn_api_request.py:161–213`.)
