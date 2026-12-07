# hermes-freehand

`hermes-freehand` is a Hermes Agent plugin that chooses the prompt, tools and context policy for each agent by its routed model. It adapts the [Freehand paper](docs/research/freehand-paper.md) to delegated work: a reasoning model can run a command, get a short digest of a long result, or ask a separately routed advisor about one decision. Hermes still runs the command and owns the conversation history; the plugin records the evidence and can let the model edit what it sees on its next request.

- **Run it:** [Install and verify a dedicated profile](#quick-start), then [configure](#settings-reference) or [switch it off](#switching-off).
- **Evaluate it:** [Measured so far](#measured-so-far) separates observed token use from task success. See [differences from the paper](docs/DIFFERENCES-FROM-PAPER.md) before comparing results.
- **Review or contribute:** The [architecture](docs/ARCHITECTURE.md) traces a request through the plugin; [upstream proposals](docs/UPSTREAM.md) identify what only Hermes can guarantee. [Run the tests](#running-the-tests) against the host checkout.

## Status

Experimental v0.1.0, tested with Hermes Agent v0.23.6 on Linux. No task-success benchmark has been run beyond a two-task smoke run. Freehand relies on [internal Hermes APIs](docs/UPSTREAM.md#internal-apis-used-today) and may need updates when Hermes changes.

## What this plugin does on your machine

- **Runs shell commands through Hermes.** `execute` uses the session's configured terminal backend, with Hermes' command guards and approval settings. It cannot grant `terminal` access and is not a sandbox. Other plugins' terminal-specific veto hooks are not replayed for the nested call.
- **Sends terminal evidence to the digest route.** In `luna` mode, completed output over `execute.passthrough_chars` (2,000 characters by default; `0` forces a digest) is sent through Hermes to `auxiliary.freehand_digest`, along with the exit code and, when redaction is available, the redacted command and any redacted `expect` text. Large inputs can be shortened. The digest does not receive the conversation history.
- **Reads and sends advisor attachments.** If `consult_advisor` is enabled and invoked, the supplied question, context, alternatives, constraints, and any accepted attachment contents and paths go through Hermes to `auxiliary.freehand_advisor`. The plugin can read regular files outside its own data directory when explicitly supplied to the tool, only with a confirmed local terminal backend and subject to Hermes' file-read rules and the attachment size limit. It does not automatically attach the parent transcript. Hermes may retry or use a fallback model for auxiliary calls, so rejecting mismatched advice does not undo a send. Do not include material the configured or fallback providers should not receive.
- **Keeps local records.** The active profile's `$HERMES_HOME/plugin-data/hermes-freehand/` (by default `~/.hermes/profiles/<profile>/plugin-data/hermes-freehand/` for a named profile) holds raw command evidence as returned by Hermes, including copies of available host spill files, and execution receipts. Hermes may redact, truncate or cap the evidence. With self-managed context enabled, the same directory holds the editable transcript and engine state; accepted projections can change the conversation rows sent to the session's model, not Hermes' canonical history. SQLite `ledger.db` records session lineage, model usage and advisor reservations. Freehand does not automatically prune these records. They can contain sensitive project material; keep the directory private. Freehand also reads active profile settings through Hermes.
- **Changes model requests.** For models mapped to non-native harnesses, the plugin rewrites the system prompt and tool list in supported requests before Hermes sends them to the session's provider. Those prompts can include the working directory, the editable transcript path and, for the hybrid prompt by default, enabled Hermes memory and user-profile blocks.
- **No telemetry or self-update.** Usage accounting stays local. Freehand stores no credentials, starts no background processes, and makes no network calls of its own outside the model requests via Hermes described above. Shell commands themselves can have filesystem and network effects through their configured backend.

## Harness presets

The model name selects a preset for the main agent and independently for each `delegate_task` child. A **tool allow-list** narrows tools the caller already has; it cannot grant a missing permission. Leave Hermes tool search enabled: on requests that already offer tools through the search bridge, Freehand restores only allow-listed tools the host actually deferred. A tool-free request stays tool-free; a deliberately omitted eager tool is not restored. If the preset excludes every tool in an explicit host choice, Freehand logs a warning and disables tool calls for that request rather than letting the model pick a different tool.

| Preset | Prompt | Tools exposed | `execute` mode | Meter | Context | Advisor |
|---|---|---|---|---|---|---|
| `native` | Stock Hermes | Stock Hermes; plugin tools blocked (a schema can remain visible during Anthropic replay) | `direct` (unused) | Off | Native | No |
| `executor` | Short, directive: execute and report exact evidence | `terminal`, `process_manage`, `read_file`, `write_file`, `patch`, `search_files` | `capture` (unused) | Off | Native | No |
| `freehand` | Minimal, paper-derived | `execute` | `direct` | On | Self, if enabled | No |
| `hybrid` | Compact description of available tools | `execute`, `delegate_task`, `consult_advisor`, `clarify` | `luna` | On | Self, if enabled | Yes |

`execute` mode affects only the plugin's `execute` tool, not host `terminal` or other tools. A delegated executor is an agent with its own conversation; a `luna` **digest** is one tool-free model call about output from a command that has already run. Neither changes the caller's shell permissions.

## Quick start

Use a dedicated profile so you can test the plugin without changing your default profile. This example clones your existing Hermes setup into a new profile named `freehand`. Hermes' profile clone can carry settings and credentials; the plugin itself does not copy them.

```sh
hermes profile create freehand --clone-from default --no-alias
```

### Install

Choose **one** method. The commands below target the dedicated profile. Without `-p freehand`, the equivalent install commands (`hermes plugins install hermes-freehand` or `hermes plugins install guilhem/hermes-freehand`) target the currently selected profile.

**Catalog (once listed):**

```sh
hermes -p freehand plugins install hermes-freehand
```

**Git (direct from GitHub):**

```sh
hermes -p freehand plugins install guilhem/hermes-freehand
```

**Development (symlink a local checkout):** from the root of your checkout, with no existing install at the destination, run the following. Adjust the profile path if your Hermes profiles are stored elsewhere.

```sh
mkdir -p ~/.hermes/profiles/freehand/plugins
ln -s "$PWD" ~/.hermes/profiles/freehand/plugins/hermes-freehand
```

After installing, enable the plugin if the installer didn't enable it:

```sh
hermes -p freehand plugins enable hermes-freehand
```

### Configure model routes

The model names below are the operator's routes used in the smoke runs, not required models. Choose models and providers you can access. The sample main model matches the built-in `hybrid` rule. If you use another main model, add a matching `harness.models` rule or force `hybrid` for the root in this profile (see [settings](#settings-reference)). Unmatched models use `native` by default, which does not expose `execute`.

```sh
hermes -p freehand config set model.default gpt-6.2-astra
hermes -p freehand config set model.provider openai-codex
```

In `luna` mode, set `auxiliary.freehand_digest` to the route you want to receive long command results. The plugin registers the example digest route below as a default; use `direct` or `capture` instead if you don't want digest calls. The advisor has no default route: configure it only if you want consultations, and choose a different model from the caller. Setting routes does not itself call either model.

```sh
hermes -p freehand config set auxiliary.freehand_digest.provider openai-codex
hermes -p freehand config set auxiliary.freehand_digest.model gpt-6-luna
hermes -p freehand config set auxiliary.freehand_digest.reasoning_effort low
hermes -p freehand config set auxiliary.freehand_advisor.provider anthropic
hermes -p freehand config set auxiliary.freehand_advisor.model claude-mythos-5-2
hermes -p freehand config set auxiliary.freehand_advisor.reasoning_effort high
```

`hermes config get` can print a harmless “not a recognized config key” warning for the `auxiliary.freehand_digest` and `auxiliary.freehand_advisor` slots. They are plugin-registered routes.

**After editing or upgrading the plugin**, reload it in **each profile** that uses it, then start a new session. For the quick-start profile:

```sh
hermes -p freehand plugins disable hermes-freehand
hermes -p freehand plugins enable hermes-freehand
```

Enabling an already-enabled plugin does not reload the code. A new session picks up the new tools and engine. Only a **full restart of the serving gateway process** drops callbacks that native adapters already wired to their clients; restarting a served secondary profile is not the same thing. See the [gateway reload notes](docs/research/hermes-dev-loop.md#2-reload-edited-plugin-code).

### Verify a command, not just registration

```sh
hermes -p freehand freehand status
hermes -p freehand chat -q 'Use execute to run uname -r and return the exit code and output. Do not delegate or consult the advisor.'
hermes -p freehand freehand usage
```

1. With the example routes, `status` should show `gpt-6.2-astra* -> hybrid` and `gpt-6-luna* -> executor`; if you substituted routes, check the rule for your main model or your root override. The prompt-miss counter is local to that process, not a gateway health check.
2. In the chat, look for a call to **`execute`**, exit code `0`, and the kernel release from the terminal backend. A reply that merely names the tool does not verify execution. If `execute` refuses, check that the live agent has Hermes `terminal` enabled.
3. `usage` should show the root session, its model and `hybrid` harness, and its `agent` call counts. Short output need not produce a `digest` row. Use `usage --session ID --json` for a specific tree, or `/freehand` inside a chat for that agent's harness and subtree. Keep model-routed children in the same profile: a child in another profile uses another ledger.

## Measured so far

Single runs on one Linux machine, not a benchmark. The model names in the table identify the operator's routes; they aren't required by the plugin.

| Observation | Result |
|---|---|
| `gpt-6.2-astra` orchestrator on `hybrid` | About 1.7k tokens of context per call. |
| Delegated `gpt-6-luna` child running `uname -r` | 26,563 input tokens over 2 calls on stock Hermes; 4,058 on `executor`. Turning host tool search off instead took 352,291 input tokens. |
| One `gpt-6-luna` digest of 7,543 characters of output | 3,018 input tokens and 111 output tokens. It quoted the error line exactly. |
| Delegated `gpt-6-luna` running `uname -m`, default host tool search | 3,979 input tokens over 2 calls on `executor`. This was a different command from the earlier `uname -r` run. |
| Last number from `seq 1 2500` | A digest read 11.4k characters of output and used 6,666 input tokens to return `2500`. In an earlier run the same model piped the command through `tail -n 1` itself: no digest call and no digest-token cost. |
| Benchmark smoke run, `bench/run.py`, tasks `bug-fix` and `log-analysis`, one round, orchestrator `gpt-6.2-astra` | `native`: 2/2 passed, mean 81,037 input tokens (81% cached), 5.5 calls, 22.9 s. `hybrid`: 2/2 passed, mean 8,519 input tokens (42% cached), 4 calls, 16.3 s. One run per cell: it shows the runner works, not which harness is better. |

**A digest can cost more than letting the agent filter on the command line.** Apart from that two-task smoke run, no task-success benchmark has been run yet. The paper found the structured harness better for lower-tier models; these observations do not show that smaller contexts solve more tasks.

## Benchmarking

To test whether a smaller request or a digest pays off, compare **verified task success** alongside total tokens and wall time. Follow the [benchmark setup and interpretation guide](bench/README.md) to prepare an isolated `fhbench` profile with the local terminal. Keep routes and tool search fixed and don't use the profile for other work during a run: the runner temporarily changes its root policy and context engine. From the checkout, run and report:

```sh
python3 bench/run.py --profile fhbench --rounds 2 --out bench-results
python3 bench/report.py bench-results/results.jsonl
```

The fixtures are local, but trials make real calls on the configured model routes. The two hybrid variants also differ in advisor enablement; check which tools actually ran before attributing a difference to digesting.

## Settings reference

Prefix each key below with `plugins.entries.hermes-freehand.settings.` in the active profile. For example, `hermes -p freehand config set plugins.entries.hermes-freehand.settings.advisor.max_consults 2` sets a two-consultation quota. Mappings merge with defaults; lists, including `harness.models`, replace the whole list. These are plugin settings, distinct from Hermes' `model`, `auxiliary` and `context.engine` settings.

| Key | Default | Meaning |
|---|---|---|
| `harness.default` | `native` | Fallback preset for a known model matching no rule. Unknown caller model always gets stock native. |
| `harness.force` | `""` | Override the **root agent only** with a preset name or the same comma-separated `key=value` syntax as `FREEHAND_FORCE`. Omitted fields in an inline policy come from native. A gateway-process `FREEHAND_FORCE` wins even when explicitly empty (then neither forces a preset). Children still follow model rules. |
| `harness.models` | In order: `claude-mythos-*` → `freehand`; `gpt-6.2-astra*` → `hybrid`; `gpt-6*-sol*` → `native`; `gpt-6-luna*` → `executor` | Ordered `{match, use}` rules; each case-sensitive glob tests the full model **and** the part after the last `/`. First match wins: `gpt-6.2-astra*` also matches `openai-codex/gpt-6.2-astra`. This selects a harness, not a provider or child route. |
| `harness.presets` | `{}` | Override a built-in or add a named preset. Fields: `prompt`, `tools` (list of tool-name globs or `native`), `execute`, `meter`, `context`, `advisor`. New names start from native. |
| `prompt.include_memory` | `true` | Include available, enabled Hermes memory and user-profile blocks in the hybrid prompt. |
| `prompt.append` | `""` | Text appended after the working directory in non-native prompts. |
| `execute.default_timeout_s` | `120` | Requested foreground timeout in seconds when `timeout_s` is omitted. |
| `execute.max_timeout_s` | `86400` | Plugin ceiling in seconds, further limited by Hermes. |
| `execute.passthrough_chars` | `2000` | In `luna` mode digest completed output above this size; `0` forces a digest even for empty completed output. |
| `execute.inline_chars` | `6000` | Capture mode returns output whole up to this limit, otherwise a bounded preview. Also applies to non-digested Luna results. |
| `execute.head_lines` | `20` | Leading lines to keep in a capture preview, subject to the character limit. |
| `execute.tail_lines` | `40` | Trailing lines to keep in a capture preview, subject to the character limit. |
| `execute.digest_max_input_chars` | `120000` | Combined budget for variable digest metadata and terminal evidence, not the fixed prompt. Oversized evidence keeps both ends. |
| `execute.digest_max_output_tokens` | `700` | Maximum output tokens requested for a digest. |
| `advisor.max_consults` | `5` | Reservations per root and its descendants in the profile ledger; `0` refuses all consultations. Failed calls still consume their slot. With `compression.in_place: false`, rotating to a new physical session ID can start a fresh quota. |
| `advisor.max_output_tokens` | `2500` | Maximum output tokens requested for one advisor reply. |
| `advisor.max_file_chars` | `60000` | Total characters of file content attached across one consultation. |
| `advisor.timeout_s` | `180` | Timeout in seconds passed by the tool to the advisor completion. |
| `meter.prices` | `{}` | Optional model glob → `{input, cached, output}` in USD per million tokens. First match supplies the separate list-price estimate, not the bill. |
| `context.emergency_threshold` | `0.95` | In self mode, allow emergency host compaction when projected usage exceeds this fraction of the window. |

For a one-shot `hermes -p freehand chat -q` query, use profile config to force the root policy. The **gateway** runs the agent, so setting `FREEHAND_FORCE` on the CLI command does not reach it. This example forces a direct shell and meter on the root without changing its children's routing; the second command restores model-based selection (assuming no gateway-level override):

```sh
hermes -p freehand config set plugins.entries.hermes-freehand.settings.harness.force 'prompt=freehand,tools=execute,execute=direct,meter=on,context=native'
# After the experiment:
hermes -p freehand config set plugins.entries.hermes-freehand.settings.harness.force ''
```

## Tool reference

### `execute(command, timeout_s?, cwd?, expect?)`

`command` is the shell command string. `timeout_s` is a positive integer in seconds; `cwd` is an optional working directory on the session's terminal backend. `expect` tells the digest what evidence to extract; it is not a success condition. The plugin dispatches the caller's authorized Hermes `terminal` once, in the foreground. Normal host terminal protections still apply, but other plugins' terminal-specific dispatch hooks are not replayed. An allowed shell is not a sandbox.

| Outcome | Fields in the JSON result |
|---|---|
| Completed, direct | `exit_code`, `duration_s`, `output`. `artifact` is added if the host truncated output. A nonzero integer exit code can still describe a completed command. |
| Completed, capture | Same fields for small output. For large output, `output` is a head/tail preview; `output_chars` and `artifact` identify its size and saved evidence. |
| Completed, Luna | Small output uses the capture rules. A successful digest replaces `output` with `digest` (`summary` string; `facts`, `errors`, `needs_attention` lists of strings), plus `output_chars` and `artifact`. On digest failure, capture rules apply and `digest_error` explains the fallback. `exit_code` and `duration_s` are measured by the runtime, not inferred by the digest. |
| Did not complete | Host envelope and `status`, e.g. `interrupted`, `timeout`, `pending_approval`, `promoted_to_background`, or `error`. Not digested. If the outcome is unknown, do not automatically rerun the command. Validation or permission failures can return just `error`. |

Storage failure adds `storage_error`; the exit code is not replaced. A shortened timeout adds `timeout_clamped_to` plus `hint` (`timeout_hint` if the host already supplied `hint`).

**Long-running commands.** The effective ceiling is the smallest of `execute.max_timeout_s`, the host foreground limit, and the host's outer tool deadline minus 60 seconds when active. Set `TERMINAL_MAX_FOREGROUND_TIMEOUT` in the environment of the process running Hermes **before launch**; increase `timeouts.tools.sequential_call` in the profile to at least the intended foreground timeout plus 60 seconds. The host can fall back to `timeouts.tools.concurrent_batch`. Raising only the plugin ceiling does not extend either host limit. If no positive timeout fits, the command is refused rather than started.

### `consult_advisor(question, context?, alternatives?, constraints?, files?)`

`question` is a required nonempty string. `context` is optional text; `alternatives` and `constraints` are lists of strings. `files` is a list of paths or `path:START-END` (inclusive, one-based lines); relative paths use the session working directory. File attachments require a confirmed local terminal backend, are subject to Hermes read-deny rules and share one character budget. Only the supplied brief and accepted file contents are sent, not the parent transcript. Do not attach material the auxiliary provider should not receive.

Success returns `advice`, `model`, `usage`, `consults_used`, `consults_limit`, `files_attached` and `notes`. `usage` contains reported input/output/total and cache read/write tokens and `cost_usd` (may be unknown); attachment entries give `path`, `start_line`, `end_line`, `chars`, `truncated`. Read `notes` for skipped, refused or shortened files. At quota the result is `error: advisor_budget_exhausted` with `used` and `limit`. An unpinned route or the same model as the caller is refused. Hermes can retry or fall back: on `advisor_model_mismatch` the plugin discards the advice, not the reservation, and the alternate model may already have seen the request. The quota counts consultations, not provider attempts or dollars.

## Meter and evidence

The first tool result in a metered model iteration can carry this line (format, not a measurement):

```text
[harness] turn <n> | context <last prompt>/<window> tokens | total in <input> (cached <read>) out <output> | $<cost> | <minutes> min elapsed | subagents <count>: in <input> out <output> | advisor <used>/<limit>
```

For JSON objects, `[harness]` is the **last field name** and its value starts with `turn`; for plain text it is a line prefix. Arrays, multimodal envelopes and non-string results are not annotated. No tool result means no footer. Cost can be marked `included` or `unknown`, with an optional `(list ~$…)` estimate. Descendants and their totals appear only if present; advisor usage appears only for an advisor-enabled caller with a session ID. `turn` is the model call count within a user turn, not a lifetime session counter.

In `freehand usage`, an `agent` row is recorded as `included` at zero marginal cost when the matching live agent confirms subscription coverage; otherwise its per-call cost is unknown. That is not a zero-token call. Digest and advisor use the same provider-aware accounting: Anthropic-prefixed routes report uncached input already; other routes subtract reported cache reads and writes from inclusive input, floored at zero. Missing cache detail cannot be recovered.

Look under the **active profile**, not the checkout. For the quick-start profile the base is `~/.hermes/profiles/freehand/plugin-data/hermes-freehand/`:

```text
ledger.db                            agent tree, observed usage, advisor reservations
sessions/<safe-id>/exec/0001.log     numbered terminal evidence (including short output)
sessions/<safe-id>/exec/receipts.jsonl
sessions/<safe-id>/transcript.json   editable view, only with the context engine active
sessions/<safe-id>/engine-state.json engine-owned checkpoint; not the file to edit
```

Each receipt records `ts`, `seq`, `command`, `cwd`, `timeout_s`, `status`, `exit_code`, `duration_s`, `output_chars`, `complete`, `artifact`, `mode`, `digest_model`, `digest_error`. `complete` is `yes`, `partial` or `unknown`: artifacts contain what the host returned or spilled, not necessarily every byte the process wrote. Host output is subject to redaction and a 5,000,000-character spill cap. The command in a receipt is redacted, or represented only by its hash and length if redaction is unavailable. These files can still contain sensitive project material; keep the profile private.

## Self-managed context (experimental)

**Local terminal backend only.** The transcript is a host path, not a file synchronized into an SSH or container backend. With the stock `compressor` engine even a `self` preset keeps normal Hermes context. Opt in separately (replace `<profile>`):

```sh
hermes -p <profile> config set context.engine freehand
```

On request assembly, the engine publishes `transcript.json` at the path advertised in the prompt. It contains Hermes' internal OpenAI-style message rows, without the leading system/developer instructions or an unfinished trailing tool exchange. The model can use the shell to remove a completed exchange or shorten an old result **in that file**. On the next assembly the engine checks the changed file, appends newly arrived rows and returns the resulting request; it never replaces the canonical Hermes conversation with the edit. The latest user row of the previous view must remain the latest user row in the edit, unchanged.

An edit is rejected for malformed, over-nested or oversized JSON (16 MiB transcript cap); an empty or non-array view; unsupported roles or malformed content; duplicate, missing, orphaned or noncontiguous tool-call/result IDs; a changed user anchor; or a merged request that no longer fits after reserving output tokens. A rejected edit normally keeps the last accepted view plus new rows and puts the reason on its last row. If Hermes rewrites history or compacts, the host's new history wins over pending edits. Host-forced or emergency compaction remains possible, and passing these local checks is not a guarantee of provider acceptance. [Architecture: context protocol and limits](docs/ARCHITECTURE.md#6-self-managed-context-a3).

**One live edit:** in a single session using the operator's `gpt-6.2-astra` route on `hybrid`, the model replaced a tool result in `transcript.json` with one `jq` command. The engine adopted the edit. The meter showed 2.2k, 2.3k, 2.3k and 2.4k context tokens on the following turns; provider cache reads resumed at 1.5k and then 3.6k tokens. This demonstrates adoption in that session, not a benchmark or a guarantee about cache hits.

The first attempt in a one-shot run used a Python heredoc. Hermes' dangerous-command guard blocked it because there was no approval channel, and `execute` correctly reported the block. The plain `jq` command passed. An execution block is different from the engine rejecting a transcript edit: in the first case the edit never ran. In an interactive session, the configured approval mode decides how the guard handles the command.

## Switching off

- **For one process:** start Hermes with `FREEHAND_DISABLE=1` in its environment. This registers only `hermes freehand` diagnostics, no tools, hooks, engine or `/freehand` command. Setting it on a client does not change an already running gateway.
- **For the profile:** if you selected the Freehand engine, restore the host engine with `hermes -p freehand config set context.engine compressor`, then run `hermes -p freehand plugins disable hermes-freehand`.
- **For stock agent behavior with accounting still on:** restore `context.engine` to `compressor` for stock compaction, clear `harness.force`, unset any gateway-process `FREEHAND_FORCE`, leave the `native` preset unmodified, and map every model to it. For example, `hermes -p freehand config set plugins.entries.hermes-freehand.settings.harness.models '[{"match":"*","use":"native"}]'`. The plugin remains loaded, but the normal host prompt and tools are used and both plugin tools are blocked. Changing `harness.default` alone does not override matching rules.

## Running the tests

From the plugin checkout, run `scripts/test.sh -q`. The script expects pytest in the checkout's `.venv`, built with the same Python major/minor as Hermes' dependency environment. It uses `~/.hermes/hermes-agent` by default; set `HERMES_AGENT_DIR` to use another host checkout. If you have a separate test dependency environment, set `HERMES_TEST_DEPS_VENV` to its venv directory. The script keeps test state inside the project's `.venv`, not in the live profile.

## License

MIT. See [LICENSE](LICENSE).
