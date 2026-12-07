# Review triage and fix directives

This is a historical record of the v0.1.0 development reviews: [R1 core](R1-core.md), [R2 engine](R2-engine.md), [R3 wire](R3-wire.md), and [R4 verification](R4-verification.md). For the implemented contract and remaining limits, see [Architecture](../ARCHITECTURE.md). The threat model assumes a single operator and a trusted, private profile directory (0700). It excludes attacks that require write access to that directory or a race on its ancestors. Data loss, misreported commands, unintended disclosure, and broken stock behavior remain in scope.

Early live checks used the operator's `gpt-6.2-astra` route with `hybrid` and `gpt-6-luna` as the digest and child route. `execute` with a digest, `consult_advisor`, the meter and the sub-agent roll-up worked end to end **when host tool deferral was off**. With the host default (`tools.tool_search.enabled: auto`), that build exposed only `delegate_task` to the orchestrator. A native child on the Luna route spent 26,563 input tokens over two calls to run `uname -r`; with deferral off it spent 352,291. Those observations motivated keeping deferral on and fixing plugin schema visibility instead.

## Contract changes during development

C1. **`native` means stock Hermes.** For a caller whose harness has `tools is None`,
the plugin's own tools (`execute`, `consult_advisor`) are removed from the wire if
present and blocked at dispatch. `FREEHAND_DISABLE=1` at process start registers
nothing except the CLI command.

C2. **`executor` preset is a structured harness for weak models**:
`Harness("executor", "executor", ("terminal", "process_manage", "read_file",
"write_file", "patch", "search_files"), "capture", False, "native", False)`.
New prompt kind `executor`: at most 130 words before the working-directory line,
specific and directive (this one may say what to do): you execute the requested
operation and report; reply compactly with status, exit codes, the exact error
messages, identifiers, paths and numbers that matter, files changed, and paths of
any logs kept; do not take design or architecture decisions; when the request
admits several readings or something unexpected blocks you, report the options and
stop; your reply is returned to the agent that asked.

C3. **Allow-listed tools are injected on the wire when the host deferred them.**
The middleware takes the canonical schema of every allow-listed tool that is valid
for the calling agent but absent from the request's tool array (because host tool
search deferred it) and adds it in the wire shape of the request's api mode. The
tool-search bridge itself stays hidden unless allow-listed. The host accepts a
direct call to a known deferred tool; verify in `agent/turn_tool_validation.py`
and `tools/deferral.py`, and add a test that drives the host assembler.

C4. **Session directory names are injective.** `session_dir` uses the sanitised id
when sanitising changed nothing and the id is not reserved; otherwise
`<sanitised prefix, max 80 chars>-<first 16 hex of sha256(original id)>`.
`None` maps to `_unknown`; a literal id `_unknown` takes the hashed form.

C5. **Advisor quota follows late lineage.** A reservation is stored with the root
known at that time. `consults_used(root)` and the count inside `reserve_consult`
include reservations whose stored root now resolves, through `root_of`, to the same
root. No signature change.

## R1 core

| Finding | Decision | Owner |
|---|---|---|
| blocker 1 deferral hides the tools | Fix: C3 | wire |
| blocker 2 interrupted command reported completed | Fix: status `interrupted` when the host interrupt marker is present with exit 130; never digested; test with the real host formatter | execute |
| blocker 3 attachments read from host for a non-local backend | Fix: positively establish the local backend from the host's own resolution (scoped env, then profile config); otherwise refuse attachments | advisor |
| major 1 quota resets on rotation / late edge | Fix: C5 | ledger |
| major 2 profile-routed child uses another database | Document as a limit (profile routes are not used by this design) | docs |
| major 3 fallback route accepted as advisor | Fix: accept the reply only when the served model matches the configured advisor model; otherwise return an error, record usage, and say so. Pre-send guarantee is a host gap: document | advisor |
| major 4 command text unredacted in receipts and digest | Fix: pass the command and `expect` through the host redactor (find it; lazy import) before storing or sending. If the redactor is unavailable: store only a SHA-256 and length of the command, and omit the command from the digest request | execute, digest |
| major 5 off switch | Fix: C1 | init, wire |
| major 6 path checks not bound to descriptors | Declined: outside the threat model. Keep leaf `O_NOFOLLOW` | - |
| major 7 directory collisions | Fix: C4 | runtime |
| major 8 duplicate receipt sequence across installs | Fix: allocate the sequence and append the receipt under an `fcntl.flock` on a lock file in the exec directory; do not hold it across the digest call | execute |
| major 9 digest import failure loses the exit code | Fix | execute |
| major 10 cached input counted twice | Fix: one shared conversion to canonical buckets (uncached input, cache read, cache write, output) used by digest and advisor; put it in `freehand/digest.py` as `canonical_usage(usage) -> dict` and have the advisor import it lazily, or duplicate the 15 lines with the same tests | digest, advisor |
| major 11 "not retried" wording | Fix the message: one dispatch was made; host attempt count unknown; do not rerun automatically | execute |
| minor 1 CLI import outside isolation | Fix | init |
| minor 2 status does not show carrier misses | Fix when cheap, otherwise leave | cli |
| minor 3 meter snapshot mix | Fix: one read transaction for descendants | ledger, meter |
| minor 4 schema-invalid reply loses usage | Fix: JSON mode plus our own validation | digest |
| minor 5 timeout resolver divergence | Fix: use the host resolver when importable, keep the fallback | execute |

Also (orchestrator, from live use): `hermes freehand usage` prints
`$0 known + unknown`; print `included`, `unknown`, or the amount, never both.

## R2 engine

The engine moves from composition to **subclassing the host compressor**, so that
agents on a native-context harness keep every host path (class-dispatched
safeguards, `isinstance`-gated features). Verify each row marked ✗ or △ in the R2
host-contract checklist again after the change and report the new status. If
subclassing proves worse on a specific host path, say which and why before
choosing.

| Finding | Decision |
|---|---|
| B1 pending edit beats a host rebuild | Fix: on a base mismatch the pending edit is discarded (its hash is recorded as seen), then `view = body` |
| B2 directory collisions | Fixed in runtime (C4); the state file also records the session id and is ignored on mismatch |
| M1 request decoration causes resynchronisation | Accept as a documented limit with one mitigation: when the model has never edited the view, adopt the new body silently. With edits present: resynchronise and tell the model |
| M2 tool-frame validation and merge seam | Fix: results must follow their assistant row contiguously; ids unique; validate the merged candidate (`view + new`), and reject the edit when the merge is invalid, keeping the previous view plus the new rows |
| M3 no protected anchor | Fix: an edit is rejected when the most recent `user` row of the previous view is missing or altered |
| M4 oversized view after overflow or window shrink | Fix: size check on the merged candidate; any host `compress()` call forces a resynchronisation on the next selection |
| M5 canonical pressure triggers durable compaction | Fix: in self mode decide from the projected request (last real prompt usage, else an estimate of the current view), not from the estimate the host passes |
| M6 root-only harness sticks to a child | Fix: resolve the harness again at every selection |
| M7 class-dispatched safeguards, isinstance features | Fix by subclassing |
| M8 crash between the two file replacements | Fix: state file is the source of truth and is written first, holding the new transcript hash and the previous one; a transcript matching either hash is not an edit |
| M9 two live engines on one directory | Fix: process-wide lock per session directory; reload the state under the lock when it changed on disk since this instance last wrote it |
| M10 saved state trusted blindly | Fix: version, session id and `validate_view` on load; on failure start from the live body with a note |
| M11 output-token reservation lost | Fix as far as subclassing allows; document the rest |
| M12 unbounded read | Fix: cap bytes read for both files; an over-limit transcript is a rejected edit |
| m1 key order changes on resume | Fix: state stored without key sorting; sorting only inside the hash |
| m2 note attached to an old tool row | Fix: attach the note to the last row of the view |
| m3 tests do not use the host builder | Add offline integration tests with the real `build_api_messages`, selection helper and sanitiser for: a multi-iteration tool loop, a second user turn, an identical reassembly, an edit deleting a finished exchange, a host compaction with a pending edit |

## R3 wire

| Finding | Decision |
|---|---|
| B1 deferral leaves no callable schema | Fix: C3 (inject the allow-listed schemas on the wire). Turning host tool search off is rejected: measured cost on native children is 13x |
| M1 removing the last Anthropic tool invalidates replay | Fix: never send an empty tool array as a result of filtering. If nothing would remain after filtering and injection, leave the tool array untouched and log once |
| M2 `extra_body` / SDK overrides can shadow the rewrite | Declined for v0.1: operator-set overrides are the operator's intent. Document |
| M3 transport transforms defeat content matching | Fix through M4: when the canonical text is not found, fall back to the single-carrier rule even if the live agent is reachable |
| M4 sole cache-split carrier rejected | Fix: count carrier containers, not text blocks; replace the whole text run, keep identity framing and markers |
| M5 memoised prompt can describe another harness | Fix: memoise per (session id, harness name, rendered tool inventory, transcript path present, meter on). A change of any of them renders a new prompt; this rotates the cache prefix, which is correct |
| M6 Chat/Responses aliases on other endpoints | Declined for v0.1: not on the routes in use (`anthropic`, `openai-codex`). Document |
| m1 tools cache breakpoint lost | Fix: when the removed last tool carried `cache_control`, move the marker to a copy of the last retained tool |
| m2 derived cache keys describe the pre-filter surface | Declined: the key stays stable within a session, which is what affinity needs |
| m3 forced choice outlives a removed native tool | Fix when cheap: drop a `tool_choice` that names or types nothing retained |
| m4 hybrid prompt size unbounded with many tools | Fix: at most 12 tool lines, then `and N more` |
| m5 memo never expires | Fix: bounded LRU (512 sessions) |

Additional wire work from the contract changes: C1 (for `tools is None` callers,
remove `execute` and `consult_advisor` from the wire when present and block them
at dispatch; for a fully native caller with neither tool present, still return
`None`), C2 (the `executor` prompt in `prompts.py`), C3.

## R4 verification (second round)

R4 checked all 46 rows: 34 fixed, 7 partially fixed, 5 fixed with a new defect.
Decisions on its new findings:

| Finding | Decision |
|---|---|
| N1 injection restores tools on a tool-free request and recovers eager names | Fix: inject only into a request that already carries a non-empty tool array, and only tools the host actually deferred for this agent |
| N2 native agents get a different compaction policy under the subclass | Limit, documented: parity is exact only while the on-disk profile config equals the agent's resolved config. Needs a host-owned compressor factory (see UPSTREAM.md) |
| N3 injected Chat schemas skip model-specific conversion (Kimi) | Declined for v0.1: not on the routes in use. Document |
| N4 digest and advisor disagree on identical usage | Fix: one `canonical_usage(usage, provider)` in `freehand/digest.py`, used by both. Provider `anthropic`: reported input is already uncached. Any other provider: reported input is inclusive, so uncached = input - cache read - cache write, floored at zero |
| N5 an accepted edit can collide with a later open call id | Fix: check id uniqueness across the retained view and the new rows at every assembly; on collision resynchronise to the live body |
| N6 gateway manual compression bypasses a resident self-managed engine | Limit, documented: a committed rewrite is still detected at the next selection |
| N7 a deliberate repeat of an earlier edit is ignored | Fix: clear the previous-hash recovery marker once the transcript is published (third state write) |
| N8 cache breakpoint not on the final tool after injection | Fix: move the marker to the final tool |
| N9 native context pays the selection hook's copy cost | Limit, documented |
| C1 partial: native Anthropic replay may keep a blocked plugin tool | Declined: needs a native caller whose only tools are the plugin's |
| R1-M1 partial: quota after physical session rotation | Limit, documented: only with `compression.in_place: false` |

Additional work from live use:

- `harness.force` setting with the semantics of `FREEHAND_FORCE` (the environment
  variable wins when both are set). One-shot queries are served by the gateway
  process, so the environment of the command line never reaches the agent.
- Model globs are matched against the route model and against the part after its
  last `/` (`openai-codex/gpt-6.2-astra` must match `gpt-6.2-astra*`).
- The usage observer records `included` with a zero amount when the live agent
  reports a subscription-included route, instead of `unknown`.
