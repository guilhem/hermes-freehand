# Freehand paper digest (arXiv 2612.02442v1)

Source: <https://arxiv.org/html/2612.02442v1>. The `l.` references below use the
line numbers from a plain-text conversion of that version; section, appendix,
and table names locate the same material in the public paper. Text in block
quotes is verbatim; everything else is paraphrase.

## The rule

> give the model a shell, its own memory, and a meter—and let it decide everything else

Three decisions are handed back to the model, each together with its lever:

| Axis | Preset in mainstream harnesses | Freehand lever |
|---|---|---|
| A1 strategy | Workflow rules, runtime reminders | ~200-word prompt that describes the runtime and prescribes nothing |
| A2 execution | 4 to 34 specialised tools, fixed timeouts | One `bash(command, timeout_s?)`, timeout chosen per command |
| A3 memory | Append-only history, threshold auto-compaction | `transcript.json`, edited with the same shell, plus a one-line status footer |

What stays with the host (l.37): permissions, sandboxing and total budgets. They
limit *what* an agent may do, never *how* it solves the task.

## Specification (Appendix B, l.334-350)

### System prompt, verbatim

> You are a coding agent. You run inside a minimal framework: one loop that sends
> this conversation to you, executes the tools you call, and appends their results.
> Nothing else is decided for you. How you approach the task, how you use your
> context, and so on are all yours to manage. We do not restrict how you complete
> the task; your goal is to complete it as efficiently and accurately as possible,
> giving it your best effort.
>
> Tool: bash.
>
> Your editable context is stored in {transcript_path}. The framework writes it
> after every turn. You can edit it to remove, shorten or reorganize anything; if
> the file changes, your version is what gets sent next. Good context management
> should reduce overhead and remove irrelevant information from the context so you
> can stay more focused and do better work. To view an image, add it as
> {image_part} to {transcript_path}; you will see it on the next turn.
>
> After each turn the framework appends one line with the turn number, the current
> context size, tokens and cost so far, and elapsed time. When the task is done,
> reply without calling a tool: that reply ends the task, so say what was produced
> and where.

`{transcript_path}` defaults to `/freehand/transcript.json`. `{image_part}` is the
provider's native image block. Interactive sessions append a short Markdown display
note.

### Tool

`bash(command: string, timeout_s?: integer)` runs `bash -lc` in the task working
directory and returns combined stdout/stderr plus the exit code. Default timeout
120 s, allowed range 1 to 86,400 s. A reply without a tool call ends the loop.

The paper does not specify an output-size cap for `bash`. The model is expected to
filter with the shell (`grep`, `sed`, redirection to files) and to prune afterwards.

### Context-editing protocol

1. After turn *t* the harness writes the active message array, in the provider's
   native API schema, to `transcript.json` in `$FREEHAND_SESSION`.
2. After running the bash call(s) of turn *t+1* it checks whether the file changed.
3. If it changed, the edited array is adopted. A malformed array, or one the API
   rejects, is reverted automatically and the model gets error feedback.
4. The current turn's tool output and the status footer are appended, and that
   context is sent on turn *t+2*.

Footer format:

> [harness] turn <t> | context <c> tokens | total in <i> (cached <k>) out <o> | $<d> | <m> min elapsed

Caching: unedited prefixes keep their provider cache hits; an edit trades a partial
cache rebuild for a permanently smaller context.

Not specified by the paper: which messages are protected from edits, how the
original transcript is retained, and any multi-agent behaviour.

## Results that constrain our design

### Where the gains come from (l.183-211, Table 6)

GPT-6-astra, controlled arms inside the same loop:

| Arm | TB4 score | TB4 cost | ALE score | ALE cost |
|---|---|---|---|---|
| Freehand | 57.1 | $3.12 | 67.5 | $1.92 |
| Without self-managed context (90% auto-compaction) | 56.8 | $3.35 | 67.7 | $2.28 |
| With Codex prompt and 22 tools | 54.6 | $4.78 | 63.7 | $3.23 |
| mini-swe-agent (bash only, fixed 30 s timeout, 6-step template) | 53.7 | $4.21 | n/a | n/a |
| Codex | 54.6 | $5.88 | 63.6 | $4.45 |

- A1 and A2 together carry the whole accuracy gain and most of the cost gain.
- A3 leaves accuracy unchanged; removing it raises cost by 7 to 19% here. It
  matters on long horizons (TB-Science, Opus: cumulative input down 64%).
- Bash alone is not enough: a fixed timeout and a fixed checklist cost 3.5 points
  and 35% more money. On one task a 30 s cutoff turned one wait into 334 polls.
- The static prefix is paid on every turn: 5.2K to 15.1K tokens in the audited
  harnesses against about 0.35K.
- A heavy prompt alone caused first-turn refusals of a benign task in 10 of 10 runs.

### Context editing is horizon-driven (Table 8)

| Mean turns | Share of tasks where the model edited its transcript |
|---|---|
| ~14 (AutomationBench) | 0.2% |
| ~21 (ALE) | 7 to 23% |
| 30 to 54 (TB4) | 29 to 40% |
| 63 to 110 (TB-Science) | 59 to 64% |

Edits cluster right after a finished sub-experiment or build verification.

### Crutch to cage (Table 7, TB4, 5 rounds)

| Model | First-party harness | Freehand | Freehand cost |
|---|---|---|---|
| GPT-6 Sol (high effort) | 34.9 | 29.2 | 60% cheaper |
| Claude Sonnet 5.5 | 41.6 | 34.9 | on par |
| DeepSeek V4.1 Flash | 28.9 | 23.8 | n/a |
| GPT-6-astra | 54.6 | 57.1 | 47% cheaper |
| Claude Opus 5.5 | 54.9 | 61.9 | cheaper |

The paper found a crossover between model tiers on its benchmark. It tested `gpt-6-sol` and `gpt-6-astra`, not the operator's `gpt-6.2-sol` and `gpt-6.2-astra` routes. Measure the crossover for each route rather than assuming it.

### Accounting (Appendix C)

List prices used: GPT-6-astra $10.00 / $1.00 / $50.00 per million uncached input /
cached input / output tokens (output includes reasoning). Net time excludes 429/5xx
backoff.

### Multi-agent

Out of scope for the paper. The conclusion (l.261) names it as future work: let
models decide how to divide work among sub-agents and how to spend explicit budgets.
The only data point is negative and indirect: the arm that restored Codex's prompt
and tools included `collaboration.*` sub-agent tools and was worse and dearer, and
the audited harness with 7 orchestration tools is counted among the heavy ones.

## Implications for the original design brief

These are the initial design conclusions from the paper, not the shipping contract; see [Differences from the paper](../DIFFERENCES-FROM-PAPER.md) for what the plugin actually does.

1. **Keep a structured baseline.** The paper's results motivated keeping the stock harness for the operator's Sol route and testing Freehand or hybrid on other routes. This is not a ranking of the operator's models.
2. **Mandatory LLM-mediated execution is in tension with A2.** The measured A2 gain
   comes from the model holding the shell itself: choosing the timeout, composing
   pipelines, filtering on the command line. An executor model between the agent
   and the shell re-introduces a preset (who filters, and how). It may still pay
   off because our scarce resource is premium-model context rather than cheap-model
   tokens, but that is a hypothesis to benchmark. The execution primitive therefore
   needs three interchangeable back ends behind one schema: direct, deterministic
   capture, and executor-mediated.
3. **Model-chosen timeouts are non-negotiable** in every back end, bounded only by a
   runtime ceiling.
4. **Tool-schema weight is a first-order cost.** Count the static prefix in tokens
   per role and treat it as a budget.
5. **A3 is a cost feature for long sessions,** not an accuracy feature. It ranks
   below A1 and A2, and it must degrade to "untouched" on short tasks at zero cost.
6. **The meter informs and never instructs.** One line, no advice.
7. **Budgets and permissions belong to the runtime,** not to prompt text.
