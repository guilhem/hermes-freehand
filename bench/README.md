# Freehand benchmark

Compare harness policies on your Hermes model routes. Each trial starts a fresh chat in a fresh local directory and gets the same task prompt and fixture as every other variant. The verifier checks the files or tests, not what the model claims it did. The four offline fixtures cover log analysis, a Python bug fix, a multi-file rename, and a 75-second command. Model calls still use the configured routes.

## Set up an isolated profile

Use Python 3.11+, Bash and the standard Unix utilities, and a local Hermes terminal backend. Start from a configured `freehand` profile. From this checkout:

```sh
hermes profile create fhbench --clone-from freehand --no-alias
```

If the clone lacks the plugin, symlink it into the new profile's plugin directory. Enable it if it is not already enabled. Adjust the path if your Hermes profiles are stored elsewhere.

```sh
mkdir -p ~/.hermes/profiles/fhbench/plugins
ln -s "$PWD" ~/.hermes/profiles/fhbench/plugins/hermes-freehand
hermes -p fhbench plugins enable hermes-freehand
```

A running gateway must load the current code, including support for the `harness.force` profile setting. After editing a symlinked checkout, reload the plugin before testing:

```sh
hermes -p fhbench plugins disable hermes-freehand
hermes -p fhbench plugins enable hermes-freehand
```

Keep the model, reasoning effort, tool permissions, and child and auxiliary routes fixed across variants. Keep tool search enabled and delegated agents on the same profile for accounting. For the long-wait task, inspect the host's tool and foreground deadlines before attributing timeouts to a harness. Do not run other sessions or another benchmark on this profile during a run: the runner temporarily changes two profile-wide config values and restores their prior values on exit, including on Ctrl-C (absent values are restored as empty force / `compressor`). A force-kill or a failed config write during cleanup can leave them changed. Leave gateway-level `FREEHAND_DISABLE` and `FREEHAND_FORCE` unset.

## Run and report

```sh
python3 bench/run.py --profile fhbench --variants native,a1 \
  --tasks 'bench/tasks/log-analysis.json' --dry-run
python3 bench/run.py --profile fhbench --rounds 2 --out bench-results
python3 bench/report.py bench-results/results.jsonl
```

By default, the runner tries all variants and tasks for one round. Quote the task glob so the runner can expand it. Variants are paired within each task and the order rotates by round. `--timeout S` overrides each fixture's chat timeout; it does not change host or model-selected command timeouts. `--dry-run` prints shell-quoted commands with placeholders for the temporary directory, saved values, and not-yet-known session IDs. It runs no commands and writes no files. The `default` profile is refused unless you pass `--allow-default`. Only use trusted task definitions: `setup` and `verify` are local shell code, run by the benchmark rather than by Hermes.

The runner appends to `results.jsonl` and retains chat stdout and stderr in `logs/<round>-<task>-<variant>.log`. Pass means the verifier exited zero; chat timeouts and exit codes are recorded separately. Wall time is from launching the chat client to its exit or timeout, not setup or verification time. A client timeout is not proof that the gateway has stopped its work; inspect timed-out trials before rerunning. Use a new output directory when changing the profile, model, or task mix to avoid pooling unlike runs.

## What the arms compare

The [paper's ablation](../docs/research/freehand-paper.md#where-the-gains-come-from-l183-211-table-6) motivates these arms, not their expected scores. The override applies only to the root harness; children still use normal profile routing, and the engine is a profile-wide selection that only affects callers configured for self-managed context.

| Variant | What changes relative to stock Hermes |
| --- | --- |
| `native` | Baseline: host prompt, tools, and compressor. Freehand's accounting remains installed. |
| `a1` | Minimal Freehand prompt; native tools and context. |
| `a2` | Only the direct `execute` shell tool; native prompt and context. |
| `a1+a2` | Minimal prompt, direct `execute`, and the usage meter; no self-managed context. |
| `a3` | Self-managed context with the Freehand engine; native prompt and tools. |
| `freehand` | A1+A2+meter with self-managed context. Comparing with `a1+a2` tests A3 on that same root setup. |
| `hybrid-capture` | Hybrid prompt, delegation, meter, self-managed context, deterministic output capture. The advisor tool is listed but the inline policy inherits `advisor=off`. |
| `hybrid` | Hybrid preset with delegation, optional routed advisor, and a model digest above the configured output threshold. |

In `a1`, the minimal prompt refers to the native tool schemas rather than naming `execute`; the `a1` arm changes the prompt without adding the Freehand shell tool.

The two hybrid arms are project experiments, not paper arms. The comparison between them changes advisor enablement as well as digesting; it does not isolate a pure digest effect if the advisor is used. Neither delegation nor digesting is guaranteed to occur. Check the per-run ledger tree to see what happened.

## How to read the numbers

The report shows per-task and overall means and sample counts, not significance tests. Pass rate and wall time include all recorded trials. Usage means use trials with a ledger tree (`Usage n`); missing data is not counted as zero. Input is uncached input plus cache reads as reported by the ledger; cache writes and reasoning breakdowns are retained in the raw tree but not added to the report. Cached share is the mean of per-trial shares with nonzero input. Sub-agent and digest token columns sum their respective input and output; overall input, output, and calls include root, descendants, digests, and advisors.

These are small, single-machine runs, not a replication of the paper's workloads or a test of statistical significance. Short tasks may rarely need to edit their context. A ledger snapshot can miss calls, especially after timeouts or with cross-profile children. Subscription routes report zero marginal cost, which is not zero compute: compare observed tokens and latency, not reported dollars.
