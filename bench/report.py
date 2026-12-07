#!/usr/bin/env python3
"""Summarize Freehand benchmark JSONL results as Markdown."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def input_tokens(bucket):
    return bucket["input_tokens"] + bucket["cache_read_tokens"]


def usage_metrics(tokens):
    buckets = tokens.values()
    total_in = sum(map(input_tokens, buckets))
    cached = sum(bucket["cache_read_tokens"] for bucket in buckets)
    return (
        total_in,
        cached / total_in if total_in else None,
        sum(bucket["output_tokens"] for bucket in buckets),
        *(input_tokens(tokens[kind]) + tokens[kind]["output_tokens"] for kind in ("sub_agents", "digest")),
        sum(bucket["calls"] for bucket in buckets),
    )


def table(by_variant):
    yield ("| Variant | n | Usage n | Pass rate | Mean wall (s) | Mean input | Mean cached share |"
           " Mean output | Mean sub-agent tokens | Mean digest tokens | Mean calls |")
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for variant, rows in sorted(by_variant.items()):
        observed = [usage_metrics(row["tokens"]) for row in rows if row["tokens"] is not None]
        cells = [variant, str(len(rows)), str(len(observed)), f"{mean(row['passed'] for row in rows):.1%}",
                 f"{mean(row['wall_s'] for row in rows):.2f}"]
        for index in range(6):
            samples = [value for run in observed if (value := run[index]) is not None]
            cells.append(format(mean(samples), ".1%" if index == 1 else ".1f") if samples else "—")
        yield "| " + " | ".join(cells) + " |"


def render(rows):
    by_task = defaultdict(lambda: defaultdict(list))
    overall = defaultdict(list)
    for row in rows:
        by_task[row["task"]][row["variant"]].append(row)
        overall[row["variant"]].append(row)
    for title, groups in [*sorted(by_task.items()), ("Overall", overall)]:
        yield f"## {title}\n"
        yield from table(groups)
        yield ""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, metavar="RESULTS_JSONL")
    args = parser.parse_args(argv)
    with args.results.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        parser.error("No results to report")
    print("\n".join(render(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
