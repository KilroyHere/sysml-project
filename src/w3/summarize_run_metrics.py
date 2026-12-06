"""Summarize complete 1k W3 trace directories. Writes one CSV row per directory."""
import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path


def quantile(values, p):
    index = (len(values) - 1) * p
    lower = int(index)
    return values[lower] + (index - lower) * (values[min(lower + 1, len(values) - 1)] - values[lower])


def records(files, kinds):
    markers = [f'"event":"{kind}"'.encode() for kind in kinds]
    for path in files:
        with path.open("rb") as stream:
            for line in stream:
                header = line[:210]
                if any(marker in header for marker in markers):
                    yield json.loads(line)


def summarize(directory):
    terminal = {}
    catalog_users = set()
    counts = Counter()
    latency = []
    kinds = ["task_end", "tool_start", "model_reply", "sql_lookup"]
    for event in records(directory.glob("agents-*.jsonl"), kinds):
        kind = event["event"]
        if kind == "task_end":
            tid = event["task_id"]
            assert tid not in terminal
            terminal[tid] = bool((event.get("outcome") or {}).get("correct"))
            if event["status"] == "answered":
                latency.append((event["last_reply_ns"] - event["arrival_ns"]) / 1e9)
        elif kind == "tool_start" and event["tool"] == "cached_queries":
            catalog_users.add(event["task_id"])
        elif kind == "sql_lookup" and event["role"] == "agent_sql":
            counts["sql"] += 1
            counts["hit"] += event["outcome"] == "hit"
        elif kind == "model_reply" and event["http_status"] == 200:
            usage = json.loads(event["body"])["usage"]
            cached = usage["prompt_tokens_details"]["cached_tokens"]
            counts.update(prompt=usage["prompt_tokens"], cached=cached, output=usage["completion_tokens"])
            if event["turn"] == 1:
                counts.update(first_prompt=usage["prompt_tokens"], first_cached=cached)
    assert len(terminal) == 1000 and catalog_users <= terminal.keys()
    engines = sorted(directory.glob("engine-*.jsonl"))
    assert len(engines) == 8
    flush_markers = sum(p.with_suffix(".flushed").exists() for p in engines)
    for event in records(engines, ["suffix_verified"]):
        counts.update(valid=event["drafted"] - event["invalid"], accepted=event["accepted"])
    latency.sort()
    return dict(run=directory.name, answers=len(latency), correct=sum(terminal.values()),
                median_s=statistics.median(latency), mean_s=statistics.mean(latency),
                p90_s=quantile(latency, .90), p95_s=quantile(latency, .95), p99_s=quantile(latency, .99),
                first_prefill_pct=100*counts["first_cached"]/counts["first_prompt"],
                all_prefill_pct=100*counts["cached"]/counts["prompt"], db_hit_pct=100*counts["hit"]/counts["sql"],
                suffix_accept_pct=100*counts["accepted"]/counts["valid"],
                accepted_per_100_reported_output=100*counts["accepted"]/counts["output"],
                catalog_task_pct=100*len(catalog_users)/len(terminal), accuracy_pct=100*sum(terminal.values())/len(terminal),
                engine_flush_markers=flush_markers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    writer = None
    for directory in parser.parse_args().directories:
        row = summarize(directory)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row)
            writer.writeheader()
        writer.writerow(row)
