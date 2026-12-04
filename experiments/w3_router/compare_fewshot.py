"""Summarize completed arms and select by accuracy, then median final reply latency."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics


def summarize(path, n):
    workers = [Counter() for _ in range(4)]
    combos = [Counter() for _ in range(4)]
    orders = [Counter() for _ in range(4)]
    tokens = {}
    selected = {}
    outcomes = {}
    windows = {}
    for f in path.glob("agents-*.jsonl"):
        with f.open() as events:
            for line in events:
                e = json.loads(line)
                typ = e["event"]
                if typ == "fewshot_selection":
                    w, i = e["worker"], e["stream_index"]
                    workers[w].update(e["presented"])
                    key = ",".join(e["combination"])
                    combos[w][key] += 1
                    orders[w][",".join(e["presented"])] += 1
                    selected[e["task_id"]] = (e["qid"], w, i, key)
                    windows.setdefault((w, i//100), Counter()).update(e["presented"])
                elif typ == "model_reply" and e["http_status"] == 200:
                    reply = json.loads(e["body"])
                    usage = reply["usage"]
                    details = usage.get("prompt_tokens_details") or {}
                    if details.get("cached_tokens") is None:
                        raise ValueError("Missing per-request prefix-hit metrics")
                    tokens[e["request_id"]] = (e["task_id"], e["turn"], usage["prompt_tokens"],
                                               details["cached_tokens"], (reply.get("metrics") or {}).get("time_to_first_token_ms"))
                elif typ == "task_end":
                    outcomes[e["task_id"]] = e
    if len(outcomes) != n or len(selected) != n or set(outcomes) != set(selected):
        raise ValueError(f"Incomplete {path}: {len(selected)} selections, {len(outcomes)} terminal events")
    ends = list(outcomes.values())
    solved = sum(bool((e.get("outcome") or {}).get("correct")) for e in ends)
    latency = [(e["last_reply_ns"]-e["arrival_ns"])/1e9 for e in ends if e.get("last_reply_ns")]
    all_ids = sorted({k for c in workers for k in c} | {f"teacher-{i:04d}" for i in range(20)})
    groups = {}
    for label, first in [("first_turn", True), ("followup_turn", False)]:
        group = [v for v in tokens.values() if (v[1] == 1) == first]
        total = sum(v[2] for v in group)
        hits = sum(v[3] for v in group)
        groups[label] = dict(replies=len(group), prompt_tokens=total, cached_tokens=hits,
                             hit_fraction=hits/total if total else None)
    summary = dict(run=path.name, n=n, correct=solved, median_final_reply_s=statistics.median(latency),
                   final_reply_count=len(latency), statuses=dict(Counter(e["status"] for e in ends)),
                   prefix=groups, example_counts={k:[c[k] for c in workers] for k in all_ids},
                   sets_per_worker=combos, orders_per_worker=orders,
                   examples_by_100={f"{w}:{i}":c for (w,i),c in sorted(windows.items())})
    (path/"fewshot-summary.json").write_text(json.dumps(summary, indent=1))
    with (path/"fewshot-turns.jsonl").open("w") as f:
        for req,(tid,turn,p,h,ttft) in tokens.items():
            qid,w,i,key = selected[tid]
            print(json.dumps(dict(qid=qid, worker=w, pos=i, combination=key, turn=turn, request_id=req,
                                  prompt_tokens=p,cached_tokens=h,ttft_ms=ttft)),file=f)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--n", type=int, default=1000)
    args = parser.parse_args()
    summaries = [summarize(path,args.n) for path in args.runs]
    for summary in summaries:
        print(summary["run"], summary["correct"], summary["prefix"]["first_turn"])
