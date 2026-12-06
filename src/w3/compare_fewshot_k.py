"""Compare canonical three- and five-shot W3 runs, including a common grading deadline."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, median


def read_run(directory, k):
    arrivals, picks, ends = {}, {}, {}
    calls = defaultdict(list)
    for path in directory.glob("agents-*.jsonl"):
        with path.open("rb") as f:
            for line in f:
                head = line[:180]
                if not any(tag in head for tag in (b'"event":"arrival"', b'"event":"fewshot_selection"',
                           b'"event":"task_end"', b'"event":"model_reply"', b'"event":"experiment"')):
                    continue
                e = json.loads(line)
                kind = e["event"]
                if kind == "experiment":
                    drain = e["drain_s"]
                    continue
                tid = e["task_id"]
                if kind == "arrival":
                    arrivals[tid] = (e["reference"]["qid"], e["scheduled_ns"])
                elif kind == "fewshot_selection":
                    assert e["selected"] == e["ranked"][:k]
                    if "admission" in e:
                        assert e["presented"] == e["admission"]["served"].split("|")[1:]
                        assert e["admission"]["desired"].split("|")[1:] == sorted(e["selected"])
                    else:
                        assert e["presented"] == sorted(e["selected"])
                    picks[tid] = e["selected"]
                elif kind == "task_end":
                    assert tid not in ends
                    ends[tid] = e
                elif e["http_status"] == 200:
                    reply = json.loads(e["body"])
                    usage, m = reply["usage"], reply["metrics"]
                    calls[tid].append((e["turn"], e["mono_ns"], usage["prompt_tokens"],
                                       usage["prompt_tokens_details"]["cached_tokens"],
                                       (m["queue_time_ms"] + m["time_to_first_token_ms"]) / 1000,
                                       m["generation_time_ms"], usage["completion_tokens"]))
    assert set(arrivals) == set(ends) == set(picks) and len(ends) == 1000
    deadline = max(t for _, t in arrivals.values()) + 180_000_000_000
    result = {"job": directory.name, "drain_s": drain,
              "distinct_sets": len({tuple(sorted(v)) for v in picks.values()})}
    for label, limit in [("all", float("inf")), ("common_window", deadline)]:
        selected = {tid: e for tid, e in ends.items() if e["done_ns"] <= limit}
        answered = [e for e in selected.values() if e["status"] == "answered"]
        latency = [(e["last_reply_ns"] - e["arrival_ns"]) / 1e9 for e in answered]
        first = [c for rows in calls.values() for c in rows if c[0] == 1 and c[1] <= limit]
        p = sum(c[2] for c in first)
        hits = sum(c[3] for c in first)
        result[label] = dict(terminal=len(selected), answered=len(answered),
                            correct=sum(bool((e.get("outcome") or {}).get("correct")) for e in selected.values()),
                            statuses=dict(Counter(e["status"] for e in selected.values())),
                            median_answer_s=median(latency), mean_answer_s=mean(latency),
                            first_calls=len(first), first_prompt_tokens=mean(c[2] for c in first),
                            first_uncached_tokens=(p-hits)/len(first), first_hit_fraction=hits/p)
    records = {}
    for tid, e in ends.items():
        qid = arrivals[tid][0]
        assert qid not in records
        cs = calls[tid]
        denom = sum(max(c[6]-1, 0) for c in cs)
        records[qid] = dict(pick=picks[tid], answered=e["status"] == "answered",
                            correct=bool((e.get("outcome") or {}).get("correct")),
                            correct_by_deadline=bool((e.get("outcome") or {}).get("correct")) and e["done_ns"] <= deadline,
                            latency=(e["last_reply_ns"]-e["arrival_ns"])/1e9 if e["last_reply_ns"] else None,
                            ttft=mean(c[4] for c in cs) if cs else None,
                            tpot=sum(c[5] for c in cs if c[6]>1)/denom if denom else None)
    return result, records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("five", type=Path)
    parser.add_argument("three", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    five, a = read_run(args.five, 5)
    three, b = read_run(args.three, 3)
    assert three["drain_s"] is None and set(a) == set(b)
    assert all(b[q]["pick"] == a[q]["pick"][:3] for q in a)
    paired = [q for q in a if a[q]["answered"] and b[q]["answered"]]
    comparison = {"five": five, "three": three, "paired_answered": len(paired)}
    comparison["common_window_accuracy_pairs"] = {
        "both_correct": sum(a[q]["correct_by_deadline"] and b[q]["correct_by_deadline"] for q in a),
        "only_five_correct": sum(a[q]["correct_by_deadline"] and not b[q]["correct_by_deadline"] for q in a),
        "only_three_correct": sum(b[q]["correct_by_deadline"] and not a[q]["correct_by_deadline"] for q in a),
    }
    for name, records in (("five", a), ("three", b)):
        comparison[name]["matched"] = {key: median(records[q][key] for q in paired)
                                       for key in ("latency", "ttft", "tpot")}
        comparison[name]["matched"]["correct"] = sum(records[q]["correct"] for q in paired)
    args.out.write_text(json.dumps(comparison, indent=2))
    print(args.out)
