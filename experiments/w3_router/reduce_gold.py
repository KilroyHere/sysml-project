"""Export paired gold-seeding task metrics and point-in-time selection counts."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def reduce(root, arm, out):
    tasks, seeds, external, internal = {}, {}, {}, {}
    counts, lookups, seed_counts, shown_sql = {}, [], {}, {}
    settings, targets, questions, bank = {}, {}, {}, set()
    for line in next(root.glob("agents-*.jsonl")).open():
        e = json.loads(line)
        k, t = e["event"], e.get("task_id")
        if k == "experiment":
            settings = e
        if k == "arrival":
            ref = e["reference"]
            tasks[t] = dict(arm=arm, pos=e["stream_index"]+1, qid=ref["qid"],
                            template=ref["template_id"], db=ref["tenant"])
            counts[t] = Counter()
            shown_sql[t] = set()
            targets[t] = (ref["tenant"], ref["gold_sql"])
            questions[t] = (ref["tenant"], ref["question"])
            if e["stream_index"] < 100:
                bank.add(targets[t])
        if t not in tasks:
            continue
        r, c = tasks[t], counts[t]
        if k == "assigned":
            r["worker"] = e["worker"]
        elif k == "model_request":
            external[e["request_id"]] = t
            c["turns"] += 1
        elif k == "model_reply" and e["http_status"] == 200:
            body = json.loads(e["body"])
            external[body["id"]] = t
            c["output_tokens"] += (body.get("usage") or {}).get("completion_tokens") or 0
        elif k == "tool_start":
            c["tools"] += 1
        elif k == "gold_cache_seed":
            assert r["pos"] <= 100
            src = e["source"]
            seeds[src] = dict(r, target=targets[t])
            seed_counts[src] = Counter()
        elif k == "catalog_lookup":
            cand = e["candidate_sources"]
            selected = [x["source"] for x in e["selected"]]
            gs = [s for s in selected if s in seeds]
            shown_sql[t].update(seeds[s]["target"][1].strip().rstrip(";").rstrip() for s in gs)
            gc = [s for s in cand if s in seeds]
            assert set(selected) <= set(cand)
            row = dict(pos=r["pos"], call=c["lookups"]+1, candidates=len(cand),
                       gold_candidates=len(gc), slots=len(selected), gold_slots=len(gs),
                       top_gold=int(bool(selected and selected[0] in seeds)),
                       same_template_gold=sum(seeds[s]["template"] == r["template"] for s in gs),
                       gold_ranks=" ".join(str(i) for i,s in enumerate(selected,1) if s in seeds),
                       gold_positions=" ".join(str(seeds[s]["pos"]) for s in gs))
            if arm == "gold":
                lookups.append(row)
            if r["pos"] > 100:
                for s in gc:
                    seed_counts[s]["eligible"] += 1
                for s in gs:
                    seed_counts[s]["shown"] += 1
            c.update(lookups=1, candidates=len(cand), gold_candidates=len(gc), slots=len(selected),
                     gold_slots=len(gs), exposed_calls=int(bool(gs)), same_template_gold=row["same_template_gold"],
                     target_sql_shown=sum(seeds[s]["target"] == targets[t] for s in gs))
        elif k == "sql_lookup" and e["role"] == "agent_sql":
            c["sql_calls"] += 1
            if e["outcome"] == "hit":
                c["exact_hits"] += 1
                if e["source"] in seeds:
                    c["gold_hits"] += 1
                    if r["pos"] > 100:
                        seed_counts[e["source"]]["exact_hits"] += 1
        elif k == "task_end":
            pred = ((e.get("outcome") or {}).get("pred_sql") or "").strip().rstrip(";").rstrip()
            target = targets[t][1].strip().rstrip(";").rstrip()
            r.update(final_matches_shown_gold=int(bool(pred) and pred in shown_sql[t]),
                     final_matches_target=int(bool(pred) and pred == target),
                     grading_timeout=int((e.get("outcome") or {}).get("pred_error")=="timeout"),
                     explicit_final=int(bool((e.get("outcome") or {}).get("used_answer"))))
            r.update(correct=int(bool((e.get("outcome") or {}).get("correct"))), status=e["status"],
                     reply_s=(e["last_reply_ns"]-e["arrival_ns"])/1e9 if e.get("last_reply_ns") else "")
    shards = sorted(root.glob("engine-*.jsonl"))
    assert len(shards) == 8 and all(p.with_suffix(".flushed").exists() for p in shards)
    unmatched = Counter()
    for event in ["engine_request", "suffix_verified"]:
        header = ('"event":"' + event + '"').encode()
        for shard in shards:
            with shard.open("rb") as f:
                for line in f:
                    if header not in line[:210]:
                        continue
                    e = json.loads(line)
                    key = e["worker"], e["engine_id"]
                    if event == "engine_request":
                        rid = e["request_id"]
                        t = external.get(rid)
                        if t is None and rid.startswith("chatcmpl-"):
                            t = external.get(rid[len("chatcmpl-"):])
                        if t is not None:
                            internal[key] = t
                        else:
                            unmatched[event] += 1
                    elif key in internal:
                        counts[internal[key]].update(accepted=e["accepted"], drafted=e["drafted"]-e["invalid"])
                    else:
                        unmatched[event] += 1
    rows = sorted(tasks.values(), key=lambda r:r["pos"])
    assert [r["pos"] for r in rows] == list(range(1,1001)) and all("correct" in r for r in rows)
    seed_questions = {questions[t] for t,r in tasks.items() if r["pos"]<=100}
    for t,r in tasks.items():
        r["target_in_first100"] = int(targets[t] in bank)
        r["question_in_first100"] = int(questions[t] in seed_questions)
        for key in "turns tools sql_calls output_tokens lookups candidates gold_candidates slots gold_slots exposed_calls same_template_gold target_sql_shown exact_hits gold_hits drafted accepted".split():
            r[key] = counts[t][key]
    write(out/(arm+"_tasks.csv"),rows)
    if arm == "gold":
        assert len(seeds) == 100
        write(out/"gold_lookups.csv",lookups)
        write(out/"seed_fates.csv",[dict(pos=r["pos"],template=r["template"],
              **{k:seed_counts[s][k] for k in ("eligible","shown","exact_hits")}) for s,r in seeds.items()])
    return rows,settings,dict(unmatched)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--reference-job",default="62253159")
    p.add_argument("--gold-job",default="62262467")
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    a,x,ux=reduce(args.traces/args.reference_job,"original",args.out)
    b,y,uy=reduce(args.traces/args.gold_job,"gold",args.out)
    assert [(r["qid"],r["template"],r["db"]) for r in a]==[(r["qid"],r["template"],r["db"]) for r in b]
    assert str(y["comparison_job"])==args.reference_job
    for k in ("stream_sha256","model","seed","assignment_policy","assignment_seed","databases","rate","catalog_k","catalog_chars","catalog_policy","awareness","sql_cache_scope"):
        assert x[k]==y[k],k
    (args.out/"settings.json").write_text(json.dumps(dict(original=x,gold=y,unmatched_engine_events=[ux,uy]),indent=2))
