"""Reduce W3 traces on CPU. Keep one record per input question and pooled cohort counts."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from itertools import chain
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from analyze_trace import cosine_groups, events, ratio


def pct(values, q):
    values = [v for v in values if v is not None]
    return float(np.percentile(values, q)) if values else None


def nmi(rows):
    joint = Counter((r["worker"], r["template"]) for r in rows)
    workers = Counter(r["worker"] for r in rows)
    templates = Counter(r["template"] for r in rows)
    n = len(rows)
    def entropy(counts):
        return -sum(k/n * np.log(k/n) for k in counts.values())
    mutual = sum(k/n * np.log(k*n/(workers[w]*templates[t])) for (w,t),k in joint.items())
    return ratio(float(2*mutual), float(entropy(workers)+entropy(templates)))


def aggregate(rows):
    c = Counter()
    for row in rows:
        c.update(row["counts"])
    answered = [r["reply"] for r in rows if r["status"] == "answered" and r["reply"] is not None]
    ans = dict(n=len(rows), counts=dict(c), statuses=dict(Counter(r["status"] for r in rows)))
    ans.update(correct=sum(r["correct"] for r in rows), answered=len(answered),
               timely=sum(v<=60 for v in answered), template_counts=dict(Counter(r["template"] for r in rows)),
               reply_p50=pct(answered,50), reply_p95=pct(answered,95),
               done_p50=pct([r["done"] for r in rows],50),
               done_p95=pct([r["done"] for r in rows],95))
    for key in ["prepare_ms","decision_ms","score_ms","embed_ms","live","load_share"]:
        vals=[r.get(key) for r in rows]
        ans[key+"_p50"]=pct(vals,50)
        ans[key+"_p95"]=pct(vals,95)
    return ans


def gpu_series(root,start,end):
    with (root/"workers.tsv").open() as f:
        workers={x[1]:int(x[0]) for x in csv.reader(f,delimiter="\t")}
    buckets=defaultdict(list)
    with (root/"gpu-samples.csv").open() as f:
        for line in list(csv.reader(f))[1:]:
            ts,uuid,busy,mem_busy,mib,power,_=(v.strip() for v in line)
            dt=datetime.strptime(ts,"%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=ZoneInfo("America/Los_Angeles"))
            age=dt.timestamp()-start
            if 0<=age<=end-start:
                buckets[(int(age//30),workers[uuid])].append([float(busy),float(mem_busy),float(mib),float(power)])
    summary=[]
    for (i,w), vals in sorted(buckets.items()):
        u,m,v,p=np.mean(vals,axis=0).tolist()
        summary.append(dict(bin=i,worker=w,n=len(vals),util=u,memory_activity=m,vram_gib=v/1024,watts=p))
    return summary


def read_arm(root):
    rows={}; vectors={}; ext={}; engine={}; prior_catalog={}; catalog_shown={}
    templates={}; stream_hash=None; init=None; configs={}; measurement=Counter()
    # Agent events are ordered within their shard; task IDs are local to this run.
    for f in sorted(root.glob("agents-*.jsonl")):
        for e in events(f):
            k=e["event"]; t=e.get("task_id")
            if k=="experiment":
                configs=e;stream_hash=e["stream_sha256"]
            if k=="arrival":
                ref=e["reference"]; template=ref["template_id"]
                templates.setdefault(template, ref["question"])
                rows[t]=dict(index=e["stream_index"],qid=ref["qid"],template=template,db=ref["tenant"],
                             measured=e["measured"],arrival=e["ts_ns"]/1e9,counts=Counter())
            if t not in rows:
                continue
            r=rows[t]; c=r["counts"]
            if k=="assigned":
                r.update(worker=e["worker"], route=e["route"],prepare_ms=e["client_prepare_ns"]/1e6,
                         decision_ms=e["router_ms"] if "router_ms" in e else e["dispatch_ns"]/1e6,
                         reason=e["reason"],phase=e["phase"],live=sum(e["active_after"]),
                         load_share=max(e["active_after"])/sum(e["active_after"]))
                if "profile_score_ns" in e:r["score_ms"]=e["profile_score_ns"]/1e6
                if e.get("phase")=="specialized":
                    c["ranked_decisions"]+=1;c["top_choice"]+=int(e["ranked"][0]==e["worker"])
            elif k=="dispatch_embedding":
                vectors[t]=e["embedding"]; r["embed_ms"]=e["elapsed_ns"]/1e6
            elif k=="tool_start":
                c["tools"]+=1;c["tool_"+e["tool"]]+=1
            elif k=="tool_end" and e["tool"]=="cached_queries":
                try: items=json.loads(e["result"])
                except (ValueError,TypeError):items=[]
                if isinstance(items,list):
                    for item in items:
                        if isinstance(item,dict):c["shown_"+str(item.get("status"))]+=1
            elif k=="dispatch_catalog":
                prior_catalog[t]={item["source"] for item in e["selected"]}
                c.update(dispatch_lookups=1,dispatch_examples=len(e["selected"]),dispatch_retrieval_ns=e["retrieval_ns"])
            elif k=="catalog_lookup":
                c.update(catalog_calls=1, candidates=e["candidate_count"], shown=len(e["selected"]),
                         retrieval_ns=e["retrieval_ns"], catalog_chars=e["response_chars"])
                prior_catalog[t]={item["source"] for item in e["selected"]}
            elif k=="sql_lookup":
                c[e["role"]+"_"+e["outcome"]]+=1
                if e["role"]=="agent_sql" and e["outcome"] in ("hit","coalesced"):
                    c["reuse"]+=1;c["reuse_shown"]+=int(e["source"] in prior_catalog.get(t,()))
                if e["outcome"] in ("miss","bypass"):c["db_exec_"+e["role"]]+=1
            elif k=="model_request":
                ext[e["request_id"]]=t; c["turns"]+=1
            elif k=="model_reply" and e["http_status"]==200:
                body=json.loads(e["body"]); ext[body["id"]]=t
                usage=body.get("usage") or {}; c["model_ok"]+=1
                v=(usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                if v is not None:
                    c.update(kv_cached=v,kv_prompt=usage["prompt_tokens"],kv_reported=1)
                if usage.get("completion_tokens") is not None:c["outputs"]+=usage["completion_tokens"]
            elif k=="task_end":
                r.update(status=e["status"],correct=bool((e["outcome"] or {}).get("correct")),
                         done=(e["done_ns"]-e["arrival_ns"])/1e9, end=e["ts_ns"]/1e9,
                         reply=(e["last_reply_ns"]-e["arrival_ns"])/1e9 if e["last_reply_ns"] else None)
    for f in root.glob("router-*.jsonl"):
        for e in events(f):
            if e["event"]=="assignment":
                t=e["task_id"];vectors[t]=e["embedding"]
                rows[t]["embed_ms"]=(e["embedding_end_ns"]-e["embedding_start_ns"])/1e6
            if e["event"]=="profiles_initialized":
                init={k:e[k] for k in ("at_route","unique_questions","cluster_sizes")}
    # Request mappings live in API-server shards. Decode events live in separate engine shards.
    shards=sorted(root.glob("engine-*.jsonl"))
    assert len(shards)==8 and all(p.with_suffix(".flushed").exists() for p in shards)
    for f in shards:
        with f.open("rb") as data:
            for line in data:
                if b'"event":"engine_request"' not in line[:210]:continue
                e=json.loads(line); key=e["request_id"]
                t=ext.get(key) or ext.get(key.removeprefix("chatcmpl-"))
                if t is None:measurement["unmatched_request"]+=1
                else:engine[e["worker"],e["engine_id"]]=t
    for f in shards:
        with f.open("rb") as data:
            for line in data:
                header=line[:210]
                if b'"event":"suffix_verified"' in header:
                    e=json.loads(line);t=engine.get((e["worker"],e["engine_id"]))
                    if t is None:measurement["unmatched_verify"]+=1;continue
                    c=rows[t]["counts"];c.update(drafts=e["drafted"]-e["invalid"],accepted=e["accepted"],verified=1)
                elif b'"event":"suffix_proposal"' in header:
                    e=json.loads(line)
                    for req in e["requests"]:
                        if req.get("padding"):continue
                        t=engine.get((e["worker"],req["engine_id"]))
                        if t is None:measurement["unmatched_proposal"]+=1;continue
                        c=rows[t]["counts"];c["opportunities"]+=1;c["nonempty"]+=bool(req["draft"])
    ordered=sorted(rows.values(),key=lambda r:r["index"])
    assert len(ordered)==len(vectors)==1000 and all("status" in r for r in ordered)
    ordered_tasks=sorted(rows,key=lambda t:rows[t]["index"])
    matrix=np.array([vectors[t] for t in ordered_tasks],dtype=float)
    assert np.allclose(np.linalg.norm(matrix,axis=1),1,atol=1e-4)
    # Positive gaps indicate that questions within one worker are more similar than cross-worker pairs.
    def describe(cohort):
        metrics=aggregate(cohort)
        groups=[[r["index"] for r in cohort if r["worker"]==w] for w in range(4)]
        metrics.update(cos=cosine_groups(groups,matrix),nmi=nmi(cohort),
                       workers=[aggregate([r for r in cohort if r["worker"]==w]) for w in range(4)],
                       reasons=dict(Counter(r["reason"] for r in cohort)))
        return metrics
    windows=[describe(ordered[i:i+100]) for i in range(0,1000,100)]
    measured=[r for r in ordered if r["measured"]]
    assert [r["index"] for r in ordered]==list(range(1000))
    start=ordered[0]["arrival"]; end=max(r["end"] for r in ordered)
    return dict(rows=ordered, windows=windows, total=describe(measured),all_tasks=aggregate(ordered),
                gpu=gpu_series(root,start,end), duration=end-start, template_examples=templates,
                init=init,join_diagnostics=dict(measurement),stream_hash=stream_hash,settings=configs)


def paired(a,b,indices):
    paired_rows=[(a[i],b[i]) for i in indices]
    ok=[(x["reply"],y["reply"]) for x,y in paired_rows if x["status"]==y["status"]=="answered"
        and x["reply"] is not None and y["reply"] is not None]
    return dict(n=len(paired_rows),answers=len(ok),reply_p50=[pct(list(vals),50) for vals in zip(*ok)],
                reply_p95=[pct(list(vals),95) for vals in zip(*ok)],
                wins=sum(y<x for x,y in ok),correct_only=[sum(x["correct"] and not y["correct"] for x,y in pairs)
                   for pairs in (paired_rows,[(y,x) for x,y in paired_rows])])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("random",type=Path);p.add_argument("semantic",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    arms={}
    for name in ("random","semantic"):
        print("Reading",name,flush=True);arms[name]=read_arm(getattr(args,name))
    a=arms["random"]["rows"];b=arms["semantic"]["rows"]
    assert arms["random"]["stream_hash"]==arms["semantic"]["stream_hash"]
    assert [(r["qid"],r["measured"]) for r in a]==[(r["qid"],r["measured"]) for r in b]
    matched=dict(total=paired(a,b,[i for i,r in enumerate(a) if r["measured"]]),
                 windows=[paired(a,b,range(i,i+100)) for i in range(0,1000,100)])
    with (args.output/"comparison.json").open("w") as f:
        json.dump(dict(arms=arms,paired=matched),f,separators=(",",":"),allow_nan=False)
    print("Done",matched["total"],flush=True)
