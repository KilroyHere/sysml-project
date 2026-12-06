"""Summarize the three live W3 cache policies, using the same task set and a virtual common deadline."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import statistics
from compare_fewshot_k import read_run


def quantiles(values):
    values = sorted(values)
    if not values:
        return None
    out = {"mean":statistics.mean(values)}
    for name,p in (("median",.5),("p95",.95),("p99",.99)):
        x=(len(values)-1)*p
        i=int(x)
        out[name]=values[i]+(values[min(i+1,len(values)-1)]-values[i])*(x-i)
    return out


def verify_policy(directory):
    choices, first_hits, by_agent = {}, {}, defaultdict(Counter)
    for p in directory.glob("agents-*.jsonl"):
        for line in p.open("rb"):
            head=line[:180]
            if b'"event":"fewshot_selection"' in head:
                e=json.loads(line)
                a=e["admission"]
                choices[e["task_id"]]=(e["qid"],e["worker"],a)
            elif b'"event":"model_reply"' in head:
                e=json.loads(line)
                if e["turn"]==1 and e["http_status"]==200:
                    first_hits[e["task_id"]]=json.loads(e["body"])["usage"]["prompt_tokens_details"]["cached_tokens"]
    demotions=Counter();max_pinned=Counter()
    for p in directory.glob("engine-*.jsonl"):
        for line in p.open("rb"):
            if b'"event":"demo_admission"' in line[:180]:
                e=json.loads(line)
                w=e["worker"]
                by_agent[w]["admissions"]+=1
                demotions[w]+=len(e["evicted"])
                assert e["pinned"]<=e["budget"]
                max_pinned[w]=max(max_pinned[w],e["pinned"])
    swapped=set(); gaps=[]; actual_sets=set()
    for tid,(qid,w,a) in choices.items():
        actual_sets.add(a["served"])
        by_agent[w]["decisions"]+=1
        if a["protected"]:
            by_agent[w]["known_resident"]+=1
            if tid in first_hits:
                by_agent[w]["audited_resident"]+=1
                by_agent[w]["confirmed_full_hits"]+=first_hits[tid]>=a["blocks"]*16
        if a["desired"]!=a["served"]:
            swapped.add(qid);gaps.append(a["gap"]);by_agent[w]["substituted"]+=1
            assert a["protected"] and 0<=a["gap"]<=.02
    total=sum(by_agent.values(),Counter())
    return dict(totals=total,by_agent=by_agent,demotions=demotions,max_pinned_blocks=max_pinned,
                served_schema_sets=len(actual_sets),substitution_gaps=quantiles(gaps)),swapped


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control",type=Path);parser.add_argument("admission",type=Path)
    parser.add_argument("substitute",type=Path);parser.add_argument("out",type=Path)
    args=parser.parse_args()
    arms={};details={}
    for k in ("control","admission","substitute"):
        arms[k],details[k]=read_run(getattr(args,k),3)
        assert arms[k]["drain_s"] is None
    assert all(set(details[k])==set(details["control"]) for k in details)
    assert all(v[q]["pick"]==details["control"][q]["pick"] for v in details.values() for q in v)
    audit={}
    for k in ("admission","substitute"):
        audit[k],swapped=verify_policy(getattr(args,k))
    out={"arms":arms,"retention":audit,"paired":{}}
    for a,b in (("control","admission"),("admission","substitute"),("control","substitute")):
        ks=[q for q in details[a] if details[a][q]["answered"] and details[b][q]["answered"]]
        result=dict(n=len(ks),arms={})
        for name in (a,b):
            v=details[name]
            result["arms"][name]={m:quantiles([v[q][m] for q in ks]) for m in ("latency","ttft","tpot")}
            result["arms"][name]["correct"]=sum(v[q]["correct"] for q in ks)
        result["gained"]=sum(details[b][q]["correct"] and not details[a][q]["correct"] for q in details[a])
        result["lost"]=sum(details[a][q]["correct"] and not details[b][q]["correct"] for q in details[a])
        out["paired"][a+"_vs_"+b]=result
    out["substituted_questions"]={"n":len(swapped),"correct":{k:sum(v[q]["correct"] for q in swapped) for k,v in details.items()}}
    args.out.write_text(json.dumps(out,indent=2))
