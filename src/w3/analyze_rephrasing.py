"""Compare observed W3 rephrasings with distinct SQL instances using archived rankings and routing embeddings."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def analyze(folder):
    pilot=read(folder/"phrasing-pilot.jsonl.gz")
    trace=read(folder/"selected.jsonl.gz")
    qids={e["task_id"]:e["qid"] for e in trace if e["arm"]=="canonical" and e["event"]=="fewshot_selection"}
    vecs={qids[e["task_id"]]:e["embedding"] for e in trace if e["arm"]=="canonical" and e["event"]=="assignment"}
    assert len(vecs)==len(pilot)==1000
    unique={}
    for r in pilot:
        unique.setdefault((r["tenant"],r["gold_id"],r["question"]),r)
    rows=list(unique.values());n=len(rows)
    group=[(r["tenant"],r["gold_id"]) for r in rows]
    freq=Counter(group)
    vectors=np.array([vecs[r["qid"]] for r in rows]); vectors/=np.linalg.norm(vectors,axis=1,keepdims=True)
    cosine=vectors@vectors.T
    ids=sorted(rows[0]["rank"])
    scores=np.array([[dict(zip(r["rank"],r["scores"]))[i] for i in ids] for r in rows])
    sets=np.array([[ids.index(i) for i in r["rank"][:3]] for r in rows])
    own=np.take_along_axis(scores,sets,axis=1).mean(axis=1)
    overlap=np.zeros((n,n),int)
    for i in range(n):
        overlap[i]=np.isin(sets,sets[i]).sum(axis=1)
    gap=np.maximum(0,own[:,None]-scores[:,sets].mean(axis=2))
    same_tenant=np.equal.outer([r["tenant"] for r in rows],[r["tenant"] for r in rows])
    same_template=np.equal.outer([r["template_id"] for r in rows],[r["template_id"] for r in rows])
    same_sql=np.equal.outer([r["gold_id"] for r in rows],[r["gold_id"] for r in rows])
    diff_q=~np.equal.outer([r["question"] for r in rows],[r["question"] for r in rows])
    diff_ph=~np.equal.outer([r["phrasing_id"] for r in rows],[r["phrasing_id"] for r in rows])
    cases={"same_sql_rephrased":same_tenant&same_sql&diff_ph&diff_q,
           "same_template_other_sql":same_tenant&same_template&~same_sql&diff_q,
           "other_template":same_tenant&~same_template&~same_sql&diff_q}
    # Split by the incoming question's underlying instance. Both directions are useful because loss is directional.
    hold=np.array([int(hashlib.sha256((tenant+gold).encode()).hexdigest()[:8],16)%2==1 for tenant,gold in group])
    result={"arrivals":len(pilot),"distinct_renderings":n,"instance_phrasing_count_histogram":dict(Counter(freq.values()))}
    examples=[]
    for label,base in cases.items():
        result[label]={}
        for fold,m in (("all",base),("calibration",base&~hold[:,None]),("validation",base&hold[:,None])):
            over=overlap[m]; one=m&(overlap==2); g=gap[one]
            def quant(x):
                return np.quantile(x,[.1,.5,.9]).tolist() if len(x) else []
            result[label][fold]=dict(directed_pairs=int(m.sum()),cosine_p10_p50_p90=quant(cosine[m]),
                overlap_hist=np.bincount(over,minlength=4).tolist(),one_swap_pairs=len(g),
                one_swap_gap_p10_p50_p90=quant(g),one_swap_cosine_p10_p50_p90=quant(cosine[one]),
                one_swap_below={str(v):int((g<=v).sum()) for v in [.005,.01,.02,.04]},
                joint_thresholds={f"{v}/{anchor}":int(((g<=v)&(cosine[one]>=anchor)).sum())
                                  for v in [.01,.02,.04] for anchor in [.6,.65,.7]})
        if label=="same_sql_rephrased":
            for i,j in zip(*np.where(np.triu(base&(overlap==2),1))):
                examples.append(dict(tenant=rows[i]["tenant"],template=rows[i]["template_id"],
                    qid=rows[i]["qid"],variant_qid=rows[j]["qid"],question=rows[i]["question"],
                    rephrasing=rows[j]["question"],exact=rows[i]["rank"][:3],alternative=rows[j]["rank"][:3],
                    cosine=float(cosine[i,j]),gap=float(gap[i,j])))
    (folder/"rephrasing-summary.json").write_text(json.dumps(result,indent=2))
    (folder/"rephrasing-examples.json").write_text(json.dumps(examples,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);analyze(p.parse_args().folder)
