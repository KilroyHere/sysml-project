import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import build_w3 as w
from extra_families import H, D

ROOT = Path(os.environ["SCRATCH"]) / "w3-router"
DEST = Path(__file__).resolve().parent
SOURCE = ROOT / "repeat-20261202"
TENANTS = ["tpcds_sf10", "tpch_sf10", "tpch_sf100"]


def validate(job):
    import duckdb
    tenant, index = job
    bench = tenant.split("_")[0]
    family = f"extra_{bench}_{index+1:02d}"
    path = DEST / (family + "-" + tenant + ".json")
    if path.exists():
        return json.loads(path.read_bytes())
    db = ROOT.parent / "dbkv" / bench / (tenant + ".duckdb")
    con = duckdb.connect(str(db), read_only=True)
    con.execute("SET memory_limit='5GB'")
    question, pattern = (H if bench == "tpch" else D)[index]
    values = ([dict(nation=n) for n, in con.execute("SELECT n_name FROM nation ORDER BY n_name").fetchall()]
              if bench == "tpch" else [dict(month=m) for m in range(1,13)])
    random.Random(family).shuffle(values)
    rows = []
    for i, params in enumerate(values[:12]):
        sql = pattern.strip().format(**params)
        con.execute("SET threads=4")
        a, cols, secs, err = w.run(con, sql)
        con.execute("SET threads=2")
        b, cols2, _, err2 = w.run(con, sql)
        if err or err2 or not a or len(a)>1000 or cols!=cols2 or w.canon(a)!=w.canon(b):
            continue
        rows.append(dict(tenant=tenant, bench=bench, db_path=str(db), template_id=family,
                         params=params, question=question, evidence="", gold_sql=sql, gold_rows=w.canon(a),
                         gold_ncols=cols, gold_runtime_s=secs, complexity="custom", instance=i))
    con.close()
    assert rows, family
    path.with_suffix(".tmp").write_text(json.dumps(rows))
    path.with_suffix(".tmp").replace(path)
    return rows


def main():
    read = lambda path: list(map(json.loads,path.read_bytes().splitlines()))
    bank = {(r["tenant"],r["gold_sql"]):r for r in read(SOURCE/"w3_repeat2.jsonl")}
    with ProcessPoolExecutor(4) as pool:
        for rows in pool.map(validate, [(t,i) for t in TENANTS for i in range(12)]):
            bank.update({(r["tenant"],r["gold_sql"]):r for r in rows})
    held = {r["gold_sql"] for r in read(SOURCE/"teacher_private.jsonl")}
    assert not held.intersection(k[1] for k in bank)
    tpl = {t["id"]:t for t in w.load_pool(verbose=False)[0]}
    rng = random.Random(20261205)
    groups=defaultdict(lambda:defaultdict(list))
    for k,row in sorted(bank.items()):
        groups[k[0]][row["template_id"]].append(k)
    for g in groups.values():
        for keys in g.values():
            rng.shuffle(keys)
    selected=[]
    freq=Counter()
    summary={}
    for rep, quotas in [(8,[187,94,94]),(4,[375,187,188]),(2,[750,375,375])]:
        for tenant, goal in zip(TENANTS,quotas):
            g=groups[tenant]
            for _ in range(goal-sum(k[0]==tenant for k in selected)):
                f=min((f for f in g if g[f]),key=lambda f:(freq[tenant,f],rng.random()))
                selected.append(g[f].pop())
                freq[tenant,f]+=1
        schedule=selected*rep
        rng.shuffle(schedule)
        seen=Counter()
        families=Counter()
        path=DEST/f"w3_repeat{rep}.jsonl"
        with path.open("w") as out:
            for i,k in enumerate(schedule):
                row=bank[k].copy()
                f=row["template_id"]
                if f.startswith("extra_"):
                    scope=("the nation "+row["params"]["nation"] if "nation" in row["params"] else
                           "customers born in month "+str(row["params"]["month"]))
                    ph=rng.randrange(4)
                    q=["Consider {}. ","Limit the analysis to {}. ","Focus on {}. ","Use the following population: {}. "][ph].format(scope)+row["question"]
                else:
                    ph=rng.randrange(len(tpl[f]["phrasings"]))
                    q,sql=w.T.render(tpl[f],row["params"],ph)
                    assert sql==k[1]
                row.update(pos=i,qid=f"expanded-r{rep}-{i:04d}",question=q,phrasing_id=ph,
                           is_repeat=bool(families[f]),is_instance_repeat=bool(seen[k]))
                out.write(json.dumps(row)+"\n")
                seen[k]+=1
                families[f]+=1
        assert len(schedule)==3000 and set(seen.values())=={rep} and len(families)==138
        summary[rep]=dict(instances=len(seen),families=len(families),tasks_by_family=families,
                          tenants={t:q*rep for t,q in zip(TENANTS,quotas)},sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (DEST/"streams.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()

