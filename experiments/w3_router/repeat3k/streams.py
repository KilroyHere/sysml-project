"""Build an exact 4x stream nested between the archived 8x and 2x sets."""
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import build_w3 as w

source, dest = map(Path, sys.argv[1:])
read = lambda p: list(map(json.loads, p.read_bytes().splitlines()))
key = lambda r: (r["tenant"], r["gold_sql"])
large, small = (read(source / f"w3_repeat{n}.jsonl") for n in (2, 8))
bank = {key(r): r for r in large}
chosen = set(map(key, small))
assert chosen <= bank.keys()
rng = random.Random(20261202)
for tenant, goal in (("tpcds_sf10", 375), ("tpch_sf10", 187), ("tpch_sf100", 188)):
    groups = defaultdict(list)
    for k in sorted(bank.keys() - chosen):
        if k[0] == tenant:
            groups[bank[k]["template_id"]].append(k)
    for g in groups.values():
        rng.shuffle(g)
    remaining = goal - sum(k[0] == tenant for k in chosen)
    while remaining:
        families = [f for f, g in groups.items() if g]
        assert families
        rng.shuffle(families)
        for f in families[:remaining]:
            chosen.add(groups[f].pop())
            remaining -= 1
templates = {t["id"]: t for t in w.load_pool(verbose=False)[0]}
schedule = sorted(chosen) * 4
rng.shuffle(schedule)
seen, families = set(), set()
with (dest / "w3_repeat4.jsonl").open("w") as out:
    for i, k in enumerate(schedule):
        row = bank[k].copy()
        family = row["template_id"]
        tpl = templates[family]
        phrasing = rng.randrange(len(tpl["phrasings"]))
        question, sql = w.T.render(tpl, row["params"], phrasing)
        assert sql == row["gold_sql"]
        row.update(qid=f"w3-r4-{i:04d}", pos=i, question=question, phrasing_id=phrasing,
                   is_repeat=family in families, is_instance_repeat=k in seen)
        seen.add(k)
        families.add(family)
        out.write(json.dumps(row) + "\n")
teachers = {r["gold_sql"] for r in read(source / "teacher_private.jsonl")}
summary = {}
for n in (2, 4, 8):
    path = dest / f"w3_repeat{n}.jsonl"
    if n != 4 and not path.exists():
        path.symlink_to(source / path.name)
    rows = read(path)
    counts = Counter(map(key, rows))
    assert len(rows) == len({r["qid"] for r in rows}) == 3000 and set(counts.values()) == {n}
    assert not teachers.intersection(r["gold_sql"] for r in rows)
    assert all(r["gold_rows"] and r["gold_ncols"] > 0 for r in rows)
    summary[n] = dict(instances=len(counts), families=len({r["template_id"] for r in rows}),
                      tenants=Counter(r["tenant"] for r in rows), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert summary[n]["families"] == 114
(dest / "streams.json").write_text(json.dumps(summary, indent=2))
print(summary, flush=True)
