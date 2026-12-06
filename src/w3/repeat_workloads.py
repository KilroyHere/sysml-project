"""Build W3 repeat-factor streams. Run with W3's harness/w3 on PYTHONPATH."""
import itertools
import json
import os
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import build_w3 as w

OUT = Path(os.environ["W3_REPEAT_DIR"])
W3 = Path(os.environ.get("W3_SHARED", "/global/cfs/cdirs/m4999/team19/ap2568/dbkv-data/w3"))
SEED = 20261202
templates = {t["id"]: t for t in w.load_pool(verbose=False)[0]}


def read(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def write(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")
    tmp.replace(path)


def key(row):
    return row["tenant"], row["gold_sql"]


def task(row, phrasing, name, i):
    question, sql = w.T.render(templates[row["template_id"]], row["params"], phrasing)
    assert sql == row["gold_sql"]
    return dict(qid=f"{name}-{i:04d}", pos=i, tenant=row["tenant"], db_path=w.TENANTS[row["tenant"]],
                bench=row["bench"], template_id=row["template_id"], phrasing_id=phrasing,
                params=row["params"], question=question, evidence="", gold_sql=sql, gold_rows=row["gold_rows"],
                gold_ncols=row["ncols"], gold_runtime_s=row["runtime_s"], complexity=row["complexity"],
                instance=row["instance"])


def teachers():
    with (W3 / "streams/w3_mix_s0.jsonl").open() as f:
        old = {key(json.loads(line)) for line in itertools.islice(f, 1000)}
    eligible = {key(r): r for r in read(W3 / "bank/bank.jsonl") if key(r) not in old}
    rng = random.Random(SEED)
    sample = []
    for tenant, count in [("tpcds_sf10", 10), ("tpch_sf10", 5), ("tpch_sf100", 5)]:
        sample.extend(rng.sample(sorted(k for k in eligible if k[0] == tenant), count))
    rng.shuffle(sample)
    rows = [task(eligible[k], rng.randrange(len(templates[eligible[k]["template_id"]]["phrasings"])),
                 "teacher", i) for i, k in enumerate(sample)]
    assert len(set(map(key, rows)) - old) == 20
    write(OUT / "teacher_private.jsonl", rows)


def expand(args):
    import duckdb
    tid, tenant, existing, target = args
    path = OUT / f"bank-{tenant}-{tid}.jsonl"
    if path.exists():
        return
    known = set(existing)
    tpl = templates[tid]
    rows = []
    with duckdb.connect(w.TENANTS[tenant], read_only=True) as con:
        con.execute("SET memory_limit='16GB'")
        for i in range(6, 206):
            if len(rows) + len(existing) >= target:
                break
            con.execute("SET threads=8")
            params = w.T.draw_params(tpl, random.Random(f"W3-bank-{tid}-{tenant}-{i}"), con, tenant)
            _, sql = w.T.render(tpl, params, 0)
            if sql in known:
                continue
            known.add(sql)
            a, nc, runtime, error = w.run(con, sql)
            if error or not a or len(a) > w.MAX_ROWS:
                continue
            con.execute("SET threads=4")
            b, _, _, error = w.run(con, sql)
            if error or w.canon(a) != w.canon(b):
                continue
            rows.append(dict(tenant=tenant, template_id=tid, params=params, gold_sql=sql,
                             gold_rows=w.canon(a), ncols=nc, runtime_s=runtime, instance=i,
                             complexity=tpl.get("complexity"), bench=w.bench_of(tpl)))
    write(path, rows)
    print(tenant, tid, len(rows), flush=True)


def diverse(rows, quotas, rng):
    chosen = []
    for tenant, quota in quotas.items():
        groups = defaultdict(list)
        for row in rows:
            if row["tenant"] == tenant:
                groups[row["template_id"]].append(row)
        for group in groups.values():
            rng.shuffle(group)
        while quota:
            families = [k for k, group in groups.items() if group]
            if not families:
                raise ValueError(f"{tenant} lacks {quota} distinct validated instances")
            rng.shuffle(families)
            for family in families[:quota]:
                chosen.append(groups[family].pop())
                quota -= 1
    return chosen


def build():
    bank = {key(r): r for r in read(W3 / "bank/bank.jsonl")}
    pairs = defaultdict(list)
    for r in bank.values():
        pairs[r["template_id"], r["tenant"]].append(r["gold_sql"])
    jobs = [(tid, ten, sqls, 32 if ten.startswith("tpch") else 13) for (tid, ten), sqls in pairs.items()]
    random.Random(SEED).shuffle(jobs)
    with ProcessPoolExecutor(12) as pool:
        list(pool.map(expand, jobs))
    for path in sorted(OUT.glob("bank-*.jsonl")):
        bank.update((key(r), r) for r in read(path))
    demos = {key(r) for r in read(OUT / "teacher_private.jsonl")}
    demo_sql = {sql for _, sql in demos}
    rng = random.Random(SEED)
    large = diverse([bank[k] for k in sorted(bank) if k[1] not in demo_sql],
                    dict(tpcds_sf10=750, tpch_sf10=375, tpch_sf100=375), rng)
    small = diverse(large, dict(tpcds_sf10=187, tpch_sf10=94, tpch_sf100=94), rng)
    manifest = dict(seed=SEED, identity=["tenant", "gold_sql"], streams={})
    with (W3 / "streams/w3_mix_s0.jsonl").open() as f:
        old = {key(json.loads(line)) for line in itertools.islice(f, 1000)}
    assert len(demos) == 20 and demos.isdisjoint(old)
    manifest["teacher_sql_seen_in_original_1k_on_other_database"] = len(demo_sql & {sql for _, sql in old})
    for repeats, source in [(2, large), (8, small)]:
        items = source * repeats
        rng.shuffle(items)
        rows, seen, seen_keys = [], set(), set()
        for i, r in enumerate(items):
            row = task(r, rng.randrange(len(templates[r["template_id"]]["phrasings"])), f"w3-r{repeats}", i)
            row.update(is_repeat=r["template_id"] in seen, is_instance_repeat=key(r) in seen_keys)
            seen.add(r["template_id"])
            seen_keys.add(key(r))
            rows.append(row)
        counts = Counter(map(key, rows))
        assert len(rows) == 3000 and set(counts.values()) == {repeats} and not demos.intersection(counts)
        write(OUT / f"w3_repeat{repeats}.jsonl", rows)
        manifest["streams"][str(repeats)] = dict(
            tasks=len(rows), instances=len(counts), families=len(seen),
            instances_by_family=Counter(r["template_id"] for r in source),
            tasks_by_tenant=Counter(r["tenant"] for r in rows), overlaps_with_teacher=len(demos.intersection(counts)),
            overlaps_with_original_1k_instances=len(old.intersection(counts)))
        print(repeats, len(counts), len(seen), Counter(r["tenant"] for r in rows), flush=True)
    (OUT / "summary.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    {"teachers": teachers, "build": build}[sys.argv[1]]()
