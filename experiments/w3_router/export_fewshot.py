"""Audit the downloaded workloads and export verified, model-facing conversations."""
import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    refs = {r["qid"]: r for r in map(json.loads, (args.output / "teacher_private.jsonl").read_text().splitlines())}
    key = lambda r: (r["tenant"], r["gold_sql"])
    demo_keys = {key(r) for r in refs.values()}
    assert len(demo_keys) == 20
    pools = {}
    audit = {"workloads": {}, "examples": []}
    for repeat in (2, 8):
        path = args.output / f"w3_repeat{repeat}.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as f:
            rows = list(map(json.loads, f))
        counts = Counter(map(key, rows))
        assert len(rows) == 3000 and len({r["qid"] for r in rows}) == 3000
        assert set(counts.values()) == {repeat} and demo_keys.isdisjoint(counts)
        pools[repeat] = set(counts)
        audit["workloads"][repeat] = dict(instances=len(counts), families=len({r["template_id"] for r in rows}),
            tasks=len(rows), exact_holdout_overlap=0, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            teacher_sql_on_other_database=len({sql for _, sql in counts} & {sql for _, sql in demo_keys}))
    assert pools[8] <= pools[2]
    examples = []
    for qid, ref in sorted(refs.items()):
        folder = args.runs / qid
        record = json.loads((folder / "verified.json").read_text(encoding="utf-8"))
        assert record["grade"]["correct"] and record["qid"] == qid and record["tenant"] == ref["tenant"]
        messages = record["messages"]
        assert messages[-1]["role"] == "assistant" and messages[-1]["content"].strip() == record["final"].strip()
        calls = [c["function"]["name"] for m in messages for c in m.get("tool_calls", [])]
        results = [m for m in messages if m["role"] == "tool"]
        assert calls and len(calls) == len(results) and all(m["content"] for m in results)
        assert messages[0]["role"] == "system" and messages[1]["role"] == "user"
        examples.append(dict(qid=qid, tenant=ref["tenant"], template_id=ref["template_id"],
                             question=messages[1]["content"], messages=messages[1:]))
        audit["examples"].append(dict(qid=qid, tenant=ref["tenant"], template_id=ref["template_id"],
            model=record["model"], accepted_attempt=record["attempt"], tool_calls=dict(Counter(calls)),
            used_original_phrasing=messages[1]["content"] == ref["question"],
            graded_attempts=sum(1 for _ in folder.glob("attempt-*/grade.json")),
            final_sql=record["grade"]["sql"], gold_rows=len(ref["gold_rows"])))
    assert Counter(r["tenant"] for r in examples) == dict(tpcds_sf10=10, tpch_sf10=5, tpch_sf100=5)
    (args.output / "fewshot_examples.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in examples), encoding="utf-8")
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Verified {len(examples)} demonstrations and both 3,000-task streams")


if __name__ == "__main__":
    main()
