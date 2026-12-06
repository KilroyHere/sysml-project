"""Past-only W3 retrieval replay. Gold SQL stands in for agent output; no database or GPU required."""

import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path
import platform
import time

import numpy as np
import sqlglot
from sqlglot import exp

from router import Router
from sql_context import DEFAULT_CATALOG_CHARS, DEFAULT_CATALOG_K, Catalog, eligible, terms


def percentiles(samples):
    if not samples:
        return {"p50": None, "p95": None}
    return {key: float(np.percentile(samples, p)) for key, p in (("p50", 50), ("p95", 95))}


def replay(rows, vectors, scope, k, max_chars):
    catalogs = [Catalog(256) for _ in range(4)] if scope == "private" else [Catalog(1024)]
    router = Router(lambda _: current)
    timings, errors, sizes = [], [], []
    policies = {name: dict(exact_available=0, exact_shown=0, template_available=0, template_shown=0,
                           enough_candidates=0, returned_k=0, skipped_for_budget_calls=0,
                           lookup_ms=[], prompt_chars=[]) for name in ("recent", "relevant")}
    # These trusted reference statements use benchmark tables. No table or gold labels enter ranking.
    tables, parsed = set(), {}
    for row in rows:
        sql = row["gold_sql"]
        if sql not in parsed:
            parsed[sql] = sqlglot.parse_one(sql, read="duckdb")
            tables.update(t.name.lower() for t in parsed[sql].find_all(exp.Table))
    admitted = {sql for sql in parsed if eligible(sql, tables) is None}
    labels = {}
    eligible_count = 0
    for i, (row, current) in enumerate(zip(rows, vectors, strict=True)):
        baseline = [float(np.mean(np.einsum("ij,j->i", np.stack(h), current))) for h in router.history
                    if len(h)]
        task_id = row["qid"]
        decision = router.assign(task_id, row["question"])
        if baseline:
            errors.append(float(np.max(np.abs(np.subtract(baseline, decision["similarities"])))))
            timings.append(decision["profile_score_ns"] / 1e6)
        router.finish(task_id)
        catalog = catalogs[decision["worker"] if scope == "private" else 0]
        task = dict(task_id=task_id, embedding=current, question_terms=terms(row["question"]))
        db, sql, template = row["tenant"], row["gold_sql"], row["template_id"]
        for policy, stats in policies.items():
            _, audit = catalog.retrieve(db, task, [], policy=policy, k=k, max_chars=max_chars)
            candidates = [labels[s] for s in audit["candidate_sources"]]
            shown = [labels[x["source"]] for x in audit["selected"]]
            stats["exact_available"] += any(s == sql for s, _ in candidates)
            stats["exact_shown"] += any(s == sql for s, _ in shown)
            stats["template_available"] += any(t == template for _, t in candidates)
            stats["template_shown"] += any(t == template for _, t in shown)
            stats["enough_candidates"] += len(candidates) >= k
            stats["returned_k"] += len(shown) == k
            stats["skipped_for_budget_calls"] += bool(audit["skipped_for_budget"])
            stats["lookup_ms"].append(audit["retrieval_ns"] / 1e6)
            stats["prompt_chars"].append(audit["response_chars"])
            if policy == "relevant":
                sizes.append(len(candidates))
        if sql in admitted:
            eligible_count += 1
            source = str(i)
            key = db, sql, 200
            outcome, entry = catalog.reserve(key, source, True, task)
            if outcome == "miss":
                labels[source] = sql, template
                catalog.publish(key, entry, ([], [], 0., None, None), None)
    for stats in policies.values():
        for name in ("lookup_ms", "prompt_chars"):
            stats[name] = percentiles(stats[name])
    return dict(tasks=len(rows), eligible_reference_tasks=eligible_count, max_candidates=max(sizes),
                profile_score_ms=percentiles(timings), max_score_difference=max(errors, default=None), policies=policies)


def capacity_check(vectors, size, k, max_chars):
    """Isolate a full catalog using different text keys and real W3 question vectors."""
    catalog = Catalog(size)
    for i in range(size):
        q = dict(task_id=str(i), embedding=vectors[i % len(vectors)])
        key = "fixture", f"SELECT sum(net_sales) FROM sales WHERE store_id = {i}", 200
        _, entry = catalog.reserve(key, str(i), True, q)
        catalog.publish(key, entry, (["sum"], [], 0., None, None), 1)
    timings = []
    for i in range(105):
        task = dict(embedding=vectors[i % len(vectors)], question_terms=terms("total store sales"))
        _, audit = catalog.retrieve("fixture", task, [], k=k, max_chars=max_chars)
        assert len(audit["selected"]) <= k and audit["response_chars"] <= max_chars and audit["candidate_count"] == size
        if i >= 5:
            timings.append(audit["retrieval_ns"] / 1e6)
    return percentiles(timings)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stream", type=Path)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--catalog-k", type=int, default=DEFAULT_CATALOG_K)
    p.add_argument("--catalog-chars", type=int, default=DEFAULT_CATALOG_CHARS)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-dir", type=Path)
    source.add_argument("--vectors", type=Path, help="Precomputed vectors verified against the question sequence")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.n < 1:
        p.error("--n must be positive")
    if args.catalog_k < 1 or args.catalog_chars < 64:
        p.error("--catalog-k must be positive and --catalog-chars must be at least 64")
    with args.stream.open(encoding="utf-8") as f:
        rows = list(map(json.loads, islice(f, args.n)))
    questions = [r["question"] for r in rows]
    digest = hashlib.sha256(json.dumps(questions, ensure_ascii=False).encode()).hexdigest()
    if args.vectors:
        with np.load(args.vectors) as archive:
            if str(archive["questions_sha256"]) != digest:
                raise ValueError("Embedding file does not match these questions in order")
            vectors, encoding_s = archive["vectors"], float(archive["encoding_s"])
    else:
        from encoder import MiniLM
        model = MiniLM(args.model_dir)
        start = time.perf_counter()
        vectors = np.concatenate([model.batch(questions[i:i+16])[0] for i in range(0, len(rows), 16)])
        encoding_s = time.perf_counter() - start
    if len(rows) != args.n or vectors.shape != (args.n, 384):
        raise ValueError("Unexpected question count or embedding shape")
    report = {scope: replay(rows, vectors, scope, args.catalog_k, args.catalog_chars)
              for scope in ("private", "shared")}
    report.update(catalog_k=args.catalog_k, catalog_chars=args.catalog_chars,
                  questions_sha256=digest, encoding_s_batched=encoding_s, host=platform.node(),
                  numpy=np.__version__, full_catalog_ms={n: capacity_check(vectors, n, args.catalog_k, args.catalog_chars)
                                                         for n in (256,1024)})
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
