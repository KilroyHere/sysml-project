"""Compare MiniLM and BGE-small on W3, excluding duplicate text from candidates."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from encoder import MiniLM


def evaluate(rows, vectors):
    scores = vectors @ vectors.T
    hits = Counter()
    for i, row in enumerate(rows):
        candidates = [j for j, other in enumerate(rows)
                      if other["tenant"] == row["tenant"] and other["question"] != row["question"]]
        ranked = sorted(candidates, key=lambda j: -scores[i, j])
        for name, field in [("rephrasing", "gold_sql"), ("family", "template_id")]:
            pool = ranked if name == "rephrasing" else [
                j for j in ranked if rows[j]["gold_sql"] != row["gold_sql"]]
            if any(rows[j][field] == row[field] for j in pool):
                hits[name] += 1
                for k in [1, 5]:
                    hits[f"{name}@{k}"] += int(any(rows[j][field] == row[field] for j in pool[:k]))
    return dict(hits)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("stream", "minilm", "bge"):
        p.add_argument("--"+arg, type=Path, required=True)
    args = p.parse_args()
    with args.stream.open() as f:
        rows = list(map(json.loads, itertools.islice(f, 1000)))
    rows = list({(r["tenant"],r["question"],r["gold_sql"]):r for r in rows}.values())
    for name, directory in [("MiniLM", args.minilm), ("BGE-small", args.bge)]:
        model = MiniLM(directory)
        outputs = [v.name for v in model.model.get_outputs()]
        output = "last_hidden_state" if "last_hidden_state" in outputs else outputs[0]
        vectors = []
        start = perf_counter()
        for offset in range(0,len(rows),16):
            encoded = model.tokenizer.encode_batch([r["question"] for r in rows[offset:offset+16]])
            fields = {key: np.asarray([getattr(t, attr) for t in encoded],dtype=np.int64)
                      for key, attr in [("input_ids","ids"),("attention_mask","attention_mask"),("token_type_ids","type_ids")]
                      if key in model.inputs}
            hidden, = model.model.run([output],fields)
            assert hidden.ndim == 3, (name, output, hidden.shape)
            for h,t in zip(hidden,encoded):
                v = h[0] if name == "BGE-small" else h[np.asarray(t.attention_mask,dtype=bool)].mean(axis=0)
                vectors.append(v/np.linalg.norm(v))
        elapsed = perf_counter()-start
        print(json.dumps(dict(model=name,distinct=len(rows),embedding_seconds=elapsed,
                              counts=evaluate(rows,np.asarray(vectors)))),flush=True)
