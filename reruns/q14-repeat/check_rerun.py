"""Rerun pre-flight. Same inputs as Shourya's 14B repeat runs, checked by content instead of his paths."""
import hashlib
import json
import os
import sys
from pathlib import Path

base, code, data, w3, stream, model = map(Path, sys.argv[1:7])
rep = os.environ["W3_REPEAT"]
h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
want = json.loads((stream.parent / "streams.json").read_bytes())[rep]["sha256"]
assert h(stream) == want, ("stream differs from the recorded repeat stream", stream)
rows = [json.loads(s) for s in stream.read_bytes().splitlines() if s.strip()]
assert len(rows) == 3000
stamps = json.loads((data / "stamps.json").read_bytes())
for bench, tenant in {(r["bench"], r["tenant"]) for r in rows}:
    p = (data / bench / (tenant + ".duckdb")).resolve(strict=True)
    assert stamps[str(p)] == [p.stat().st_size, p.stat().st_mtime_ns], ("database changed after its checksum", p)
assert model.resolve() == Path((Path(os.environ["D"]) / "qwen.path").read_text().strip()).resolve()
assert (code / "model/REVISION").read_text().strip() == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ref = json.loads((base / "rerun-reference.json").read_bytes())
for name in ("run_w.py", "tools_duckdb.py"):
    assert h(base / "agent" / name) == ref["agent"][name], name
assert h(os.environ["W3_FEWSHOT_BANK"]) == ref["bank"]
assert h(os.environ["W3_FEWSHOT_PLAN"]) == ref["plan"][rep]
print("rerun check passed", flush=True)
