"""Compare follow-up inputs with the recorded original semantic run before model startup."""
import hashlib
import json
import os
import sys
from pathlib import Path


def check(base, code, db_root, w3, stream, model):
    original = base / "traces" / os.environ.get("W3_COMPARISON_JOB","62253159")
    with next(original.glob("agents-*.jsonl")).open() as f:
        settings = next(e for e in map(json.loads, f) if e["event"] == "experiment")
    data = stream.read_bytes()
    if hashlib.sha256(data).hexdigest() != settings["stream_sha256"]:
        raise ValueError(f"Stream differs from job {original.name}")
    prefix = [json.loads(s) for s in data.splitlines() if s.strip()][:1000]
    dbs = {(db_root / r["bench"] / (r["tenant"]+".duckdb")).resolve(strict=True) for r in prefix}
    stamps = {(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in dbs}
    if stamps != {(d["path"], d["bytes"], d["mtime_ns"]) for d in settings["databases"]}:
        raise ValueError(f"Database paths, sizes or modification times differ from job {original.name}")
    if model.resolve() != Path((original/"model-path.txt").read_text().strip()).resolve():
        raise ValueError("Different Qwen checkpoint")
    with next(original.glob("router-*.jsonl")).open() as f:
        router = next(e for e in map(json.loads, f) if e["event"] == "router_config")
    if (code/"model/REVISION").read_text().strip() != router["model_revision"]:
        raise ValueError("Different MiniLM revision")
    if os.environ.get("W3_VARIANT") == "gold100":
        bank = json.loads(Path(os.environ["W3_GOLD_FILE"]).read_bytes())
        if (bank["stream_sha256"] != settings["stream_sha256"]
                or set(bank["entries"]) != {r["qid"] for r in prefix[:100]}
                or bank["databases"] != {str(p): [p.stat().st_size,p.stat().st_mtime_ns] for p in dbs
                                         if any(p.name == r["tenant"]+".duckdb" for r in prefix[:100])}):
            raise ValueError("Prepared gold bank differs from this stream prefix or database snapshot")
    for name in ("run_w.py", "tools_duckdb.py"):
        if (base/"agent"/name).read_bytes() != (original/"agent"/name).read_bytes():
            raise ValueError(f"Different frozen agent file: {name}")
    for name in ("router.py","encoder.py"):
        if (code/name).read_text() != (original/name).read_text():
            raise ValueError(f"Different routing or encoding implementation: {name}")
    if settings["assignment_policy"] != "semantic" or (settings["n"], settings["rate"], settings["seed"]) != (1000,60,0):
        raise ValueError("Unexpected original experiment settings")
    for opt in ("tpch","tpcds"):
        # The original model request contains the exact system prompt and schema brief.
        with next(original.glob("agents-*.jsonl")).open("rb") as f:
            brief = (w3/f"brief_{opt}_compact.txt").read_text().strip()
            if not any(json.loads(line)["messages_added"][0]["content"].endswith(brief)
                       for line in f if b'"event":"model_request"' in line[:180]
                       and b'"previous_messages":0,' in line[:550]):
                raise ValueError(f"No matching original schema brief for {opt}")


if __name__ == "__main__":
    check(*(Path(arg) for arg in sys.argv[1:]))
    print("Reference inputs match the recorded semantic run")
