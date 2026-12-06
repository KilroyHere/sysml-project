"""Read saved W3 traces on CPU. Export compact timing tables and a frozen response replay."""
import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from reduce_gold import reduce, write


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def piece(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"))


def replay(text, order):
    """Time assembly of exactly the displayed entries, alternating measurement order."""
    rows = json.loads(text) if text.startswith("[") else []
    prepared = [piece(row) for row in rows]
    times = [[], []]
    for repeat in range(8):
        for mode in [(order+repeat)%2, (order+repeat+1)%2]:
            start = time.perf_counter()
            parts = prepared if mode else [piece(row) for row in rows]
            result = "["+",".join(parts)+"]" if parts else "(no matching catalog entries yet)"
            times[mode].append((time.perf_counter()-start)*1e6)
            assert result == text
    return [statistics.median(v) for v in times]


def extra(root, out, arm, rows):
    tasks, origins, idx, audits = {}, {}, {}, {}
    times, sql_times, calls, gpu = [], [], [], []
    windows, roles, reserved = {}, {}, {}
    for line in next(root.glob("agents-*.jsonl")).open():
        e = json.loads(line)
        t, k = e.get("task_id"), e["event"]
        if k == "arrival":
            i = idx[t] = e["stream_index"]+1
            tasks[t] = dict(pos=i, measured=int(e["measured"]), start=e["ts_ns"]/1e9,
                            schedule_lag_s=(e["mono_ns"]-e["scheduled_ns"])/1e9)
        if t not in tasks:
            continue
        r = tasks[t]
        i = r["pos"]
        if k == "assigned":
            r.update(route_s=e["client_prepare_ns"]/1e9, live=sum(e["active_after"]))
            r["assignment_logged_ns"]=e["mono_ns"]
        elif k == "model_request" and e["turn"] == 1:
            r["prompt_hash"] = digest(json.dumps(e["messages_added"],sort_keys=True))
        elif k == "model_reply":
            times.append(dict(pos=i,area="model_http",s=e["elapsed_ns"]/1e9))
            if e["http_status"]==200:
                u=json.loads(e["body"]).get("usage") or {}
                r["prompt_tokens"]=r.get("prompt_tokens",0)+(u.get("prompt_tokens") or 0)
                r["cached_tokens"]=r.get("cached_tokens",0)+((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        elif k == "sql_lookup":
            roles[e["lookup"]] = e["role"]
            if e["outcome"] == "miss":
                origins[e["source"]] = (i,e["sql"])
                reserved[e["source"]] = e["mono_ns"]
        elif k == "catalog_lookup":
            pool = sorted({origins[s][0] for s in e["candidate_sources"]})
            audits[e["call_id"]] = dict(pos=i,candidates=e["candidate_count"],slots=len(e["selected"]),
                chars=e["response_chars"],lookup_ms=e["retrieval_ns"]/1e6,
                newly_reserved=sum(reserved[s]>r["assignment_logged_ns"] for s in e["candidate_sources"]),
                newly_reserved_selected=sum(reserved[x["source"]]>r["assignment_logged_ns"] for x in e["selected"]),
                pool_hash=digest(str(pool)),hint_hash=digest(json.dumps(e["hints"])))
        elif k == "tool_end":
            times.append(dict(pos=i,area="tool_"+e["tool"],s=e["elapsed_ns"]/1e9))
            if e["tool"]=="cached_queries":
                rec=audits.pop(e["call_id"])
                rec["response_hash"]=digest(e["result"])
                rec["fresh_us"],rec["prepared_us"]=replay(e["result"],len(calls)%2)
                calls.append(rec)
        elif k == "sql_end":
            sql_times.append(dict(pos=i,role=roles[e["source"]],s=e["runtime_s"],error=e.get("error") or ""))
        elif k == "task_end":
            windows[t] = e["ts_ns"]/1e9
            r.update(done_s=(e["done_ns"]-e["arrival_ns"])/1e9,
                     pred_hash=digest((e.get("outcome") or {}).get("pred_sql") or ""))
            for turn in e["turns"]:
                for tool in turn.get("tools",[]):
                    r["caller_tool_s"]=r.get("caller_tool_s",0)+tool["wall_s"]
                for name in ("queue_ms","prefill_ms","decode_ms"):
                    if turn.get(name) is not None:
                        r[name]=r.get(name,0)+turn[name]
                        r[name+"_reported"]=r.get(name+"_reported",0)+1
    ts={r["pos"]:r for r in tasks.values()}
    for r in rows:
        r.update(ts[r["pos"]])
    write(out/(arm+"_tasks.csv"),rows)
    for name, data in (("areas",times),("sql",sql_times),("lookups",calls)):
        write(out/(arm+"_"+name+".csv"),data)
    # Sampler timestamps are local Pacific time; restrict to the live workload.
    os.environ["TZ"]="America/Los_Angeles"
    time.tzset()
    first=min(r["start"] for r in rows)
    last=max(windows.values())
    with (root/"gpu-samples.csv").open() as f:
        for rec in list(csv.reader(f))[1:]:
            stamp,uuid,util,mem,vram,power,_=[v.strip() for v in rec]
            age=datetime.strptime(stamp,"%Y/%m/%d %H:%M:%S.%f").timestamp()-first
            if 0<=age<=last-first:
                gpu.append(dict(age_s=age,uuid=uuid,util=float(util),memory_util=float(mem),
                                vram_mib=float(vram),power_w=float(power)))
    write(out/(arm+"_gpu.csv"),gpu)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--reference-job",default="62253159")
    parser.add_argument("--preformat-job",default="62262862")
    args=parser.parse_args()
    traces,out=args.traces,args.out
    out.mkdir(exist_ok=True,parents=True)
    settings={}
    previous=None
    for arm,job in [("original",args.reference_job),("preformat",args.preformat_job)]:
        root=traces/job
        rows,config,unmatched=reduce(root,arm,out)
        assert not unmatched,unmatched
        ids=[(r["qid"],r["db"],r["template"]) for r in rows]
        if previous is not None:
            assert ids==previous and config["catalog_preformat"] and not config["gold_seed_count"]
            assert str(config["comparison_job"])==args.reference_job
            for key in ("model","stream_sha256","databases","rate","n","seed","assignment_policy",
                        "assignment_seed","sql_cache_scope","awareness","catalog_policy","catalog_k",
                        "catalog_chars","result_capture","tools_sha256","agent_file_sha256"):
                assert settings["original"][key]==config[key],key
        settings[arm]=config
        previous=ids
        extra(root,out,arm,rows)
    (out/"settings.json").write_text(json.dumps(settings,indent=2))
