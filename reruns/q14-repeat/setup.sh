#!/bin/bash
# Prepare $SCRATCH for the Qwen3-14B 4x and 8x expanded-repeat reruns.
# Mirrors Shourya's layout under $SCRATCH/w3-router so the frozen launcher keeps its relative paths.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
S=/global/cfs/cdirs/m4999/team19/shared/w3-router-pilot-1k
R=$SCRATCH/w3-router
E=$R/repeat3k-qwen/expanded
INSPECT=$SCRATCH/w3-14b-rerun/inspect/traces
MODEL=/pscratch/sd/a/ap2568/huggingface/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18
mkdir -p "$R" "$INSPECT"
log(){ echo "$(date -Is) $*"; }

log "1. frozen launcher (runs-20261206/runtime.tar.zst)"
[[ -d $E/qwen14 ]] || tar --zstd -xf "$S/runs-20261206/runtime.tar.zst" -C "$R" repeat3k-qwen/expanded

log "2. router env and MiniLM (src/w3/setup.sh)"
bash "$repo/src/w3/setup.sh"
for n in env model versions.txt; do ln -sfn "$R/cpu-router/$n" "$E/qwen14/qsub14/$n"; done
[[ $(cat "$R/cpu-router/model/REVISION") == 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 ]]

log "3. frozen agent, few-shot bank, layout source trace, reference traces"
mkdir -p "$R/agent"
for f in run_w.py tools_duckdb.py; do
    git -C /global/cfs/cdirs/m4999/team19/ap2568/dbkv show "defc2fa98b60b9da750791ed86fccd55de9974ba:harness/agent_duckdb/$f" > "$R/agent/$f"
done
tar --zstd -xf "$S/runs-20261205/workload-inputs.tar.zst" -C "$R" repeat-20261202/fewshot_examples.jsonl
[[ -n $(ls "$R"/traces/62682403-truncated-canonical-substitute/agents-*.jsonl 2>/dev/null) ]] || \
    tar --zstd -xf "$S/runs-20261205/62682403-truncated-canonical-substitute.tar.zst" -C "$R" \
        --wildcards 'traces/62682403-truncated-canonical-substitute/agents-*.jsonl'
for run in 62736056-expanded-r4-truncated-canonical-substitute 62740019-expanded-r8-truncated-canonical-substitute \
           62733724-expanded-r2-truncated-canonical-substitute; do
    [[ -d $INSPECT/$run/agent ]] || tar --zstd -xf "$S/runs-20261206/traces/$run.tar.zst" -C "$INSPECT/.." \
        --wildcards "traces/$run/agent/*" "traces/$run/fewshot_examples.jsonl" "traces/$run/plan*.json" \
        "traces/$run/agent-versions.txt" "traces/$run/token-layouts.json"
done

log "4. databases: copy the team snapshots and verify SHA-256"
mkdir -p "$R/db/tpch" "$R/db/tpcds"
for f in tpch/tpch_sf10.duckdb tpch/tpch_sf100.duckdb tpcds/tpcds_sf10.duckdb; do
    if [[ ! -s $R/db/$f ]]; then cp "$S/$f" "$R/db/$f.partial"; mv "$R/db/$f.partial" "$R/db/$f"; fi
done
(cd "$R/db" && grep duckdb "$S/SHA256SUMS" | sha256sum -c -)
python3 - "$R/db" <<'PY'
import json,sys
from pathlib import Path
d=Path(sys.argv[1]).resolve()
st={str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in d.glob("*/*.duckdb")}
(d/"stamps.json").write_text(json.dumps(st,indent=1))
PY

log "5. runtime env: copy of dbkv-env plus the trace plugin"
N=$SCRATCH/envs/w3-14b-env
if [[ ! -x $N/bin/python ]]; then
    rm -rf "$N.partial"; cp -a "$SCRATCH/envs/dbkv-env" "$N.partial"; mv "$N.partial" "$N"
fi
"$N/bin/python" -m pip uninstall -y dbkv_jointspec dbkv_steplog dbkv_taskevict || true
"$N/bin/python" -m pip install --no-deps --no-build-isolation "$repo/src/w3"
"$N/bin/python" -m pip freeze > "$SCRATCH/w3-14b-rerun/w3-14b-env.freeze"
python3 - "$INSPECT/62733724-expanded-r2-truncated-canonical-substitute/agent-versions.txt" "$SCRATCH/w3-14b-rerun/w3-14b-env.freeze" <<'PY'
import sys
def load(p):
    out={}
    for l in open(p):
        l=l.strip()
        if not l or l.startswith("-e"): continue
        name,_,ver=l.partition(" @ ") if " @ " in l else l.partition("==")
        out[name.lower().replace("_","-")]=ver.strip()
    return out
his,ours=map(load,sys.argv[1:3])
diff=[(k,his.get(k),ours.get(k)) for k in sorted(set(his)|set(ours)) if his.get(k)!=ours.get(k)]
print("package differences against Shourya's 14B 2x runtime:")
for k,a,b in diff: print(f"  {k}: his={a} ours={b}")
PY

log "6. model path and launcher patches"
[[ -s $MODEL/config.json ]]
echo "$MODEL" > "$E/qwen14/qwen.path"
python3 "$here/apply.py" "$E"
cp "$here/check_rerun.py" "$E/check_rerun.py"
python3 - "$R" "$INSPECT" "$E" <<'PY'
import hashlib,json,sys
from pathlib import Path
R,I,E=map(Path,sys.argv[1:4])
h=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
r4=I/"62736056-expanded-r4-truncated-canonical-substitute"; r8=I/"62740019-expanded-r8-truncated-canonical-substitute"
ref={"agent":{n:h(r4/"agent"/n) for n in ("run_w.py","tools_duckdb.py")},
     "bank":h(r4/"fewshot_examples.jsonl"),"plan":{"4":h(r4/"plan4.json"),"8":h(r8/"plan8.json")}}
for n in ("run_w.py","tools_duckdb.py"): assert h(R/"agent"/n)==ref["agent"][n],n
assert h(R/"repeat-20261202/fewshot_examples.jsonl")==ref["bank"],"bank"
for f in ("4","8"): assert h(E/f"plan{f}.json")==ref["plan"][f],f"plan{f}"
(R/"rerun-reference.json").write_text(json.dumps(ref,indent=1))
print("frozen agent, bank and plans match Shourya's recorded runs")
PY
log "setup done"
