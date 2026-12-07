"""Apply the rerun changes to Shourya's frozen 14B launcher. Idempotent: always edits from the .orig copy."""
import shutil
import sys
from pathlib import Path

E = Path(sys.argv[1])
q = E / "qwen14"


def edit(path, pairs):
    orig = path.with_name(path.name + ".orig")
    if not orig.exists():
        shutil.copy2(path, orig)
    s = orig.read_text()
    for old, new in pairs:
        assert s.count(old) == 1, (path, old)
        s = s.replace(old, new)
    path.write_text(s)


# 1. Runtime: Shourya's private overlay (fewshot-order-v1) is not readable outside his scratch.
#    Use a copy of dbkv-env with the same vllm/torch/transformers/arctic-inference versions.
#    Databases: verified copies of the team snapshots under $R/db.
edit(q / "one.sh", [(
    'cd "$R/fewshot-order-v1"\n'
    'mkdir "$L/overlay"\n'
    'tar -xzf imports-62465497.tgz -C "$L/overlay"\n'
    'zstd -dc partial-env-latest.zst | tar -C "$L" -xf -\n'
    'export W3_RUNTIME_ENV="$L/dbkv-env" PYTHONPATH="$L/overlay"\n'
    'python3 repair-runtime.py "$SCRATCH/envs/dbkv-env/lib/python3.11/site-packages" "$W3_RUNTIME_ENV/lib/python3.11/site-packages"\n',
    '# Rerun change 1: copy of dbkv-env (same versions) in place of the private overlay; verified DB copies.\n'
    'cd "$R"\n'
    'export W3_RUNTIME_ENV="$SCRATCH/envs/w3-14b-env" W3_DB_ROOT="$R/db"\n',
)])

sb = q / "qsub14" / "run_node.sbatch"
edit(sb, [
    # 2. Pre-flight: check inputs by content (checksums) instead of Shourya's absolute paths and mtimes.
    ('"$code/check_pilot_reference.py"', '"$D/../check_rerun.py"'),
    # 3. Traces on node-local /tmp during the run, copied to $base/traces on exit.
    #    The failed 4x run stalled behind the trace writer's bounded queue.
    ('mkdir -p "$(dirname "$out")"\nmkdir "$out"\n',
     '# Rerun change 3: write traces to node-local /tmp, copy to scratch on exit.\n'
     'final=$out\nout=/tmp/w3-local/$(basename "$final")\n'
     'mkdir -p "$(dirname "$out")" "$(dirname "$final")"\nmkdir "$out" "$final"\n'),
    ('    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done\n}\n',
     '    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done\n'
     '    cp -a "$out/." "$final/" && echo "Trace copied to $final" || echo "Trace copy failed" >&2\n}\n'),
])
print("launcher patched")
