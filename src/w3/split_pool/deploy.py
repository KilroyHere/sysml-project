"""Build isolated copies of the frozen pilot with the two serving topologies."""
import os
from pathlib import Path
import shutil

dest=Path(__file__).resolve().parent
base=dest.parent
original=base/"reasoning-p2P1gI7Z"
def edit(s,a,b,count=1):
    assert s.count(a)==count,(a,s.count(a))
    return s.replace(a,b)

for mode in ["mixed","pd22"]:
    lane=dest/mode
    lane.mkdir(exist_ok=True)
    code=lane/"qsub60"
    shutil.copytree(original/"qsub60",code,symlinks=True,dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__"))
    for name in ["qformat.json","gformat.json","qwen.path","model.path","granite_final_prompt.py"]:
        shutil.copy2(original/name,lane/name)
    for name in ["proxy.py","complexity.py","isolation.py","launch_backends.sh","check_pool.py"]:
        shutil.copy2(dest/name,code/name)
    one=(original/"one.sh").read_text()
    one=edit(one,'bash "$W3_CODE/run_node.sbatch"', '''unset W3_DEMO_POLICY
export VLLM_ENGINE_READY_TIMEOUT_S=2400
export W3_POOL='''+mode+'''
umask 077
if [[ $W3_POOL == pd22 ]]; then
    mkdir "$L/nixl"
    unzip -oq "$D/../nixl.whl" -d "$L/nixl"
    unzip -oq "$D/../meta.whl" -d "$L/nixl"
    export PYTHONPATH="$L/nixl:$PYTHONPATH"
fi
bash "$W3_CODE/run_node.sbatch"''')
    (lane/"one.sh").write_text(one)
    p=code/"run_node.sbatch"
    s=edit(p.read_text(),'out=$base/traces/${SLURM_JOB_ID:?}','out=$base/traces/${SLURM_JOB_ID:?}-$W3_POOL')
    a=s.index('for i in 0 1 2 3; do\n    port=')
    b=s.index('deadline=$((SECONDS+1500))',a)
    s=s[:a]+'''cp "$code"/{proxy,complexity,isolation,check_pool}.py "$out/"
cp "$code/launch_backends.sh" "$D/granite_final_prompt.py" "$out/"
source "$out/launch_backends.sh"
'''+s[b:]
    s=edit(s,'SECONDS+1500','SECONDS+3300')
    s=edit(s,'"${urls[@]/%//health}"','"${physical_urls[@]/%//health}"')
    s=edit(s,'python "$D/check_reasoning.py" "Qwen/Qwen3-8B" "$out"','python "$out/check_pool.py"')
    p.write_text(s)
    p=code/"sql_context.py"
    s=p.read_text()
    s=edit(s,'catalogs[task["worker"] if scope == "private" else 0]','task["session_catalog"]',3)
    p.write_text(s)
    p=code/"run_agents.py"
    s=edit(p.read_text(),'context = TURN.set(state)','from sql_context import Catalog\n            state["session_catalog"] = Catalog(256, args.catalog_preformat)\n            context = TURN.set(state)')
    s=edit(s,'sql_cache_scope=args.scope','sql_cache_scope="task", serving_topology=os.environ["W3_POOL"]')
    p.write_text(s)
    p=code/"w3trace/engine.py"
    s=edit(p.read_text(),'    instrument_cache(SuffixDecodingCache)','    from isolation import install as install_isolation\n    install_isolation()\n    instrument_cache(SuffixDecodingCache)')
    p.write_text(s)
    if mode=="mixed":
        # Keep the original baseline router source for the input checks.
        p=code/"router.py"
        s=edit(p.read_text(),'            score_ns = time.monotonic_ns()', '''            from complexity import estimate
            complexity_score, cues, tier = estimate(question)
            ranked = [i for i in ranked if (i >= 2) == (tier == "granite")]
            score_ns = time.monotonic_ns()''')
        s=edit(s,'decision = dict(task_id=task_id, route=route','decision = dict(tier=tier, complexity_score=complexity_score, cues=cues, task_id=task_id, route=route')
        (code/"mixed_router.py").write_text(s)
        p=code/"run_node.sbatch"
        s=edit(p.read_text(),'setsid "$code/env/bin/python" "$out/router.py"', 'cp "$code/mixed_router.py" "$code/complexity.py" "$out/"\nsetsid "$code/env/bin/python" "$out/mixed_router.py"')
        p.write_text(s)

