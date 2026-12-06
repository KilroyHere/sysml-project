"""Instantiate the two model lanes from their respective verified 1k launchers."""
from pathlib import Path
import shutil

dest=Path(__file__).resolve().parent
root=dest.parents[1]
for model,previous,arm in [(8,"reasoning-p2P1gI7Z","qsub40"),(14,"qwen14-think-three","qsub14")]:
    origin=root/previous
    lane=dest/f"qwen{model}"
    lane.mkdir(exist_ok=True)
    code=lane/arm
    shutil.copytree(origin/arm,code,symlinks=True,dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__"))
    for name in ["qwen.path","check_reasoning.py","qformat.json"]:
        shutil.copy2(origin/name,lane/name)
    def edit(text,old,new):
        assert text.count(old)==1,old
        return text.replace(old,new)
    one=(origin/"one.sh").read_text()
    one=edit(one,"$R/fewshot-order-v1/pilot-truncated.json",'$D/../plan${W3_REPEAT}.json')
    (lane/"one.sh").write_text(one)
    p=code/"run_node.sbatch"
    old_rate = 40 if model == 8 else 60
    s=edit(p.read_text(), f"W3_N=1000 W3_RATE={old_rate}", "W3_N=3000 W3_RATE=60")
    s=edit(s,"deadline=$((SECONDS+1500))","deadline=$((SECONDS+3300))")
    s=edit(s,'out=$base/traces/${SLURM_JOB_ID:?}','out=$base/traces/${SLURM_JOB_ID:?}-expanded-r${W3_REPEAT:?}')
    s=edit(s,'python "$D/check_reasoning.py"','python "$D/../layouts.py"\npython "$D/check_reasoning.py"')
    p.write_text(s)
    p=code/"check_pilot_reference.py"
    s=edit(p.read_text(),'!= settings["stream_sha256"]:', '!= json.loads((stream.parent/"streams.json").read_bytes())[os.environ["W3_REPEAT"]]["sha256"]:')
    s=edit(s,'if s.strip()][:1000]','if s.strip()]\n    assert len(prefix) == 3000')
    p.write_text(s)
    p=code/"w3trace/admission.py"
    s=edit(p.read_text(),'if op == "select":','''if op == "initialize_layouts":
                            assert not state.counts and not state.resident and not state.pending
                            state.layouts = json.loads(Path(os.environ["W3_DEMO_LAYOUTS"]).read_bytes())["layouts"]
                            reply = {"layouts":len(state.layouts)}
                        elif op == "select":''')
    p.write_text(s)

