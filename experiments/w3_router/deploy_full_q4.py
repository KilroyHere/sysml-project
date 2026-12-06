"""Prepare a separate Perlmutter 1k lane using Qwen Q4 for all question embeddings."""
import os
from pathlib import Path
import shutil

root = Path(os.environ["SCRATCH"]) / "w3-router"
source = root / "q4-router-pilot-1k"
lane = root / "q4-all-1k"
code = lane / "qsub60"
expanded = root / "repeat3k-qwen/expanded"
lane.mkdir(exist_ok=True)
shutil.copytree(source / "qsub60", code, symlinks=True, dirs_exist_ok=True)
for name in ("one.sh", "qformat.json", "qwen.path", "check_reasoning.py"):
    shutil.copy2(source / name, lane / name)

def change(path, old, new):
    text = path.read_text()
    assert text.count(old) == 1, (path, old)
    path.write_text(text.replace(old, new))

router = code / "q4_pilot_router.py"
text = router.read_text()
text = text[:text.index("class PilotRouter")] + text[text.index("def main"): ]
router.write_text(text)
change(router, '    catalog_trace = Trace(args.trace_dir,"catalog-encoder")', '')
change(router, '    catalog = BatchEncoder(MiniLM(args.model_dir),catalog_trace,args.embedding_batch)\n    router = PilotRouter(routing,args.seed,args.history_size,32,trace)\n    router.catalog = catalog',
       '    router = Router(routing,args.seed,args.history_size,32,trace)')
change(router, 'catalog_encoder="MiniLM",\n               catalog_revision=(args.model_dir/"REVISION").read_text().strip()', 'catalog_encoder="Qwen3-Embedding-0.6B-Q4", fewshot_encoder="Qwen3-Embedding-0.6B-Q4"')
change(router, '        catalog.close()\n', '')
change(router, '        catalog_trace.close()\n', '')
change(router, 'from encoder import BatchEncoder, MiniLM', 'from encoder import BatchEncoder')
change(router, 'Qwen Q4 assignment with the original MiniLM SQL-catalog embedding.', 'One Qwen Q4 embedding per incoming question for routing and SQL retrieval.')
change(code / "fewshot.py", 'from encoder import MiniLM', 'from q4_pilot_router import Q4')
change(code / "fewshot.py", 'model = MiniLM(args.model)', 'model = Q4(args.model)')
change(code / "fewshot.py", '(args.model/"REVISION").read_text().strip()', '"Qwen3-Embedding-0.6B-Q4-36a6d64"')
change(lane / "one.sh", '$R/fewshot-order-v1/pilot-truncated.json', '$L/pilot-q4.json')
change(lane / "one.sh", 'bash "$W3_CODE/run_node.sbatch"', '''stream=/global/cfs/cdirs/m4999/team19/ap2568/dbkv-data/w3/streams/w3_mix_s0.jsonl
"$W3_CODE/env/bin/python" "$W3_CODE/fewshot.py" --bank "$W3_FEWSHOT_BANK" --model "$R/encoder-comparison/qwen-q4" --stream "$stream" --out "$W3_FEWSHOT_PLAN" --content truncated --n 1000
bash "$W3_CODE/run_node.sbatch"''')
shutil.copy2(expanded / "qwen8/qsub40/w3trace/admission.py", code / "w3trace/admission.py")
shutil.copy2(expanded / "layouts.py", lane / "layouts.py")
change(lane / "layouts.py", 'for line in Path(os.environ["W3_STREAM"]).read_bytes().splitlines():',
       'for line in Path(os.environ["W3_STREAM"]).read_bytes().splitlines()[:1000]:')
change(code / "run_node.sbatch", 'python "$D/check_reasoning.py"',
       'W3_STREAM="$stream" python "$D/layouts.py"\npython "$D/check_reasoning.py"')
