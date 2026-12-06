"""Build prefix blocks using the actual running endpoint before opening the arrival stream."""
from array import array
import hashlib
import json
import os
from pathlib import Path
import sys
from urllib.request import urlopen, Request

code=Path(os.environ["W3_CODE"])
sys.path.insert(0,str(code))
from fewshot import FewShot
from w3trace.admission import command

root=Path(os.environ["SCRATCH"])/"w3-router"
archive=root/"traces/62682403-truncated-canonical-substitute"
old=json.loads((Path(os.environ["D"])/"qformat.json").read_bytes())["layouts"]
samples={}
for shard in archive.glob("agents-*.jsonl"):
    bench={}
    with shard.open("rb") as stream:
        for line in stream:
            if b'"event":"fewshot_selection"' in line[:210]:
                e=json.loads(line)
                bench[e["task_id"]]=e["tenant"].split("_")[0]
            elif b'"event":"model_request"' in line[:210]:
                e=json.loads(line)
                if e["turn"]==1:
                    samples[bench[e["task_id"]]]=(e["messages_added"][0],e["messages_added"][-1],e["options"]["tools"])
                    if len(samples)==2:
                        break
    if len(samples)==2:
        break
assert set(samples)=={"tpch","tpcds"}
shots=FewShot(os.environ["W3_FEWSHOT_BANK"],os.environ["W3_FEWSHOT_PLAN"],"canonical",3)
combos=set()
for line in Path(os.environ["W3_STREAM"]).read_bytes().splitlines():
    row=json.loads(line)
    ids=shots.plan["questions"][row["question"]]["selected"][:3]
    combos.add((row["bench"],*sorted(ids)))
trie={}
layouts={}
for bench,*ids in sorted(combos):
    system,user,tools=samples[bench]
    msgs=[system]+[m for i in ids for m in shots.messages[i]]
    def tokens(last):
        data=dict(model=os.environ["W3_SERVED_MODEL"],messages=msgs+[last],tools=tools,
                  add_generation_prompt=True,chat_template_kwargs=dict(enable_thinking=True))
        req=Request("http://127.0.0.1:9120/tokenize",data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
        with urlopen(req,timeout=90) as res:
            return json.load(res)["tokens"]
    live=tokens(user)
    probe=tokens(dict(role="user",content="~Prefix boundary probe"))
    common=next((i for i,(a,b) in enumerate(zip(live,probe)) if a!=b),min(len(live),len(probe)))
    assert common>16 and len(probe)-common<32
    n=common//16*16
    blocks=[]
    parent=0
    for i in range(0,n,16):
        parent=trie.setdefault((parent,tuple(live[i:i+16])),len(trie)+1)
        blocks.append(parent)
    key="|".join([bench,*ids])
    digest=hashlib.sha256(array("I",live[:n]).tobytes()).hexdigest()
    if key in old:
        assert digest==old[key]["digest"],key
    layouts[key]=dict(blocks=blocks,digest=digest)
overlap=len(layouts.keys() & old.keys())
assert overlap>0
target=Path(os.environ["W3_DEMO_LAYOUTS"])
tmp=target.with_suffix(".tmp")
tmp.write_text(json.dumps(dict(block_tokens=16,layouts=layouts)))
tmp.replace(target)
for i in range(4):
    assert command(i,op="initialize_layouts")=={"layouts":len(layouts)}
print(f"Installed {len(layouts)} layouts on four replicas; {overlap} historical digests verified.",flush=True)

