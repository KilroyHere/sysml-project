"""Replay per-worker frequency admission and one-example substitutions on a three-shot trace."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import gzip
import hashlib
from array import array
import json
import re

TURN = re.compile(r'([0-9a-f]{32}-\d{5})-turn1(?:-|$)')
BUDGET_TOKENS = 136720
BLOCK_TOKENS = 16  # Replay granularity. Physical residency is not available in these traces.


def read_tasks(directory):
    tasks = defaultdict(dict)
    for p in directory.glob('agents-*.jsonl'):
        with p.open('rb') as f:
            for line in f:
                h = line[:190]
                if b'"event":"fewshot_selection"' in h:
                    e=json.loads(line)
                    tasks[e['task_id']].update(at=e['mono_ns'], position=e['stream_index'], worker=e['worker'],
                        group=tuple(e['presented']), bench=e['tenant'].split('_')[0], scores=dict(zip(e['ranked'],e['scores'])))
                elif b'"event":"model_reply"' in h:
                    e=json.loads(line)
                    if e['turn']==1 and e['http_status']==200:
                        tasks[e['task_id']]['ready']=e['mono_ns']
    trie={}; sequences={}
    for p in directory.glob('engine-w*-*.jsonl'):
        with p.open('rb') as f:
            for line in f:
                if b'"event":"suffix_start"' not in line[:200] or b'-turn1-' not in line[:400]:continue
                e=json.loads(line); tid=TURN.search(e['engine_id']).group(1)
                tokens=e['prompt_tokens']
                # Qwen3 chat template ends with the live user and assistant-generation header.
                boundary=next(i for i in range(len(tokens)-3,0,-1) if tokens[i:i+3]==[151644,872,198])
                system_end=tokens.index(151645)
                key=(tuple(tokens[:system_end+1]),tasks[tid]['group'])
                blocks=[]; parent=0
                for off in range(0,boundary-BLOCK_TOKENS+1,BLOCK_TOKENS):
                    chunk=(parent,tuple(tokens[off:off+BLOCK_TOKENS]))
                    parent=trie.setdefault(chunk,len(trie)+1);blocks.append(parent)
                blocks=tuple(blocks)
                if key in sequences: assert sequences[key]==blocks
                sequences[key]=blocks
                tasks[tid]['key']=key
                tasks[tid]['digest']=hashlib.sha256(array('I',tokens[:len(blocks)*BLOCK_TOKENS]).tobytes()).hexdigest()
    assert len(tasks)==1000 and all('key' in t and 'ready' in t for t in tasks.values())
    return tasks,sequences


def replay(tasks, seq, fraction, delta, neighbors=None):
    # Offline: cap only the retained demo pool. Active KV, timing feedback and incidental LRU hits are unmodeled.
    cap=int(BUDGET_TOKENS*fraction)//BLOCK_TOKENS
    pools=[{} for _ in range(4)]; demand=[Counter() for _ in range(4)]
    events=sorted((t[field],kind,tid) for tid,t in tasks.items() for field,kind in
                  [('at','ask'),('ready','ready')] if field in t)
    served={}; out=[Counter(),Counter()]
    prior=[defaultdict(set) for _ in range(4)]
    def victims(pool,counts,key):
        resident=set().union(*(seq[k] for k in pool),seq[key])
        if len(resident)<=cap:return []
        remove=[]
        for k in sorted(pool,key=lambda k:(counts[k],pool[k])):
            if counts[k]>=counts[key]:break
            remove.append(k)
            if len(set().union(seq[key],*(seq[x] for x in pool if x not in remove)))<=cap:return remove
        return None
    for stamp,kind,tid in events:
        t=tasks[tid]; w=t['worker']; pool=pools[w]; counts=demand[w]; key=t['key']
        if kind=='ready':
            if served.get(tid)!=key or key in pool:continue
            evict=victims(pool,counts,key)
            if evict is not None:
                for old in evict:del pool[old]
                pool[key]=stamp
            continue
        result=out[int(t['position']>=500)];result['tasks']+=1
        prior[w][key].add(t["position"])
        counts[key]+=1;served[tid]=key
        if key in pool:
            result['exact']+=1;pool[key]=stamp;continue
        if delta is None or victims(pool,counts,key) is not None:continue
        scores=t['scores']; group=set(key[1]); candidates=[]
        for alt in pool:
            if alt[0]!=key[0]:continue
            keep=group.intersection(alt[1])
            if len(keep)!=2:continue
            if neighbors is not None and not neighbors[t["position"]].intersection(prior[w][alt]):
                continue
            lost,=group-keep;replacement,=set(alt[1])-keep
            gap=(scores[lost]-scores[replacement])/3
            if gap<=delta:candidates.append((gap,alt))
        if candidates:
            gap,best=min(candidates)
            served[tid]=best;pool[best]=stamp;result['substituted']+=1
            result['sum_gap']+=gap
    return [dict(c) for c in out]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('output',type=Path)
    p.add_argument("--neighbors",type=Path,help="Historical incoming-question cosine ≥0.65 neighbors by stream index")
    p.add_argument("--manifest",type=Path,help="Export token layout only, without frequencies or outcomes")
    args=p.parse_args()
    neighbors=None
    if args.neighbors:
        with gzip.open(args.neighbors,"rt") as f: neighbors=list(map(set,json.load(f)))
    tasks,seq=read_tasks(args.run)
    if args.manifest:
        layouts={}
        for task in tasks.values():
            key='|'.join((task['bench'],*task['group']))
            value={'blocks':seq[task['key']],'digest':task['digest']}
            assert key not in layouts or layouts[key]==value
            layouts[key]=value
        args.manifest.write_text(json.dumps({'block_tokens':BLOCK_TOKENS,'layouts':layouts},separators=(',',':')))
    results=[]
    for frac in (.10,.20,.30):
        for gap in (None,0,.005,.01,.02,.04):
            first,second=replay(tasks,seq,frac,gap)
            results.append(dict(fraction=frac,gap=gap,first500=first,last500=second))
            if neighbors is not None and gap in (.01,.02,.04):
                first,second=replay(tasks,seq,frac,gap,neighbors)
                results.append(dict(fraction=frac,gap=gap,anchor_cosine=.65,first500=first,last500=second))
    args.output.write_text(json.dumps(results,indent=2))
