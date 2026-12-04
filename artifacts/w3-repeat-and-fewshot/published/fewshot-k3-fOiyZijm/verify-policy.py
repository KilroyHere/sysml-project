from pathlib import Path
from collections import Counter
import sys,json
d,mode=Path(sys.argv[1]),sys.argv[2];sel={};ends={};hits={};admissions=0
for f in d.glob('agents-*.jsonl'):
 for l in f.open('rb'):
  if b'"event":"fewshot_selection"' in l[:180]:
   e=json.loads(l);s=e['admission'];k=e['task_id'];assert k not in sel
   sel[k]=s;assert s['gap']<=.02
   if s['desired']!=s['served']:assert mode=='substitute' and s['protected']
  elif b'"event":"task_end"' in l[:180]:
   e=json.loads(l);ends[e['task_id']]=e['status']
  elif b'"event":"model_reply"' in l[:180]:
   e=json.loads(l)
   if e['turn']==1 and e['http_status']==200:hits[e['task_id']]=json.loads(e['body'])['usage']['prompt_tokens_details']['cached_tokens']
for f in d.glob('engine-*.jsonl'):
 for l in f.open('rb'):
  if b'"event":"demo_admission"' in l[:180]:
   e=json.loads(l);assert e['pinned']<=e['budget'];admissions+=1
assert admissions and len(ends)==len(sel)==1000 and set(sel)==set(ends)
protected=[k for k,v in sel.items() if v['protected'] and k in hits]
assert protected
subs=[k for k,v in sel.items() if v['desired']!=v['served']]
full=sum(hits[k]>=16*sel[k]['blocks'] for k in protected)
assert full==len(protected),(full,len(protected))
if mode=='substitute':assert subs
print(dict(mode=mode,admissions=admissions,protected=len(protected),protected_full_hits=full,
           substitutions=len(subs),statuses=dict(Counter(ends.values()))),flush=True)
