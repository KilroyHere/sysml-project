from collections import Counter
from pathlib import Path
from statistics import mean,median
import json,sys,math
from summarize_run_metrics import summarize,records,quantile
base=Path('/pscratch/sd/s/sj945/w3-router/traces')
jobs={'control':'62477400-truncated-canonical-substitute','combined':'62554329-truncated-canonical-substitute'}
def analyze(name):
 d=base/name
 metrics=summarize(d)
 qs={};ends={};selected={};stats=Counter(); reasons=Counter(); errors=Counter()
 for e in records(d.glob('agents-*.jsonl'), ['arrival','task_end','sql_lookup','sql_end','fewshot_selection','experiment','tool_start']):
  k=e['event'];t=e.get('task_id')
  if k=='experiment':
   metrics['stream']=e['stream_sha256'];metrics['rate']=e['rate'];metrics['drain']=e['drain_s']
  elif k=='arrival': qs[t]=e['reference']['qid']
  elif k=='task_end':
   ends[t]=(e['status'],bool((e.get('outcome') or {}).get('correct')), (e['last_reply_ns']-e['arrival_ns'])/1e9 if e.get('last_reply_ns') else None)
  elif k=='fewshot_selection':
   selected[qs[t]]=e['selected'];a=e['admission'];stats['substitutions']+=a['desired']!=a['served']
  elif k=='sql_lookup' and e['role']=='agent_sql':
   stats[e['outcome']]+=1
   if e.get('matched_different_sql'):stats['different_sql_'+e['outcome']]+=1
   if e['outcome']=='bypass':reasons[e['bypass_reason']]+=1
   if name==jobs['combined']: assert e['key_policy']=='duckdb_ast_v1' and e['eligibility_policy']=='duckdb_snapshot_v2'
  elif k=='sql_end' and e.get('role')=='agent_sql' and e['error']:errors[e['error']]+=1
 metrics.update(lookups=dict(stats),bypass_reasons=dict(reasons))
 return metrics,{qs[t]:v for t,v in ends.items()},selected
summary={};data={};sels={}
for k,n in jobs.items():summary[k],data[k],sels[k]=analyze(n)
assert len(data['control'])==1000 and data['control'].keys()==data['combined'].keys()
assert sels['control']==sels['combined'] and summary['control']['stream']==summary['combined']['stream']
q=[qid for qid in data['control'] if all(v[qid][0]=='answered' for v in data.values())]
paired={'matched':len(q),'gained_correct':sum(y[1] and not data['control'][i][1] for i,y in data['combined'].items()),'lost_correct':sum(y[1] and not data['combined'][i][1] for i,y in data['control'].items())}
for k in jobs:
 l=sorted(data[k][i][2] for i in q)
 paired[k]=dict(mean=mean(l),median=median(l),p90=quantile(l,.90),p95=quantile(l,.95),p99=quantile(l,.99))
print(json.dumps(dict(arms=summary,paired=paired),indent=2))
