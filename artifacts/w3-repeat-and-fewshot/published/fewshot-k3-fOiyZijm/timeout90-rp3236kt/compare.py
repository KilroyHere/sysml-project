from collections import Counter
from pathlib import Path
from statistics import mean,median
import json,sys,math
from summarize_run_metrics import summarize,records,quantile
base=Path('/pscratch/sd/s/sj945/w3-router/traces')
jobs={'control':'62554329-truncated-canonical-substitute','combined':'62560805-truncated-canonical-substitute'}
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
def sql_timing(d,is90):
    leaders={}; lookups=[]; durations={}; ends={}; stored=set(); counts=Counter(); bydb={}
    for e in records(d.glob("agents-*.jsonl"), ["experiment","sql_lookup","sql_end","cache_publish"]):
        kind=e["event"]
        if kind=="experiment" and is90:
            assert e["agent_sql_timeout_s"]==90 and e["grading_sql_timeout_s"]==60 and e["drain_s"] is None
        elif kind=="sql_lookup":
            if is90:
                assert e["timeout_s"]==(90 if e["role"]=="agent_sql" else 60)
            if e["role"]=="agent_sql":
                lookups.append((e["source"],e["outcome"]))
            if e["outcome"] in ("miss","bypass"):
                leaders[e["source"]]=(e["role"],Path(e["db"]).stem)
        elif kind=="cache_publish" and e["stored"]:
            stored.add(e["source"])
        elif kind=="sql_end":
            ends[e["source"]]=e["error"]
            durations[e["source"]]=e["runtime_s"]
    slow=set()
    for src,(role,db) in leaders.items():
        if src not in ends: continue
        counts[role+"_work_s"]+=durations[src]
        if role!="agent_sql":continue
        b=bydb.setdefault(db,Counter())
        b["executed"]+=1
        if ends[src]=="timeout": b["timeouts"]+=1
        if ends[src] is None and durations[src]>60:
            b["success_over_60s"]+=1
            if src in stored:slow.add(src)
    hits=Counter(src for src,o in lookups if o=="hit" and src in slow)
    joins=Counter(src for src,o in lookups if o=="coalesced" and src in slow)
    return dict(by_database=bydb,work_seconds=counts,successful_over_60s_stored=len(slow),
                distinct_over_60s_with_later_hit=len(hits),later_completed_hits=sum(hits.values()),
                joined_over_60s=sum(joins.values()))
for label,name in jobs.items():
    summary[label]["sql_timing"]=sql_timing(base/name,label=="combined")
print(json.dumps(dict(arms=summary,paired=paired),indent=2))
