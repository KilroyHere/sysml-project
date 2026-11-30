"""Build report tables and figures from the preformat trace reduction."""
import base64
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.graphics import renderSVG
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib.colors import HexColor


out=Path(sys.argv[1])
names=["original","preformat"]
tasks,lookup,area,sql,gpu=([pd.read_csv(out/(n+"_"+f+".csv")) for n in names] for f in ("tasks","lookups","areas","sql","gpu"))
a,b=[r.set_index("pos") for r in tasks]
assert a.qid.equals(b.qid) and a.measured.equals(b.measured)
measured=a.index[a.measured.eq(1)]
paired=measured[(a.loc[measured].status.eq("answered") & b.loc[measured].status.eq("answered")).values]
tables={}


def save(name,rows):
    df=pd.DataFrame(rows)
    df.to_csv(out/(name+".csv"),index=False)
    tables[name]=df
    return df


def cohort(tag,ix):
    both=ix[(a.loc[ix].status.eq("answered") & b.loc[ix].status.eq("answered")).values]
    d=b.loc[ix].correct-a.loc[ix].correct
    return dict(cohort=tag,n=len(ix),original_correct=a.loc[ix].correct.sum(),preformat_correct=b.loc[ix].correct.sum(),
                gained=(d==1).sum(),lost=(d==-1).sum(),both_answered=len(both),
                original_median_s=a.loc[both].reply_s.median(),preformat_median_s=b.loc[both].reply_s.median())


first=[x.drop_duplicates("pos").set_index("pos") for x in lookup]
common=first[0].index.intersection(first[1].index)
pool=first[0].loc[common].pool_hash==first[1].loc[common].pool_hash
resp=first[0].loc[common].response_hash==first[1].loc[common].response_hash
coh=[cohort("All tasks",a.index),cohort("After warmup",measured)]
for key,mask in [("Same first tool response",resp),("Different first tool response",~resp),
                 ("Same first candidate origins",pool),("Different first candidate origins",~pool)]:
    coh.append(cohort(key,common[mask]))
for db,d in b.loc[measured].groupby("db"):
    coh.append(cohort(db,d.index))
save("cohorts",coh)
windows=save("windows",[cohort(str(end),a.index[end-100:end]) for end in range(100,1001,100)])
ledger=[]
systems=[]
cost=[]
runtime=[]
for name,d,events,queries,calls,samples in zip(names,(a,b),area,sql,lookup,gpu):
    live=d.loc[measured]
    calls=calls[calls.pos.isin(measured)]
    q=queries[queries.pos.isin(measured)]
    e=events[events.pos.isin(measured)]
    z=events.pivot_table(index="pos",columns="area",values="s",aggfunc="sum",fill_value=0).reindex(paired,fill_value=0)
    z["worker assignment"]=d.loc[paired].route_s
    inside=z.filter(regex="^tool_").sum(axis=1)
    z["tool dispatch and return"]=d.loc[paired].caller_tool_s.fillna(0)-inside
    z["other before reply"]=d.loc[paired].reply_s-z.sum(axis=1)
    z["total to final reply"]=d.loc[paired].reply_s
    z["after reply to task end"]=d.loc[paired].done_s-d.loc[paired].reply_s
    save(name+"_paired_tasks",z.rename_axis("pos").reset_index())
    for col in z:
        v=z[col]
        ledger.append(dict(arm=name,component=col,mean_s=v.mean(),median_s=v.median(),p95_s=v.quantile(.95),sum_s=v.sum()))
    for typ,v in [("Catalog lookup (ms)",calls.lookup_ms),("Returned characters",calls.chars),
                  ("Eligible entries",calls.candidates),("Tool: cached_queries (ms)",1000*e[e.area=="tool_cached_queries"].s),
                  ("Model HTTP per reply (ms)",1000*e[e.area=="model_http"].s),
                  ("Router prepare (ms)",1000*live.route_s),("Active after assignment",live.live),
                  ("Arrival scheduling lag (ms)",1000*live.schedule_lag_s)]:
        runtime.append(dict(arm=name,measurement=typ,n=len(v),p50=v.median(),p95=v.quantile(.95),mean=v.mean(),total=v.sum()))
    for role,group in q.groupby("role"):
        runtime.append(dict(arm=name,measurement=role+" DB executions (s)",n=len(group),p50=group.s.median(),
                            p95=group.s.quantile(.95),mean=group.s.mean(),total=group.s.sum()))
    for key,group in calls.groupby(pd.cut(calls.candidates,[-1,9,24,49,100000]),observed=True):
        cost.append(dict(arm=name,candidate_count=str(key),n=len(group),p50_ms=group.lookup_ms.median(),
                         p95_ms=group.lookup_ms.quantile(.95)))
    systems.append(dict(arm=name,answered=live.status.eq("answered").sum(),timely=(live.status.eq("answered")&live.reply_s.le(60)).sum(),
        timeouts=live.grading_timeout.sum(),context_errors=live.status.eq("llm_error:context").sum(),turns=live.turns.sum(),
        tools=live.tools.sum(),sql_calls=live.sql_calls.sum(),exact_hits=live.exact_hits.sum(),
        output_tokens=live.output_tokens.sum(),prompt_tokens=live.prompt_tokens.sum(),
        cached_prompt_pct=100*live.cached_tokens.sum()/live.prompt_tokens.sum(),
        suffix_accept_pct=100*live.accepted.sum()/live.drafted.sum(),gpu_busy_pct=samples.util.mean(),
        gpu_watts=samples.power_w.mean(),sample_count=len(samples),live_workload_s=(d.start+d.done_s).max()-d.start.min()))
save("resource_summary",systems)
stages=save("paired_timing",ledger).pivot(index="component",columns="arm",values="mean_s")[names]
stages["s_saved_per_question"]=stages.original-stages.preformat
stages.to_csv(out/"time_saved_per_area.csv")
save("timing_distributions",runtime)
save("candidate_size",cost)
frozen=pd.concat(lookup,ignore_index=True)
save("response_replay",[dict(calls=len(v),median_fresh_us=v.fresh_us.median(),median_prepared_us=v.prepared_us.median(),
                median_saved_us=(v.fresh_us-v.prepared_us).median(),mean_saved_us=(v.fresh_us-v.prepared_us).mean(),
        cohort=tag) for tag,v in [("All responses",frozen),("10 displayed entries",frozen[frozen.slots==10])]])
save("after_assignment",[dict(arm=n,first_lookups=len(f),with_new_candidate=f.newly_reserved.gt(0).sum(),
    with_new_displayed=f.newly_reserved_selected.gt(0).sum()) for n,f in zip(names,first)])
save("first_lookup_agreement",[dict(common=len(common),same_pool=pool.sum(),same_response=resp.sum(),
    different_pool_neither_new=((~pool)&first[0].loc[common].newly_reserved.eq(0)&first[1].loc[common].newly_reserved.eq(0)).sum(),
    identical_initial_prompts=a.prompt_hash.eq(b.prompt_hash).sum(),identical_final_sql=a.pred_hash.eq(b.pred_hash).sum(),
    accuracy_flips_with_same_sql=((a.correct!=b.correct)&(a.pred_hash==b.pred_hash)).sum())])
save("server_time",[dict(arm=n,paired_tasks=len(paired),reported_turns=d.loc[paired].queue_ms_reported.sum(),
    queue_s=d.loc[paired].queue_ms.sum()/1000/len(paired),scheduled_to_first_token_s=d.loc[paired].prefill_ms.sum()/1000/len(paired),
    generation_s=d.loc[paired].decode_ms.sum()/1000/len(paired)) for n,d in zip(names,(a,b))])
for filename,title,cols,ceiling in [("reply","Median reply time (seconds)",["original_median_s","preformat_median_s"],None),
                                    ("accuracy","Correct out of 100 questions",["original_correct","preformat_correct"],None)]:
    fig=Drawing(610,245)
    fig.add(String(35,221,title,fontSize=15,fontName="Helvetica-Bold"))
    plot=LinePlot()
    plot.x,plot.y,plot.width,plot.height=42,41,530,151
    plot.data=[list(zip(range(100,1001,100),windows[k])) for k in cols]
    plot.xValueAxis.valueSteps=list(range(100,1001,100))
    plot.yValueAxis.valueMin=0
    for j,n in enumerate(names):
        color=HexColor(["#215688","#b55728"][j])
        plot.lines[j].strokeColor=color
        plot.lines[j].strokeWidth=2.5
        fig.add(String(50+j*200,201,n.capitalize(),fillColor=color))
    fig.add(plot)
    fig.add(String(165,10,"Ending arrival position in each 100-question window",fontSize=10))
    renderSVG.drawToFile(fig,str(out/(filename+".svg")))
for key in ["resource_summary","timing_distributions","response_replay","candidate_size","cohorts","windows"]:
    print(tables[key].round(3).to_string(index=False))
print(stages.round(5).to_string())
