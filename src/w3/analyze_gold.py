"""Summarize the matched gold-seeding trace export from reduce_gold.py."""
import sys
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
from reportlab.graphics import renderSVG
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib.colors import HexColor


out = Path(sys.argv[1])
a, b = [pd.read_csv(out / (arm + "_tasks.csv")).set_index("pos") for arm in ("original","gold")]
l = pd.read_csv(out / "gold_lookups.csv").query("pos > 100")
s = pd.read_csv(out / "seed_fates.csv")
assert a.qid.equals(b.qid) and a.target_in_first100.equals(b.target_in_first100)
ix = b.index[b.index > 100]
both = a.status.eq("answered") & b.status.eq("answered")
delta = b.correct - a.correct


def summary(label, ids):
    x, y = a.loc[ids], b.loc[ids]
    ok = both.loc[ids]
    return dict(group=label,n=len(ids),original=int(x.correct.sum()),gold=int(y.correct.sum()),
                gain_pp=round(100*delta.loc[ids].mean(),2),wins=int((delta.loc[ids]==1).sum()),
                losses=int((delta.loc[ids]==-1).sum()),both_answered=int(ok.sum()),
                original_median_s=round(x.loc[ok,"reply_s"].median(),2),
                gold_median_s=round(y.loc[ok,"reply_s"].median(),2))


groups=[summary("All",b.index),summary("Seeding",b.index[:100]),summary("After seeding",ix)]
for label,mask in {
    "Target SQL present in original 100":b.target_in_first100.eq(1),
    "Target SQL absent from original 100":b.target_in_first100.eq(0),
    "Gold target SQL displayed":b.target_sql_shown.gt(0),
    "Gold shown, different target SQL only":b.gold_slots.gt(0)&b.target_sql_shown.eq(0),
    "Same-template gold shown":b.same_template_gold.gt(0),
    "Same-template gold, no exact target shown":b.same_template_gold.gt(0)&b.target_sql_shown.eq(0),
    "Graded SQL matched a displayed gold entry":b.final_matches_shown_gold.eq(1),
    "Gold shown, other templates only":b.gold_slots.gt(0)&b.same_template_gold.eq(0),
    "No gold shown":b.gold_slots.eq(0),
    "Exact gold hit":b.gold_hits.gt(0),"No exact gold hit":b.gold_hits.eq(0),
    "Same worker across runs":a.worker.eq(b.worker),"Different worker across runs":a.worker.ne(b.worker)
}.items():
    groups.append(summary(label,ix[mask.loc[ix]]))
for col in ["db","template"]:
    for name, rows in b.loc[ix].groupby(col):
        groups.append(summary(col+" "+str(name),rows.index))
cohorts=pd.DataFrame(groups)
cohorts.to_csv(out/"cohorts.csv",index=False)


def share(x,y):
    return round(100*x/y,2) if y else None


def retrieval(f):
    cg,ng=f.gold_candidates.sum(),(f.candidates-f.gold_candidates).sum()
    sg,ns=f.gold_slots.sum(),(f.slots-f.gold_slots).sum()
    return dict(calls=len(f),eligible_calls=int(f.gold_candidates.gt(0).sum()),
                exposed_calls=int(f.gold_slots.gt(0).sum()),gold_first=int(f.top_gold.sum()),
                nonempty=int(f.slots.gt(0).sum()),cand_gold=cg,cand_other=ng,shown_gold=sg,shown_other=ns,
                gold_share_candidates=share(cg,cg+ng),gold_share_shown=share(sg,sg+ns),
                gold_pick_pct=share(sg,cg),other_pick_pct=share(ns,ng))


windows=[]
for start in range(101,1001,100):
    end=start+99
    windows.append(dict(summary(str(end),range(start,end+1)),**retrieval(l[l.pos.between(start,end)])))
windows=pd.DataFrame(windows)
windows.to_csv(out/"time_windows.csv",index=False)
retr=pd.DataFrame([retrieval(l)])
retr.to_csv(out/"selection.csv",index=False)

suffix=[]
for arm,d in [("original",a.loc[ix]),("gold",b.loc[ix])]:
    for label, v in [("Accepted tokens",d.accepted),("Accepted fraction of output",d.accepted/d.output_tokens.replace(0,np.nan)),
                     ("Verification acceptance",d.accepted/d.drafted.replace(0,np.nan))]:
        buckets=pd.qcut(v,4,duplicates="drop")
        for bucket, rows in d.groupby(buckets,observed=True):
            suffix.append(dict(arm=arm,metric=label,quartile=str(bucket),n=len(rows),correct=rows.correct.sum(),
                               accuracy=share(rows.correct.sum(),len(rows)),median_output=rows.output_tokens.median(),
                               median_turns=rows.turns.median()))
suffix=pd.DataFrame(suffix)
suffix.to_csv(out/"suffix_quartiles.csv",index=False)
dshare=(b.accepted/b.output_tokens.replace(0,np.nan)-a.accepted/a.output_tokens.replace(0,np.nan)).loc[ix]
ds=pd.DataFrame([summary(str(k),v.index) for k,v in dshare.groupby(pd.qcut(dshare,4),observed=True)])
ds.to_csv(out/"paired_suffix_change.csv",index=False)
sysrows=[]
for arm,d in [("original",a.loc[ix]),("gold",b.loc[ix])]:
    sysrows.append(dict(arm=arm,answered=d.status.eq("answered").sum(),context_errors=d.status.eq("llm_error:context").sum(),
       timely=(d.status.eq("answered")&d.reply_s.le(60)).sum(),tools=d.tools.sum(),sql_calls=d.sql_calls.sum(),
       exact_hits=d.exact_hits.sum(),turns=d.turns.sum(),output=d.output_tokens.sum(),accepted=d.accepted.sum(),
       valid_drafts=d.drafted.sum(),accept_pct=share(d.accepted.sum(),d.drafted.sum()),
       accepted_output_pct=share(d.accepted.sum(),d.output_tokens.sum())))
system=pd.DataFrame(sysrows)
system.to_csv(out/"system.csv",index=False)
# Resample whole template clusters to retain within-template dependencies. This is a
# workload sensitivity estimate, conditional on the single run pair.
clusters=delta.loc[ix].groupby(b.loc[ix,"template"]).agg(["sum","size"]).to_numpy()
rng=np.random.default_rng(912)
sample=clusters[rng.integers(len(clusters),size=(10000,len(clusters)))].sum(axis=1)
ci=np.percentile(100*sample[:,0]/sample[:,1],[2.5,97.5])


def plot(filename,title,series,ceiling):
    chart=Drawing(600,260)
    chart.add(String(34,237,title,fontName="Helvetica-Bold",fontSize=15))
    lp=LinePlot()
    lp.x,lp.y,lp.width,lp.height=42,45,525,165
    lp.data=[list(zip(range(200,1001,100),map(float,v))) for _,v in series]
    lp.xValueAxis.valueSteps=list(range(200,1001,100))
    lp.yValueAxis.valueMin=0
    lp.yValueAxis.valueMax=ceiling
    lp.yValueAxis.visibleGrid=True
    lp.yValueAxis.gridStrokeColor=HexColor("#e1e5ea")
    for i,(name,_) in enumerate(series):
        color=HexColor(["#174b85","#ba532e"][i])
        lp.lines[i].strokeColor=color
        lp.lines[i].strokeWidth=2.5
        chart.add(String(50+i*240,219,name,fillColor=color,fontSize=10))
    chart.add(lp)
    chart.add(String(180,9,"Ending question number in each 100-question window",fontSize=10))
    renderSVG.drawToFile(chart,str(out/filename))


plot("accuracy.svg","Graded accuracy (%)",[("Original semantic router",windows.original),("Gold-seeded router",windows.gold)],
     max(40,10*np.ceil(max(windows.original.max(),windows.gold.max())/10)))
plot("retrieval.svg","Gold share (%)",[("Of eligible candidate appearances",windows.gold_share_candidates),
     ("Of displayed entries",windows.gold_share_shown)],100)
print(cohorts.iloc[:18].to_string(index=False))
print(windows.to_string(index=False))
print(retr.to_string(index=False))
print(system.to_string(index=False))
print(suffix.to_string(index=False))
print(ds.to_string(index=False))
print("Seeds shown at least once",s.shown.gt(0).sum(),"hit",s.exact_hits.gt(0).sum(),
      "eligible",s.eligible.gt(0).sum(),"median shown",s.shown.median(),"max",s.shown.max(),"top10 share",s.shown.nlargest(10).sum()/s.shown.sum())
print("Primary cluster interval",ci,"templates",len(clusters))
