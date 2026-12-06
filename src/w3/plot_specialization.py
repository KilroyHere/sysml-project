"""Plot paired few-shot router traces. Run with a directory containing selected.jsonl.gz."""
import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

out = Path(sys.argv[1])
with gzip.open(out / "selected.jsonl.gz", "rt") as f:
    events = [json.loads(line) for line in f]
arms = ["similarity", "canonical"]
names = ["Similarity order", "Canonical order"]
colors = ["#166b86", "#db782d", "#25845c", "#7858ab"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
data, summaries, counts = {}, {}, {}
windows, combinations, assignments = [], [], []
for arm in arms:
    ev = [e for e in events if e["arm"] == arm]
    history = sorted((e for e in ev if e["event"] != "fewshot_selection"), key=lambda e: e["mono_ns"])
    sel = {e["task_id"]: e for e in ev if e["event"] == "fewshot_selection"}
    routes = [e for e in history if e["event"] == "assignment"]
    assert len(routes) == len(sel) == len({e["task_id"] for e in routes}) == 1000
    t = np.array([(e["mono_ns"]-history[0]["mono_ns"])/6e10 for e in history])
    active = np.array([e["active_after"] for e in history])
    added = np.zeros_like(active)
    for i,e in enumerate(history):
        if e["event"] == "assignment":
            added[i,e["worker"]] = 1
    cum = added.cumsum(axis=0)
    groups = defaultdict(Counter)
    examples = np.zeros((20,4),int)
    rows = []
    for e in routes:
        x = sel[e["task_id"]]
        w = e["worker"]
        assert w == x["worker"]
        ids = sorted(int(v.split("-")[-1]) for v in x["combination"])
        assert len(set(ids)) == 5
        key = "-".join(f"{v:02d}" for v in ids)
        groups[key][w] += 1
        examples[ids,w] += 1
        rows.append((key,x["template_id"],w))
        assignments.append([arm,e["route"],x["qid"],w,key,x["template_id"],x["tenant"],e["phase"]])
    counts[arm] = groups
    vectors = np.stack([e["embedding"] for e in routes])
    vectors /= np.linalg.norm(vectors,axis=1,keepdims=True)
    for start in range(0,1000,100):
        workers = np.array([r["worker"] for r in routes[start:start+100]])
        v = vectors[start:start+100]; left,right=np.triu_indices(len(v),1)
        cos=(v@v.T)[left,right]; same=workers[left]==workers[right]
        spec=[r for r in routes[start:start+100] if r["phase"]=="specialized"]
        top=sum(r["worker"]==r["ranked"][0] for r in spec)/len(spec) if spec else np.nan
        windows.append([arm,start+100,cos[same].mean(),cos[~same].mean(),top])
    def heldout(col):
        train=defaultdict(Counter); baseline=Counter(w for _,_,w in rows[:500])
        pick=lambda c:max(range(4),key=lambda w:(c[w],baseline[w],-w))
        for r in rows[:500]:
            train[r[col]][r[2]]+=1
        return {"accuracy":sum(pick(train.get(r[col],baseline))==r[2] for r in rows[500:])/500,
                "seen":sum(r[col] in train for r in rows[500:])/500}
    common = Counter({k:sum(c.values()) for k,c in groups.items()})
    baseline = Counter(r[2] for r in rows[:500]).most_common(1)[0][0]
    summaries[arm] = dict(totals=cum[-1].tolist(),peak=active.max(axis=0).tolist(),last_active=active[-1].tolist(),
                          combinations=len(groups),top10=sum(v for _,v in common.most_common(10)),
                          singletons=sum(v==1 for v in common.values()),combination=heldout(0),template=heldout(1),
                          baseline=sum(r[2]==baseline for r in rows[500:])/500)
    for k,n in common.most_common():
        a=[groups[k][w] for w in range(4)]
        combinations.append([arm,k,n,*a,*[v/n for v in a]])
    data[arm]=(t,active,cum,common,examples)
def table(name,header,rows):
    with (out/name).open("w",newline="") as f:
        writer=csv.writer(f); writer.writerow(header);writer.writerows(rows)
table("combination_counts.csv",["order","example_set","tasks",*[f"agent_{i}_count" for i in range(4)],*[f"agent_{i}_fraction" for i in range(4)]],combinations)
table("assignments.csv",["order","route","qid","agent","example_set","template","database","phase"],assignments)
table("windows.csv",["order","through_assignment","within_cosine","between_cosine","first_choice_share"],windows)
table("load_history.csv",["order","minutes",*[f"agent_{i}_active" for i in range(4)],*[f"agent_{i}_cumulative" for i in range(4)]],
      ([arm,t,*a,*c] for arm in arms for t,a,c in zip(*data[arm][:3])))
(out/"summary.json").write_text(json.dumps(summaries,indent=2))
pdf=PdfPages(out/"specialization.pdf")
def save(fig,name,title):
    fig.suptitle(title,fontsize=17,fontweight="bold")
    fig.savefig(out/(name+".png"),dpi=155,bbox_inches="tight")
    pdf.savefig(fig,bbox_inches="tight");plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True,sharey="row",layout="constrained")
for i,arm in enumerate(arms):
    t,active,cum,_,_=data[arm]
    for j,y in enumerate((cum,active)):
        ax=axes[j,i]
        for w in range(4):
            ax.step(t,y[:,w],where="post",color=colors[w],lw=1.5,label=f"Agent {w}")
        ax.grid(axis="y",alpha=.2)
    axes[0,i].set_title(names[i]);axes[1,i].set_xlabel("Minutes since first assignment")
axes[0,0].legend(ncol=2); axes[0,0].set_ylabel("Cumulative tasks assigned");axes[1,0].set_ylabel("Concurrent router reservations")
save(fig,"load","Agent load over time")
common=data[arms[0]][3]
assert common==data[arms[1]][3]
rank=sorted(common,key=lambda k:(-common[k],k))
fig,ax=plt.subplots(1,2,figsize=(12,5.7),layout="constrained")
top=rank[:15][::-1]
ax[0].barh(top,[common[k] for k in top],color=colors[0]);ax[0].set_xlabel("Tasks per run");ax[0].set_title("15 most frequent sets");ax[0].tick_params(axis="y",labelsize=8)
freq=[common[k] for k in rank]
ax[1].plot(range(1,len(freq)+1),np.cumsum(freq)/10,color=colors[2]);ax[1].set(xlabel="Number of sets, most frequent first",ylabel="Cumulative share of tasks (%)",ylim=(0,102),title=f"Coverage across all {len(rank)} sets");ax[1].grid(alpha=.2)
save(fig,"frequency","Frequency of unordered five-example sets")
def heat(name,title,labels,ms,row_label):
    fig,axes=plt.subplots(1,2,figsize=(11,max(6,len(labels)*.32)),layout="constrained")
    for i,(ax,m) in enumerate(zip(axes,ms)):
        n=m.sum(axis=1,keepdims=True); a=np.divide(100*m,n,out=np.full(m.shape,np.nan),where=n>0)
        ax.imshow(a,vmin=0,vmax=100,cmap="Blues",aspect="auto")
        ax.set(xticks=range(4),xticklabels=[f"A{w}" for w in range(4)],yticks=range(len(labels)),yticklabels=labels,title=names[i],ylabel=row_label if i==0 else "")
        for (r,c),v in np.ndenumerate(a):
            ax.text(c,r,f"{v:.0f}%" if np.isfinite(v) else "—",ha="center",va="center",fontsize=8,color="white" if v>52 else "#152536")
    save(fig,name,title)
keys=rank[:20]
heat("combination_agents","Where each of the 20 most frequent sets was routed",[f"{k}  (n={common[k]})" for k in keys],
     [np.array([[counts[arm][k][w] for w in range(4)] for k in keys]) for arm in arms],"Example IDs and support per run")
heat("example_agents","Where each individual example appeared",[f"{i:02d}  (n={data[arms[0]][4][i].sum()})" for i in range(20)],
     [data[a][4] for a in arms],"Example ID and support per run")
fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout="constrained",sharey=True)
for i,arm in enumerate(arms):
    a=np.array([r[1:] for r in windows if r[0]==arm])
    for col,label,c in [(1,"Same agent",colors[0]),(2,"Different agents",colors[1])]:
        axes[i].plot(a[:,0],a[:,col],marker="o",label=label,color=c)
    axes[i].set(title=names[i],xlabel="End of 100-assignment window");axes[i].grid(alpha=.2)
axes[0].set_ylabel("Mean pairwise question cosine similarity");axes[0].legend()
save(fig,"cosine","Do agents receive semantically different questions?")
pdf.close()
print(json.dumps(summaries))
print("WINDOWS",windows[0],windows[9],windows[10],windows[-1])
