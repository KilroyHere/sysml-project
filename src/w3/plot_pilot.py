"""Render baseline-versus-router figures from compact Perlmutter CPU reductions."""
import argparse
import html
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

NAMES=("random","semantic")
LABELS=("Random baseline","Semantic router")
COLORS=("#21689b","#bb531b")
MARKS=("o","D")
X=np.arange(100,1001,100)


def div(a,b):
    return a/b if b else float("nan")


def metrics(w):
    c=w["counts"]; g=lambda k:c.get(k,0); n=w["n"]
    eligible=sum(g("agent_sql_"+s) for s in ("hit","miss","coalesced"))
    meta=sum(g("tool_internal_"+s) for s in ("hit","miss","coalesced"))
    return dict(correct=100*div(w["correct"],n), answered=100*div(w["answered"],n),
                timely=100*div(w["timely"],n), sql=100*div(g("agent_sql_hit"),eligible),
                coal=100*div(g("agent_sql_coalesced"),eligible), meta=100*div(g("tool_internal_hit"),meta),
                sql_exec=div(g("db_exec_agent_sql"),n), kv=100*div(g("kv_cached"),g("kv_prompt")),
                prompt=div(g("kv_prompt"),n), fresh=div(g("kv_prompt")-g("kv_cached"),n),
                output=div(g("outputs"),n), suffix=100*div(g("accepted"),g("drafts")),
                offered=100*div(g("nonempty"),g("opportunities")), accepted=div(g("accepted"),n),
                draft=div(g("drafts"),n), candidates=div(g("candidates"),g("catalog_calls")),
                shown=div(g("shown"),g("catalog_calls")), retrieved=div(g("retrieval_ns")/1e6,g("catalog_calls")),
                reuse_shown=100*div(g("reuse_shown"),g("reuse")),
                live_examples=100*div(g("shown_RUNNING"),g("shown")),
                calls=div(g("catalog_calls"),n),turns=div(g("turns"),n),tools=div(g("tools"),n),
                execute=div(g("tool_execute_sql"),n),describe=div(g("tool_describe_table"),n),
                eligible=eligible,share=100*div(n,100),done=w["done_p50"])


def pooled_gpu(records,key):
    return float(np.average([r[key] for r in records],weights=[r["n"] for r in records]))


def lines(ax,ys,title,ylabel,x=X,marks=True,minor=False):
    for i,y in enumerate(ys):
        ax.plot(x[i] if isinstance(x,tuple) else x,y,color=COLORS[i],lw=1.9,
                linestyle=("-","--")[i],marker=MARKS[i] if marks else None,markersize=3.8)
    ax.set_title(title,loc="left",fontsize=12,weight="semibold",pad=6)
    ax.set_ylabel(ylabel,fontsize=9)
    if not isinstance(x,tuple):
        ax.set_xticks([100,300,500,700,900,1000]);ax.tick_params(axis="x",labelsize=8)
    ax.grid(axis="y",color="#dce3e7",lw=.7);ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["bottom","left"]].set_color("#ccd5d9")
    if minor:ax.set_xlabel("Elapsed minutes",fontsize=9)


def figure(title,subtitle,notes,*,shape=(2,2),legend=True):
    fig,axs=plt.subplots(*shape,figsize=(11.6,7.9),squeeze=False)
    fig.subplots_adjust(top=.795,bottom=.145,left=.085,right=.965,hspace=.57,wspace=.28)
    fig.text(.065,.95,title,fontsize=21,weight="semibold",ha="left",va="center",color="#172e3b")
    fig.text(.065,.9,subtitle,fontsize=10,ha="left",va="center",color="#425361")
    if legend:
        handles=[Line2D([],[],color=color,marker=mark,ls=ls,lw=2,ms=5)
                 for color,mark,ls in zip(COLORS,MARKS,("-","--"))]
        fig.legend(handles,LABELS,loc="center left",bbox_to_anchor=(.06,.851),ncol=2,frameon=False,fontsize=10)
    fig.text(.065,.04,notes,fontsize=9,color="#425361",va="center",linespacing=1.45)
    return fig,axs.ravel()


def draw(data,out):
    arms=data["arms"];pair=data["paired"]; figs=out/"figures";figs.mkdir(exist_ok=True)
    index=[]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.labelcolor":"#354855",
                         "xtick.color":"#43535c","ytick.color":"#43535c","axes.unicode_minus":True,
                         "pdf.fonttype":42,"svg.fonttype":"none"})
    ws=[arms[name]["windows"] for name in NAMES]
    vals=[[metrics(w) for w in windows] for windows in ws]
    totals=[metrics(arms[n]["total"]) for n in NAMES]
    def seq(key):return [[w[key] for w in part] for part in vals]
    def raw(key):return [[w[key] for w in part] for part in ws]
    pdf=PdfPages(out/"comparative-figures.pdf")
    def save(fig,slug,title,caption):
        fig.savefig(figs/(slug+".svg"));pdf.savefig(fig);plt.close(fig)
        index.append(dict(slug=slug,title=title,caption=caption))
    def panel(slug,title,subtitle,items,notes,caption):
        fig,ax=figure(title,subtitle,notes)
        for axis,(series,t,unit) in zip(ax,items):lines(axis,series,t,unit)
        save(fig,slug,title,caption)
    group="Each point covers the preceding 100 input questions. The horizontal axis is the final question number in the group."
    pairseq=lambda k:[[w[k][j] for w in pair["windows"]] for j in range(2)]
    panel("01-answers","Final answers and accuracy",group,[
        (pairseq("reply_p50"),"Median time to final model reply","Seconds"),
        (pairseq("reply_p95"),"95th percentile of final-reply time","Seconds"),
        (seq("timely"),"Final answer returned within 60 seconds","% of all questions"),
        (seq("correct"),"Execution accuracy","% of all questions")],
        "Latency uses questions answered by both arms in each cohort and ends at the final model reply.\nAccuracy and the 60-second metric include every question in the cohort. The first group includes warmup.",
        "The median and tail use paired answered tasks. Deadline success and correctness include failures and cancellations.")
    panel("02-sql-cache","SQL result caching",group,[
        (seq("sql"),"Completed-result hit rate","% of eligible agent SQL"),
        (seq("coal"),"In-flight query sharing","% of eligible agent SQL"),
        (seq("meta"),"Completed-result hits on internal SQL","% of eligible internal SQL"),
        (seq("sql_exec"),"Agent SQL sent to DuckDB","Executions / question")],
        "Eligible requests include hits, misses and coalesced queries. Database executions include misses and bypasses.\nInternal SQL includes work generated by tools such as table inspection. Grading SQL is excluded from these panels.",
        "A completed cache hit and an in-flight coalescing event count separately. The execution panel includes uncached and bypassed agent SQL.")
    panel("03-suffix","Suffix decoding",group,[
        (seq("suffix"),"Draft-token acceptance","% of valid verified drafts"),
        (seq("offered"),"Decode opportunities with a draft","% of non-padding opportunities"),
        (seq("draft"),"Valid draft tokens verified","Tokens / question"),
        (seq("accepted"),"Draft tokens accepted","Tokens / question")],
        "Counts are joined to questions through the model request ID and worker. Acceptance pools tokens across workers.\nProposal coverage counts nonempty draft lists when the suffix proposer was invoked for a real request.",
        "Coverage measures how often the proposer had a draft. Acceptance measures how often valid, verified draft tokens were retained.")
    panel("04-kv","Prefix KV-cache reuse",group,[
        (seq("kv"),"Cached fraction of prompt tokens","% of prompt tokens"),
        (seq("fresh"),"Uncached prompt tokens","Tokens / question"),
        (seq("prompt"),"Total prompt tokens processed or reused","Tokens / question"),
        (seq("output"),"Output tokens returned","Tokens / question")],
        "Token usage comes from successful model replies. A question can span multiple model turns.\nThe cached fraction pools cached and prompt token counts across those turns.",
        "Each arm kept an independent prefix KV cache on each GPU. Repeated input tokens across successive turns contribute to the denominator.")
    panel("05-context","Context-aware SQL retrieval",group,[
        (seq("candidates"),"Available SQL examples","Candidates / lookup"),
        (seq("shown"),"SQL examples shown","Examples / lookup"),
        (seq("live_examples"),"Examples still executing when shown","% of shown examples"),
        (seq("reuse_shown"),"Reused results present in latest catalog","% of agent SQL reuse events")],
        "The catalog returns up to ten examples. Reuse includes completed hits and in-flight joins.\nA source match establishes that the latest catalog contained that SQL result. It does not establish why the model chose it.",
        "The final panel links each reused source to the most recent catalog seen by the same task. Small denominators can make this rate volatile.")
    panel("06-tools","Model turns and agent tool calls",group,[
        (seq("turns"),"Model requests","Requests / question"),
        (seq("tools"),"All agent tool calls","Calls / question"),
        (seq("describe"),"Table descriptions requested","Calls / question"),
        (seq("execute"),"SQL execution tool calls","Calls / question")],
        "The model can issue several tools in one turn. All tool names count in the total, including cache lookup and schema exploration.\nDB work performed by the grader is excluded.",
        "The totals include tasks that failed. One tool request can issue multiple underlying SQL lookups.")
    panel("07-specialization","How the four workers specialize",group,[
        ([[w["cos"]["within"] for w in part] for part in ws],"Within-worker question similarity","Mean cosine"),
        ([[w["cos"]["across"] for w in part] for part in ws],"Between-worker question similarity","Mean cosine"),
        ([[w["cos"]["within"]-w["cos"]["across"] for w in part] for part in ws],"Within-worker minus between-worker","Cosine difference"),
        (raw("nmi"),"Template and worker association","Normalized mutual information")],
        "Means include all distinct question pairs in each category, weighted by pair count. NMI ranges from 0 to 1.\nThese curves use actual assigned questions, including capacity spillovers. Each point is a new cohort.",
        "A larger within-minus-between gap indicates stronger separation of the questions actually served. NMI measures how predictive the worker assignment is of the W3 template.")
    panel("08-routing","Routing and load balance",group,[
        (raw("prepare_ms_p50"),"Arrival to assignment and embedding, median","Milliseconds"),
        (raw("prepare_ms_p95"),"Arrival to assignment and embedding, p95","Milliseconds"),
        (raw("live_p50"),"Active model tasks at assignment, median","Tasks across four workers"),
        ([[100*w["load_share_p50"] for w in part] for part in ws],"Busiest worker share at assignment, median","% of all active tasks")],
        "Client preparation includes the embedding used for the SQL catalog in both arms. Active load is sampled after reservation.\nA worker is released when its task gets a terminal model reply or is cleaned up.",
        "Preparation time compares the dispatch path the client actually waits for in each arm, including the baseline catalog embedding.")
    panel("09-dispatch","Assignment decisions and retrieval overhead",group,[
        (raw("decision_ms_p50"),"Policy decision time, median","Milliseconds"),
        (raw("decision_ms_p95"),"Policy decision time, p95","Milliseconds"),
        (seq("retrieved"),"Catalog retrieval time","Mean ms / lookup"),
        (seq("calls"),"Catalog tool use","Lookups / question")],
        "Semantic decision time includes CPU encoding inside the router. Random decision time covers only the random assignment.\nSee the preceding figure for full client-side preparation in both arms.",
        "The random arm encodes the question after assignment for SQL retrieval. Only the client preparation plots include that work in both arms.")
    gpu=[arms[k]["gpu"] for k in NAMES]
    fig,ax=figure("GPU utilization and power","30-second samples aggregated over the four GPUs, aligned at the first task arrival.",
                  "Utilization and power are sample-weighted device means. VRAM is allocated device memory.\nThe final bins include draining outstanding tasks. Startup before the first arrival is excluded.")
    for axis,(key,title,unit) in zip(ax,[("util","GPU compute utilization","% busy"),("memory_activity","GPU memory activity","% busy"),
                               ("vram_gib","GPU memory in use","GiB / GPU"),("watts","Power draw","Watts / GPU")]):
        times=[]; series=[]
        for arm in gpu:
            bins=sorted({r["bin"] for r in arm});times.append([(i+.5)/2 for i in bins])
            series.append([pooled_gpu([r for r in arm if r["bin"]==i],key) for i in bins])
        lines(axis,series,title,unit,x=tuple(times),marks=False,minor=True)
    save(fig,"10-gpu","GPU utilization and power","A bin covers 30 seconds of wall time. Device power is GPU-only. It excludes CPU encoding, DuckDB, and other node power.")
    def worker_page(slug,title,key,unit,caption):
        fig,ax=figure(title,group,caption)
        for j,axis in enumerate(ax):
            lines(axis,[[metrics(w["workers"][j])[key] for w in arm] for arm in ws],"Worker "+str(j),unit)
        ymin=min(a.get_ylim()[0] for a in ax);ymax=max(a.get_ylim()[1] for a in ax)
        for axis in ax:axis.set_ylim(ymin,ymax)
        save(fig,slug,title,caption)
    worker_page("11-worker-assignments","Assignments by worker","share","% of cohort",
                "Worker labels follow the GPU process ID mapping within each arm. Both arms process the same 100 questions per cohort.")
    worker_page("12-worker-sql-cache","SQL cache hits by worker","sql","% of eligible agent SQL",
                "Each worker has a private SQL result cache. Sparse eligible SQL calls can produce large swings within a 100-question cohort.")
    worker_page("13-worker-suffix","Suffix acceptance by worker","suffix","% of valid verified drafts",
                "Each pair of lines compares the same worker index across the two arms. Per-worker rates pool draft tokens within each cohort.")
    worker_page("14-worker-kv","Prefix KV-cache hits by worker","kv","% of prompt tokens",
                "Prompt-token counts come from successful model replies recorded on the designated worker.")
    worker_page("15-worker-accuracy","Execution accuracy by worker","correct","% of assigned questions",
                "Workers serve different questions across the two policies. These lines describe their assigned workloads.")
    fig,ax=figure("GPU compute utilization by worker","Each panel compares one GPU index across the two runs, aligned at first task arrival.",
                  "Each point is the average of the device utilization samples in a 30-second bin.")
    for j,axis in enumerate(ax):
        rr=[[r for r in arm if r["worker"]==j] for arm in gpu]
        lines(axis,[[r["util"] for r in v] for v in rr],"Worker "+str(j),"% busy",
              x=tuple([[(r["bin"]+.5)/2 for r in v] for v in rr]),marks=False,minor=True);axis.set_ylim(-2,102)
    save(fig,"16-worker-gpu","GPU compute utilization by worker","Each bin starts at the same elapsed time relative to the first task in its own run.")
    fig,axs=plt.subplots(1,2,figsize=(11.6,7.9))
    fig.subplots_adjust(left=.15,bottom=.16,right=.83,top=.79,wspace=.23)
    fig.text(.075,.93,"Which queries went to each worker?",fontsize=21,weight="semibold",color="#172e3b")
    fig.text(.075,.87,"Distribution of the twelve most frequent post-warmup templates. Each row sums to 100% in each arm.",fontsize=10)
    top=sorted(arms["random"]["total"]["template_counts"],key=arms["random"]["total"]["template_counts"].get,reverse=True)[:12]
    mats=[]
    for name in NAMES:
        tot=arms[name]["total"];mats.append(np.array([[100*w["template_counts"].get(t,0)/tot["template_counts"][t] for w in tot["workers"]] for t in top]))
    for i,(axis,mat) in enumerate(zip(axs,mats)):
        im=axis.imshow(mat,cmap="Blues",vmin=0,vmax=100,aspect="auto")
        axis.set_xticks(range(4),["W0","W1","W2","W3"]);axis.set_yticks(range(len(top)),top)
        axis.set_title(LABELS[i],fontsize=14,weight="semibold",pad=9,color=COLORS[i])
        for row in range(len(top)):
            for col in range(4):
                axis.text(col,row,f"{mat[row,col]:.0f}",ha="center",va="center",color="white" if mat[row,col]>59 else "#132d40",fontsize=9)
    fig.colorbar(im,cax=fig.add_axes([.86,.2,.018,.52]),label="% of template's questions")
    fig.text(.075,.065,"Both panels share a color scale and the same template order. Worker numbers are local to each run.",fontsize=9)
    save(fig,"17-template-mix","Which queries went to each worker?","Percentages show where each template's questions were sent after warmup.")
    pdf.close()
    return index


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("directory",type=Path);args=p.parse_args()
    data=json.loads((args.directory/"comparison.json").read_text());idx=draw(data,args.directory)
    (args.directory/"figure-index.json").write_text(json.dumps(idx,indent=2))
