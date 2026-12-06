"""Write comparison tables and a report from the pilot trace reduction."""
import csv
import html
import json
import math
from pathlib import Path
import sys

from plot_pilot import metrics, pooled_gpu, NAMES, LABELS


def write_csv(path,rows):
    rows=list(rows)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
        for r in rows:
            writer.writerow({k:("" if isinstance(v,float) and not math.isfinite(v) else v) for k,v in r.items()})


def flatten(w):
    result=dict(n=w["n"],n_correct=w["correct"],n_answered=w["answered"],n_timely=w["timely"])
    result.update(metrics(w))
    result.pop("share")
    result.update({k:v for k,v in w.items() if k.endswith(("_p50","_p95"))})
    if "cos" in w:
        result.update(within_cos=w["cos"]["within"],between_cos=w["cos"]["across"],template_worker_nmi=w["nmi"])
    result.update({"count_"+k:v for k,v in w["counts"].items()})
    return result


def main(out):
    data=json.loads((out/"comparison.json").read_text());a,b=[data["arms"][n] for n in NAMES]
    if b["settings"]["run_id"] != "34225742a75448eabe7944c8186d1cdf":
        raise ValueError("The written findings describe the November 29 W3 pilot.")
    tables=out/"tables";tables.mkdir(exist_ok=True)
    write_csv(tables/"100-question-cohorts.csv",(dict(arm=n,first=i*100+1,last=(i+1)*100,**flatten(w))
        for n in NAMES for i,w in enumerate(data["arms"][n]["windows"])))
    write_csv(tables/"worker-cohorts.csv",(dict(arm=n,worker=j,first=i*100+1,last=(i+1)*100,**flatten(v))
        for n in NAMES for i,w in enumerate(data["arms"][n]["windows"]) for j,v in enumerate(w["workers"])))
    write_csv(tables/"gpu-30s.csv",(dict(arm=n,start_s=30*r["bin"],**r) for n in NAMES for r in data["arms"][n]["gpu"]))
    write_csv(tables/"post-warmup.csv",(dict(arm=n,**flatten(data["arms"][n]["total"])) for n in NAMES))
    write_csv(tables/"paired-questions.csv", (dict(question_number=i+1,qid=x["qid"],template=x["template"],database=x["db"],measured=x["measured"],
        **{n+"_"+k:r[k] for n,r in zip(NAMES,(x,y)) for k in ("worker","status","correct","reply","done","reason","prepare_ms")})
        for i,(x,y) in enumerate(zip(a["rows"],b["rows"]))))
    write_csv(tables/"paired-latency-cohorts.csv",(dict(first=i*100+1,last=(i+1)*100,n_both_answered=w["answers"],
        random_median_s=w["reply_p50"][0],semantic_median_s=w["reply_p50"][1],random_p95_s=w["reply_p95"][0],
        semantic_p95_s=w["reply_p95"][1],n_semantic_faster=w["wins"]) for i,w in enumerate(data["paired"]["windows"])))
    write_csv(tables/"template-by-worker.csv",(dict(arm=n,worker=j,template=t,questions=k,sample_question=data["arms"][n]["template_examples"][t])
        for n in NAMES for j,w in enumerate(data["arms"][n]["total"]["workers"]) for t,k in w["template_counts"].items()))
    write_csv(tables/"similarity-by-worker-pair.csv",(dict(arm=n,first=100*i+1,last=100*(i+1),worker_1=j,worker_2=k,mean_cosine=v)
        for n in NAMES for i,w in enumerate(data["arms"][n]["windows"]) for j,row in enumerate(w["cos"]["mean_cosine_by_worker_pair"])
        for k,v in enumerate(row) if k>=j))
    p=data["paired"]["total"];t=[a["total"],b["total"]];m=list(map(metrics,t));c=[w["counts"] for w in t]
    gpu=[pooled_gpu(arm["gpu"],"util") for arm in (a,b)]
    rows=[]
    def add(label,values,fmt):rows.append((label,*[fmt.format(v) for v in values]))
    add("Median time to final answer · paired",p["reply_p50"],"{:.2f} s")
    add("95th percentile time to final answer · paired",p["reply_p95"],"{:.2f} s")
    add("Answered within 60 seconds",[v["timely"] for v in t],"{}/946")
    add("Graded correct",[v["correct"] for v in t],"{}/946")
    add("Agent SQL result-cache hit rate",[v["sql"] for v in m],"{:.2f}%")
    add("Valid suffix draft tokens accepted",[v["suffix"] for v in m],"{:.2f}%")
    add("Prompt tokens served from prefix KV cache",[v["kv"] for v in m],"{:.2f}%")
    add("Mean compute utilization per GPU · entire workload",gpu,"{:.1f}%")
    add("Tool calls per input question",[v["tools"] for v in m],"{:.2f}")
    add("Median client preparation time",[w["prepare_ms_p50"] for w in t],"{:.1f} ms")
    add("Within-worker minus across-worker cosine",[w["cos"]["within"]-w["cos"]["across"] for w in t],"{:.4f}")
    sections=[
    ("Time to answer and correctness",
     "The median time from arrival to the final model reply dropped 37.9% on the 866 post-warmup questions both arms answered. The upper tail changed much less. Routing delivered 696 answers within a minute versus 601, counting all 946 post-warmup arrivals. The router alone got 44 questions correct and the baseline alone got 36. An exact paired McNemar test gives p = 0.43. A single run per arm offers little basis for an accuracy claim. Across all 1,000 arrivals, including warmup, 963 router tasks and 946 baseline tasks returned answers. The remaining outcomes include requests that reached the drain deadline."),
    ("SQL and context reuse",
     f"Completed-result hits rose from {m[0]['sql']:.1f}% to {m[1]['sql']:.1f}% of eligible agent SQL (158/827 versus 177/834). By the last 100 questions, the rates were 26.0% and 38.1%. Both rates fluctuated. SQL work sent to DuckDB by the agent fell from 921 to 885 executions after warmup. Among completed hits and coalesced lookups, the reused source had appeared in the task's latest catalog in 40/180 baseline cases and 91/204 routed cases. That overlap is observable. Whether the hint caused the model to issue that SQL is unknown. Live, still-running examples accounted for 851/10,446 and 930/10,494 displayed entries."),
    ("Suffix decoding and KV reuse",
     f"Draft acceptance rose from {m[0]['suffix']:.1f}% to {m[1]['suffix']:.1f}%. The router accepted 785,420 tokens from 1,244,476 valid drafts, compared with 770,483 from 1,281,089. The router led in each of the last five 100-question cohorts, although neither curve increased continuously. Both proposers produced a nonempty draft on about 97.5% of recorded non-padding opportunities. Prefix KV-cache reuse was {m[0]['kv']:.2f}% for the baseline and {m[1]['kv']:.2f}% for the router. KV hits provide little evidence for the median-latency improvement."),
    ("Specialization over time",
     "The router initialized its profiles after 32 questions. Its within-worker minus between-worker cosine gap was 0.044 for questions 101–200, 0.069 for 401–500 and 0.056 for 901–1,000. The baseline gaps were 0.004, −0.001 and −0.002. In the last cohort the routed workers were still serving distinguishable groups. The gap peaked around 0.095 and varied thereafter. Across post-warmup questions the template–worker association was 0.207 with routing and 0.069 with random assignment. Cohort NMI is sensitive to the number of templates and questions, so compare the two arms at the same cohort size."),
    ("What the workers learned to serve",
     "The routed workers developed recognizable workload mixes. Worker 0 received 25 instances of h06, a TPC-H discount-and-revenue question. Worker 2 received 21 of h12, a shipping-mode and order-priority question. Worker 3 received 29 instances of h07, a bilateral-trade revenue query, and 24 of h05, a country-level revenue query. Worker 1's most frequent templates were TPC-DS templates t50 and t79. The template-by-worker table includes an actual question for every observed template. These are differences in assignments and reusable state. The model weights were fixed."),
    ("Routing overhead and workload balance",
     "After warmup 671 of 946 assignments went to the first-ranked worker. The router logged 274 capacity spillovers and 16 integer fallbacks, some of which still selected the top-ranked worker. Median client preparation, including the CPU embedding both arms needed, rose from 28.0 to 34.5 ms. The 95th percentile rose from 161 to 368 ms. The semantic ranking calculation itself took a median of 0.070 ms. The baseline issued 8,110 model requests and 6,657 tool calls versus 7,743 and 6,337 with routing. The most-used tool in both arms was table description."),
    ("GPU use and efficiency",
     "From first arrival through draining, device utilization averaged 59.9% for the baseline and 62.1% with routing. The four baseline GPU means ranged from 57.7% to 61.8%, while the routed GPUs ranged from 47.4% to 74.1%. Balancing active task counts left differences in how much GPU work those tasks required. Mean device power was 227.1 versus 233.2 W and allocated memory was about 36.1 GiB per GPU in both arms. Both arms used one four-GPU node for roughly 25 minutes. This pilot demonstrates faster typical responses at the same offered load. It cannot establish greater maximum throughput, lower energy consumption, or how much of the gain each mechanism caused.")]
    idx=json.loads((out/"figure-index.json").read_text())
    esc=html.escape
    summary_table="".join("<tr><td>"+esc(k)+"</td><td>"+esc(x)+"</td><td>"+esc(y)+"</td></tr>" for k,x,y in rows)
    articles="".join("<h3>"+esc(k)+"</h3><p>"+esc(text)+"</p>" for k,text in sections)
    groups="".join('<figure id="fig-'+i["slug"]+'"><img loading="lazy" src="figures/'+i["slug"]+'.svg" alt="'+esc(i["title"])+'"><figcaption>'+esc(i["caption"])+"</figcaption></figure>" for i in idx)
    nav="".join('<a href="#fig-'+i["slug"]+'">'+esc(i["title"])+"</a>" for i in idx)
    style="""*{box-sizing:border-box}body{background:#f7f8f6;color:#192d39;font:16px/1.55 system-ui,sans-serif;margin:0}main{max-width:1100px;margin:auto;padding:40px 24px}h1{font-size:clamp(32px,4.7vw,52px);line-height:1.03;letter-spacing:-.045em;margin:18px 0}h2{margin-top:48px;font-size:30px}h3{margin:26px 0 5px;font-size:19px}p{max-width:85ch;margin:8px 0}a{color:#125779}table{border-collapse:collapse;width:100%;margin:24px 0;background:white}th,td{text-align:right;padding:8px 12px;border-bottom:1px solid #d8dfe1}th:first-child,td:first-child{text-align:left}th{background:#203c4a;color:white}nav{display:flex;flex-wrap:wrap;gap:.4em 1em;margin:20px 0}figure{margin:22px 0;background:white;padding:8px;border:1px solid #dce1df}figure img{width:100%;height:auto;display:block}figcaption{padding:5px 14px 14px;font-size:14px;color:#425462}.lead{font-size:20px;max-width:71ch}.meta{color:#526773}"""
    doc='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>W3 baseline and semantic router</title><style>'+style+'</style><main><header><p class="meta">W3 pilot · Perlmutter · November 29, 2026</p><h1>Random baseline vs. semantic routing</h1><p class="lead">Routing cut median time to the final answer by 38%. The workers specialized, SQL and suffix reuse improved, and the accuracy difference remained small.</p></header><p><a href="comparative-figures.pdf">Download the figure book (PDF)</a> · <a href="tables/post-warmup.csv">Download the summary table</a></p><h2>Results</h2><p>The two arms saw the same 1,000 W3 questions at 60 arrivals per minute. Summary measures exclude the 54 questions arriving in the first minute, except GPU telemetry and values explicitly labeled otherwise.</p><table><thead><tr><th>Metric</th><th>Random baseline</th><th>Semantic router</th></tr></thead><tbody>'+summary_table+'</tbody></table>'+articles+'<h2>Reading the figures</h2><p>Workload plots use ten consecutive, non-overlapping groups of 100 questions, including cold start. Each question contributes its complete sequence of events to its arrival group. GPU plots use 30-second wall-clock bins from the first arrival through the final task outcome. GPU and worker numbers are local to each arm. Each comparison uses the same definition in both arms.</p><p>The final-reply clock includes assignment, queueing, tool use and model turns. It ends before the task’s correctness grading. Both runs still performed grading concurrently, so grading could contend with other tasks. SQL hit rates exclude bypassed lookups and count coalescing separately. Prefix KV rates pool cached prompt tokens across successful replies. Every recorded suffix-verification event joined to a task.</p><nav>'+nav+'</nav>'+groups+'</main></html>'
    (out/"report.html").write_text(doc,encoding="utf-8")
    print("wrote report,",len(idx),"figures and",len(list(tables.glob("*.csv"))),"tables")
if __name__=="__main__":main(Path(sys.argv[1]))
