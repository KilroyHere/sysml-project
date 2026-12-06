"""Render and package the finished W3 preformatting analysis."""
import base64
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

out=Path(sys.argv[1])


def table(name,columns=None):
    df=pd.read_csv(out/(name+".csv"))
    if columns:
        df=df[columns]
    return df.rename(columns=lambda s:s.replace("_"," ")).to_html(index=False,border=0,float_format=lambda x:f"{x:,.3f}")


def figure(name,alt):
    data=base64.b64encode((out/(name+".svg")).read_bytes()).decode()
    return f'<img alt="{alt}" src="data:image/svg+xml;base64,{data}">'


report = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>CPU preformatting in the W3 semantic router</title>
<style>body{{max-width:1000px;margin:3em auto;padding:0 1.2em;color:#173345;font:16px/1.55 system-ui}}h1,h2{{line-height:1.15}}h2{{margin-top:2em}}table{{border-collapse:collapse;font-size:.86em;display:block;overflow-x:auto}}td,th{{padding:.42em .7em;text-align:right;border-bottom:1px solid #cddce2}}td:first-child,th:first-child{{text-align:left}}img{{width:min(100%,700px)}}code{{overflow-wrap:anywhere}}@media print{{body{{margin:0}}img,table{{break-inside:avoid}}}}</style>
<h1>CPU preformatting in the W3 semantic router</h1>
<p>Moving JSON serialization to cache insertion and update saved approximately <b>73 microseconds per lookup</b> on identical responses. The live preformatted run also delivered substantially more replies within 60 seconds. Most of its end-to-end advantage occurred while tools and model requests were waiting. This single run pair supports the small formatting improvement directly. It leaves the source of the much larger load difference unresolved.</p>
<h2>Comparison and timing boundaries</h2>
<p>Original semantic router 62253159 and CPU preformatting 62262862 used the same ordered questions, databases, model, arrival and assignment seeds, four private worker caches and 60 arrivals per minute. The gold-seeded job is excluded. Each cache entry was serialized on creation or status change, before any requesting agent asked for it. Ranking still ran at lookup against the current pool with the agent's actual terms. The formatter prepared text in CPU memory. The catalog response entered the conversation only through the tool.</p>
<p>All 1,000 positions and question IDs matched. Both runs flushed all eight engine shards, and engine-request and suffix-verification joins had no unmatched events. Workload totals below use all 946 post-warmup arrivals unless stated otherwise. The paired time budget uses the 885 post-warmup questions both arms answered. The arrival-to-final-reply clock stops before grading. The median was 17.37s versus 9.26s and p95 was 200.46s versus 63.73s. Across all arrivals including warmup, the corresponding paired medians were 16.38s and 9.25s (938 questions).</p>
<h2>Where the time went</h2>
<p>The table gives mean seconds per matched question, including questions with zero calls in a category. Means permit an additive breakdown. Positive savings mean the preformatted run spent less time in that component. The after-reply row is separate from the total.</p>
{table("time_saved_per_area")}
<p>Of the 25.48 seconds less mean time to final reply, 18.30 seconds (72%) came from tool dispatch and return and 6.24 seconds (24%) from model HTTP calls. Dispatch and return is measured by subtracting elapsed time inside each tool from the caller's wall time around its thread submission. It includes waiting for an executor thread, resuming the event loop, and small wrapper costs. The trace does not time those three separately. Median cumulative dispatch and return was 3.20s versus 0.008s; p95 was 89.62s versus 2.68s. Worker preparation saved about 14ms per matched question on average. Time inside the complete catalog tool, summed per matched question, was actually slightly higher.</p>
<p>The model server's reported components below are means per matched question, summed across turns. They sit inside the model HTTP line above. Server queue time fell by 2.95s and generation by 2.67s. The two arms made almost the same number of requests on these tasks.</p>
{table("server_time")}
<p>The database and tool calls share a 32-thread executor with grading. Median active assignments after routing were 50 versus 23 (p95 107 versus 37). Across measured arrivals, primary agent SQL that reached the database ran 885 versus 840 times and consumed 16,000 versus 11,902 cumulative execution-seconds. Those totals overlap across tasks. Grading executions consumed 9,451 versus 10,003 cumulative seconds. Together the measurements are consistent with contention amplifying differences in the SQL workload and assignment histories. They do not establish which difference initiated the buildup.</p>
{figure("reply","Median final reply by 100-question arrival window")}
<p>The largest separation came late. For questions 701–800, the original's paired median was 79.05s versus 10.05s. In questions 301–400 the original was faster. The full arrival-to-last-completion span stayed close to 1,202s in both jobs under the open-loop load and drain policy.</p>
<h2>Isolated formatting effect and live lookup cost</h2>
<p>On a Perlmutter CPU, we replayed all 2,643 logged tool responses from both arms. For each response we held the selected entries, their values and their order fixed, alternated the timing order eight times, and checked the reconstructed text against the recorded response in both modes. All checks passed. Timings below are in microseconds. The replay isolates serializing and joining the displayed entries. It excludes ranking, skipped oversized candidates, cache locking, serialization at write time and memory overhead. The live traces do not separately time the new write cost, so the replay cannot establish total CPU savings.</p>
{table("response_replay")}
<p>In production lookups the median fell from 0.655 to 0.599ms and p95 from 3.37 to 2.37ms. Median and p95 improved within every candidate-count band. However, the preformatted run made 1,258 calls versus 1,227 and returned larger responses (median 7,097 versus 6,478 characters). Mean lookup time rose from 1.23 to 1.29ms and total measured lookup time rose from 1.51s to 1.62s. Percentiles here use linear interpolation. The raw lookup CSVs retain every call.</p>
{table("candidate_size")}
<h2>What changed in the cache histories?</h2>
<p>The initial model messages matched on every question. On 936 questions that called the catalog in both runs, only 35 first tool responses matched. For 901 questions the first lookup's eligible set of source questions differed. A newly reserved entry was displayed on the first lookup for 165/949 catalog-using tasks in the original run and 38/945 in the preformatted run. A reservation can still be running when displayed.</p>
<p>On 592 of the 901 different-pool questions, neither arm had <em>any</em> candidate first reserved after that task's assignment was logged. This rules out newly reserved entries during the routing-to-lookup gap as a complete explanation. Existing entries can still finish or be evicted during that gap, and workers can have different histories at arrival. The saved traces do not contain an atomic catalog snapshot at assignment.</p>
<h2>Accuracy and the database mix</h2>
<p>After warmup, 36 questions became correct and 66 became incorrect. TPC-H SF10 accounts for a net loss of 31 answers (74 versus 43 correct). TPC-DS SF10 gained three and TPC-H SF100 lost two. Across all 1,000 inputs, 53 graded SQL strings matched exactly; none of the 105 correctness flips had identical graded SQL. On the 35 questions with byte-identical first catalog responses, each arm scored four correct. Grouping by tool response is descriptive because routing and model behavior determine exposure.</p>
{table("cohorts")}
{figure("accuracy","Correct answers per 100 arrivals")}
<h2>GPU utilization, reuse and deadlines</h2>
<p>The preformatted run returned 859/946 answers within 60s versus 696/946. It generated more output tokens and still had lower model wait time. Across sampled GPUs, average utilization during the full live workload was 61.4% versus 62.1% in the original. SQL exact hits increased from 177/1,089 primary calls (16.3%) to 194/1,042 (18.6%). Reported prompt KV reuse rose from 89.49% to 92.16%, and accepted suffix tokens per valid draft rose from 63.11% to 63.87%. Grading timeouts increased from 82 to 97, and context-length errors from 12 to 18. These are outcomes of the two live histories.</p>
<h2>Interpretation and export</h2>
<p>The engineering result is reproducible on fixed responses. The live-run comparisons show where time and accuracy differed, but one pair of concurrent, load-aware runs cannot assign the seconds-scale improvement or accuracy loss to serialization. Repeating alternating runs would measure run-to-run variability. Timing thread submission, thread start, completion and coroutine resumption separately would distinguish executor queueing from event-loop delay.</p>
<p>The archive contains this report, both SVG figures, summary tables, per-task and per-call data, GPU samples and scripts. Raw traces remain at <code>/pscratch/sd/s/sj945/w3-router/traces/62262862/</code> and <code>/pscratch/sd/s/sj945/w3-router/traces/62253159/</code>. To reproduce, run <code>reduce_preformat.py TRACES OUT</code> on Linux, then <code>analyze_preformat.py OUT</code> and <code>report_preformat.py OUT</code>. Regenerating the CPU replay will vary its microsecond timings; the narrative describes the archived run.</p></html>"""
(out/"report.html").write_text(report,encoding="utf-8")
with ZipFile(out/"preformat-analysis.zip","w",ZIP_DEFLATED) as z:
    for path in sorted(out.iterdir()):
        if path.suffix in (".csv",".html",".svg",".json"):
            z.write(path,path.name)
    for name in ("reduce_gold.py","reduce_preformat.py","analyze_preformat.py","report_preformat.py"):
        z.write(Path(__file__).with_name(name),"scripts/"+name)
