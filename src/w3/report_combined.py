"""Build the integrated W3 report from the three existing local trace reductions."""
import io
import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from report_appendices import append_studies


root=Path(__file__).resolve().parents[2]/"artifacts"
out=root/"w3-consolidated"
out.mkdir(exist_ok=True)
z=json.loads((root/"w3-router-20261129-1k60/comparison.json").read_text())
arms=[pd.DataFrame(z["arms"][k]["rows"]).rename(columns={"reply":"reply_s"}) for k in ("random","semantic")]
arms += [pd.read_csv(root/p) for p in ("gold-62262467/gold_tasks.csv","preformat-62262862/preformat_tasks.csv")]
labels=["Random","Semantic","Gold seed","CPU preformat"]
measured=arms[0].measured
both=measured.copy()
for arm in arms:
    assert arm.qid.equals(arms[0].qid) and len(arm)==1000
    both &= arm.status.eq("answered") & arm.reply_s.notna()
assert both.sum()==803 and measured.sum()==946
doc=Document()
sec=doc.sections[0]
sec.page_width,sec.page_height=Inches(8.5),Inches(11)
sec.top_margin,sec.bottom_margin,sec.left_margin,sec.right_margin=map(Inches,[.72,.65,.85,.85])
sec.header_distance,sec.footer_distance=Inches(.31), Inches(.30)
sec.header.paragraphs[0].text="CORNELL SYSTEMS FOR MACHINE LEARNING     /     W3 EXPERIMENTS"
footer=sec.footer.paragraphs[0]
footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
footer.add_run("Agent-aware SQL broker     /     ")
field=OxmlElement("w:fldSimple");field.set(qn("w:instr"),"PAGE");footer._p.append(field)
for name,size,color in [("Normal",11,"203240"),("Title",28,"101010"),("Heading 1",22,"163C53"),("Heading 2",14,"163C53"),("Header",8,"55717C"),("Footer",8,"55717C")]:
    st=doc.styles[name];st.font.name="Calibri";st.font.size=Pt(size);st.font.color.rgb=RGBColor.from_string(color)
st=doc.styles["Normal"]
st.paragraph_format.space_after=Pt(6);st.paragraph_format.line_spacing=1.10
for border in doc.styles["Title"].element.xpath(".//w:pBdr"):
    border.getparent().remove(border)
def p(text):doc.add_paragraph(text)
def h(text):doc.add_heading(text,2)
def page(title):
    doc.add_page_break()
    doc.add_heading(title,1)
def table(headers,rows):
    t=doc.add_table(rows=0,cols=len(headers));t.autofit=True
    for i,row in enumerate([headers]+rows):
        cells=t.add_row().cells
        for c,v in zip(cells,row):
            par=c.paragraphs[0];par.paragraph_format.space_after=Pt(3);par.paragraph_format.space_before=Pt(3)
            r=par.add_run(str(v));r.font.size=Pt(10);r.bold=i==0
            if i==0:r.font.color.rgb=RGBColor.from_string("FFFFFF")
            sh=OxmlElement("w:shd");sh.set(qn("w:fill"),"24546A" if i==0 else ("EDF3F4" if i%2 else "FFFFFF"));c._tc.get_or_add_tcPr().append(sh)
def plot(title,series,ymax,step,unit):
    im=Image.new("RGB",(1320,417),"white");d=ImageDraw.Draw(im)
    def font(s):
        for face in ("Calibri.ttf","DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(face,s)
            except OSError:
                continue
        return ImageFont.load_default(size=s)
    d.text((8,1),title,fill="#142f40",font=font(34))
    colors=["#475665","#007896","#a74b20","#74529a"]
    for j,name in enumerate(series):
        x=95+j*285;d.line((x,68,x+40,68),fill=colors[j],width=6);d.text((x+50,49),name,fill="#263844",font=font(26))
    for val in range(0,ymax+1,step):
        y=331-228*val/ymax
        d.line((81,y,1255,y),fill="#d3dedf",width=2);d.text((68,y),str(val),anchor="rm",font=font(24),fill="#35525a")
    for i in range(10):
        x=81+1174*i/9;d.text((x,345),str(100*(i+1)),anchor="mt",font=font(24),fill="#354b56")
    d.text((670,382),"Last question in each 100-question window",anchor="mt",font=font(23),fill="#435b67")
    for j,vals in enumerate(series.values()):
        pts=[(81+1174*i/9,331-228*v/ymax) for i,v in enumerate(vals)]
        d.line(pts,fill=colors[j],width=5)
        for x,y in pts:d.ellipse((x-4,y-4,x+4,y+4),fill=colors[j])
    buf=io.BytesIO();im.save(buf,"PNG");buf.seek(0);doc.add_picture(buf,width=Inches(6.7))


doc.add_paragraph("Semantic routing and cache reuse for SQL agents","Title")
p("Four experiments on the same W3 stream tested three decisions: which worker receives a question, what examples enter its private SQL cache, and when those examples are formatted for retrieval. Semantic routing improved typical response time. Seeding the cache gave the highest accuracy. CPU preformatting gave the fastest observed replies, with a much smaller speedup attributable directly to formatting.")
h("Four runs on the same questions")
rows=[]
for name,a in zip(labels,arms):
    v=a[measured];lat=a[both].reply_s
    rows.append([name,f"{lat.median():.2f}s",f"{lat.quantile(.95):.2f}s",f"{v.correct.sum()}/946",f"{(v.status.eq('answered') & v.reply_s.le(60)).sum()}/946"])
table(["Run","Median reply","p95 reply","Correct","Reply ≤60s"],rows)
p("Latency uses the same 803 post-warmup questions that all four runs answered. Accuracy and deadline counts include all 946 post-warmup arrivals, including failures. The reply clock excludes grading. Across all 1,000 arrivals, the four runs graded 124, 130, 195 and 103 correct, respectively.")
h("What changed")
p("Random assigned tasks uniformly across four identical workers. Semantic changed only the assignment policy. Gold seed and CPU preformat each used the original semantic run as their reference. The two follow-ups ran separately. A worker with both changes has yet to be evaluated.")
h("How to read the comparison")
p("The original three-arm result remains a useful headline: on the 847 questions answered by random, semantic and CPU preformat, the medians were 27.36s, 16.97s and 9.18s. That is a 66.5% observed reduction from random to CPU preformat. Adding the gold run to the common cohort changes the denominator and yields the table above.")

page("Workload and evaluation")
p("Each run replayed the same ordered 1,000 questions from Aryan’s mixed W3 stream at a scheduled 60 tasks per minute, with Poisson interarrival times. The workload combined TPC-DS SF10 with TPC-H SF10 and SF100. Each full Perlmutter node hosted four A100 40 GB GPUs, with a Qwen3-8B worker on each GPU. Each worker could serve multiple tasks concurrently.")
h("Routing and worker memory")
p("Each worker maintained private SQL results, a catalog of prior or running analytical SQL, suffix-decoding history and a GPU prefix KV cache. The CPU router embedded the incoming natural-language question and compared it with worker histories. After 32 cold-start questions it initialized four profiles. The assignment considered mean cosine similarity and active load. Model weights stayed fixed throughout.")
p("When an agent called the catalog tool, the worker ranked its eligible entries using 80% question-embedding cosine similarity and 20% lexical overlap. Optional search terms changed the lexical input. The tool returned up to ten entries within a character budget. SQL-result reuse, retrieved examples, accepted draft tokens and KV-cache hits measure different kinds of reuse.")
h("Three clocks and denominators")
table(["Measure","Definition"],[
["Reply latency","Actual arrival through the final model reply, including routing, tool waits and model turns."],
["Accuracy","Execution result compared with stored reference rows. Failures and grading timeouts count as incorrect."],
["Within 60 seconds","An answered task with a final reply within 60 seconds of arrival, regardless of its eventual grade."],
["Gold analysis","Questions 101–1,000. The first 100 arrivals supply seeds at completion. This differs from the 54-question system warmup."]])
h("Reference from the earlier W3 experiments")
p("At 60 tasks/minute Aryan’s stock Qwen3-32B system, tensor-parallel across four GPUs, averaged 41.5s for the median across three runs (28.1–50.6s). Applying his all-arrivals timing convention to our full post-warmup random run gives 32.8s. His measurement window was five minutes. Restricting our baseline to arrivals in that window gives 9.94s; our run continued admitting traffic afterward.")

page("Semantic routing and specialization")
p("On the 866 post-warmup questions both original arms answered, semantic routing reduced median reply time from 27.48s to 17.08s (37.9%). The p95 moved less, from 204.26s to 200.79s. Across all 946 post-warmup arrivals, the router delivered 95 additional answers within one minute. Accuracy improved by eight questions, with 44 gains and 36 losses (paired exact McNemar p = 0.43).")
table(["Post-warmup measure","Random","Semantic"],[
["Completed SQL hits / eligible calls","158/827 (19.1%)","177/834 (21.2%)"],
["Accepted suffix tokens / valid drafts","60.1%","63.1%"],
["Cached / reported prompt tokens","89.8%","89.5%"],
["Agent tools / model requests","6,657 / 8,110","6,337 / 7,743"],
["Mean GPU utilization during workload","59.9%","62.1%"]])
h("The workers developed distinct histories")
p("In the last 100 questions, the within-worker minus cross-worker cosine-similarity gap was 0.056 with semantic routing and −0.002 with random assignment. The semantic gap rose and fell, reaching about 0.095 at its peak. One worker received 25 instances of TPC-H template H06; another received 21 of H12. The data support persistent specialization, with no evidence of continuous growth out to 3,000 or 5,000 questions.")
p("The first-ranked worker received 671 of 946 assignments. Median CPU preparation rose from 28.0ms to 34.5ms, including embedding in both arms. Ranking the four profiles took a median of 0.070ms. Routed GPU utilization varied from 47.4% to 74.1% by worker, illustrating the difference between balancing task counts and balancing execution cost.")
series={n:[a.iloc[i:i+100].correct.sum() for i in range(0,1000,100)] for n,a in zip(labels,arms)}
plot("Correct answers in each arrival window",series,30,10,"questions")

page("Gold seeding and later accuracy")
p("For the first 100 arrivals, the seeded arm suppressed ordinary analytical admissions and published each task’s reference SQL and results at completion. Subsequent tasks admitted ordinary model-generated SQL. The catalog displayed SQL, status, column names and row counts; an exact SQL call could retrieve the cached result rows. The seeded path could also serve gold SQL outside ordinary admission eligibility.")
p("Across the next 900 questions, gold seeding improved accuracy from 116/900 (12.9%) to 179/900 (19.9%). There were 113 gains and 50 losses. The advantage was positive in all nine 100-question windows and on each database. Among 748 questions whose exact target SQL was absent from the seed bank for that database, accuracy still rose from 90 to 119 correct.")
table(["Gold examples shown to later tasks","Tasks","Original correct","Gold correct"],[
["Exact target SQL",62,12,44],["Same template, different target",185,33,66],["Other templates only",583,57,56],["No gold displayed",70,14,13]])
p("The biggest gains occurred when agents could reuse the right template. These groups describe exposure in the seeded run. Routing, tool use and question difficulty also influenced which examples appeared.")
h("Retrieval and copying")
p("Gold accounted for 36.1% of eligible candidate appearances and 49.0% of displayed entries. An eligible gold appearance was displayed 49.1% of the time, versus 28.9% for an ordinary entry. Of 900 later tasks, 830 saw gold and 25 served an exact SQL call from a seed. The other 875 still gained 52 correct answers. Gold’s share of displayed entries fell from 79.6% to 26.2% between the first and last post-seed windows.")
p("In 48 cases the agent explicitly submitted SQL matching a displayed seed for a different target; all 48 graded incorrect. Conversely, 11 predictions matched their own reference SQL and graded incorrect because execution timed out. Both effects matter when interpreting the accuracy ceiling.")
h("Suffix decoding after seeding")
p("No gold suffix traces were injected. Verification acceptance rose from 63.39% to 64.31% after the seed period. Accuracy across increasing acceptance-rate quartiles was 17.8%, 21.3%, 21.0% and 19.6%. High raw accepted-token counts tracked longer, multi-turn tasks. These observations do not isolate a causal effect of suffix decoding on accuracy.")

page("CPU preformatting and tool waiting")
p("The initial VRAM-prefetch pilot staged a complete snapshot before the model supplied its search terms. At the recorded checkpoint, 196 tasks had snapshots and none of 322 catalog calls consumed one. The pilot was stopped. The completed follow-up instead serialized individual entries in CPU memory when they were created or updated, then ranked the live pool when the agent called the tool.")
p("On 2,643 recorded responses, replaying the same selected entries in the same order reproduced the text byte-for-byte. Preformatted assembly saved a median of 73 microseconds per lookup (84 for ten entries). This excludes write-time cost. In the live runs, median lookup fell from 0.655ms to 0.599ms and p95 from 3.37ms to 2.37ms. Total measured lookup time rose from 1.51s to 1.62s as the preformatted run made more calls and returned larger responses.")
table(["Mean seconds per paired question","Semantic","Preformat","Saved"],[
["Tool dispatch and return","18.81","0.51","18.30"],["Model HTTP requests","16.00","9.76","6.24"],["Inside SQL execution tool","12.84","11.91","0.93"],["Arrival to final reply, all areas","47.76","22.28","25.48"]])
p("Means use 885 post-warmup questions answered by both runs. Dispatch and return includes executor waiting, event-loop resumption and wrapper costs. It accounted for 72% of the mean gap. The median pair was 17.37s versus 9.26s. Median active assignments were 50 versus 23. A single comparison cannot attribute the seconds-scale difference to serialization.")
h("Where the runs diverged")
p("First model prompts matched on all 1,000 questions. Of 936 tasks calling the catalog in both runs, 901 saw different first candidate-origin pools. In 592 of those, neither pool had a candidate newly reserved after assignment. Prior worker history mattered even when no new candidate arrived. Across all 174 matched entries with the same source and SQL, cosine scores agreed within 0.000001.")
p("Post-warmup accuracy fell from 122 to 92 correct. TPC-H SF10 accounted for a net loss of 31, while TPC-DS SF10 gained three and TPC-H SF100 lost two. At the same time KV reuse rose from 89.5% to 92.2%, suffix acceptance from 63.1% to 63.9%, and deadline successes from 696 to 859. Higher reuse alone did not ensure correct SQL.")

page("Conclusions and evidence")
p("The three interventions answer different systems questions. Routing changed the work reaching each worker. Gold seeding changed which SQL examples an agent could draw on. Preformatting moved a small amount of computation away from the tool call. Their outcomes should guide different design choices.")
common=both | ((~measured) & pd.concat([a.status.eq("answered") & a.reply_s.notna() for a in arms],axis=1).all(axis=1))
series={n:[a.reply_s[common].reindex(a.index[i:i+100]).median() for i in range(0,1000,100)] for n,a in zip(labels,arms)}
plot("Median reply time on questions answered by all four runs",series,100,25,"seconds")
p("The chart includes warmup and pairs questions separately within each 100-arrival window. The later buildup in the random and original semantic runs helps explain why early progress snapshots understated their final medians.")
h("What the results support")
p("For this stream, semantic routing improved typical reply latency and clustered related work. Seeding supplied the clearest accuracy improvement, especially on tasks sharing a template with a seed. The frozen-response replay establishes a small CPU formatting benefit. The much larger change in live waiting time and the divergence in graded SQL require replicated runs to separate scheduling variability from treatment effects.")
p("A direct test of the combined design would run ordinary versus seeded cache contents crossed with ordinary versus preformatted storage, keeping the semantic router, admission eligibility and arrival schedule fixed. Repeating each configuration with independent stream and system seeds would measure both policy interactions and run-to-run variation.")
h("Evidence and reproducibility")
p("Perlmutter jobs: random 62253158, semantic 62253159, gold seed 62262467 and CPU preformat 62262862. The analysis matches W3 question IDs and stream positions. The project’s artifacts folder contains the original paired routing reduction in w3-router-20261129-1k60, gold exposure and suffix tables in gold-62262467, and the timing ledger and frozen-response replay in preformat-62262862. The earlier 32B reference is documented in vendor/dbkv-w3-pilot/results/p1_baseline.md.")
p("The following sections retain the complete baseline and routing study with all 17 comparative figures, followed by the detailed gold-seeding and CPU-preformatting studies with their figures and tables.")
append_studies(doc,root)
doc.save(out/"W3 SQL agent experiments.docx")
