"""Keep the complete original studies inside the consolidated Word report."""
from copy import deepcopy
from pathlib import Path
from io import BytesIO
import base64
import csv
import subprocess
from zipfile import ZipFile

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from lxml import html


def append_routing(dest, source):
    original=Document(source)
    dest.add_page_break()
    for block in original.element.body:
        if block.tag==qn("w:sectPr"):
            continue
        copy=deepcopy(block)
        for image in copy.iter(qn("a:blip")):
            key=qn("r:embed")
            part=original.part.related_parts[image.get(key)]
            rid,_=dest.part.get_or_add_image(BytesIO(part.blob))
            image.set(key,rid)
        dest.element.body.insert_element_before(copy,"w:sectPr")


def png(svg):
    try:
        import cairosvg
    except (ImportError,OSError):
        # Alternative for Windows machines with Node and sharp installed.
        script="require('sharp')(require('fs').readFileSync(0),{density:180}).png().toBuffer().then(b=>process.stdout.write(b))"
        return subprocess.run(["node","-e",script],input=svg,stdout=subprocess.PIPE,check=True).stdout
    return cairosvg.svg2png(bytestring=svg,scale=2.5)


def add_image(doc, element):
    data=element.get("src").split(",",1)[1]
    doc.add_picture(BytesIO(png(base64.b64decode(data))),width=Inches(6.45))


def cell_text(element):
    return " ".join(element.text_content().split())


def add_table(doc, element):
    rows=[[cell_text(c) for c in row.xpath("./th|./td")] for row in element.xpath(".//tr")]
    # Divide the wide paired-cohort table so numeric columns stay readable.
    groups=[list(range(len(rows[0])))] if len(rows[0])<=6 else [
        list(range(5)), [0]+list(range(5,len(rows[0])))]
    for cols in groups:
        table=doc.add_table(rows=0,cols=len(cols))
        table.style="Light Shading Accent 1"
        for i,row in enumerate(rows):
            cells=table.add_row().cells
            for cell,k in zip(cells,cols):
                p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(2)
                run=p.add_run(row[k]);run.bold=i==0;run.font.size=Pt(9)
        doc.add_paragraph().paragraph_format.space_after=Pt(0)


def add_study(doc, folder):
    source = folder / "report.html"
    if source.is_file():
        markup = source.read_bytes()
    else:
        with ZipFile(next(folder.glob("*-analysis.zip"))) as archive:
            markup = archive.read("report.html")
    tree=html.fromstring(markup.decode("utf-8"))
    for element in tree.find("body"):
        if element.tag in ("h1","h2"):
            doc.add_heading(cell_text(element),1 if element.tag=="h1" else 2)
        elif element.tag=="p":
            doc.add_paragraph(cell_text(element))
        elif element.tag=="table":
            add_table(doc,element)
        elif element.tag=="img":
            add_image(doc,element)
        elif element.tag=="figure":
            add_image(doc,element.find("img"))
            doc.add_paragraph(cell_text(element.find("figcaption")),"Caption")


def append_studies(doc,root):
    append_routing(doc,root/"w3-router-20261129-1k60"/"W3 semantic routing report.docx")
    for folder in ("gold-62262467","preformat-62262862"):
        doc.add_page_break()
        add_study(doc,root/folder)


if __name__=="__main__":
    root=Path(__file__).resolve().parents[2]/"artifacts"
    pilot=root/"w3-router-20261129-1k60"
    with (pilot/"tables/post-warmup.csv").open() as f:
        random=next(row for row in csv.DictReader(f) if row["arm"]=="random")
    doc=Document()
    doc.add_heading("Random assignment baseline on W3",0)
    doc.add_paragraph("Job 62253158 replayed the first 1,000 seed-0 mixed W3 questions at 60 arrivals per minute. Seeded uniform random assignment sent each task to one of four Qwen3-8B workers on separate A100 40 GB GPUs. Each worker retained its own exact SQL cache, live top-ten catalog, suffix history and prefix KV cache. The task stayed on that worker for all model turns.")
    doc.add_heading("Post-warmup results",1)
    t=doc.add_table(rows=0,cols=2);t.style="Light Shading Accent 1"
    for label,value in [("Measured arrivals",random["n"]),("Answered",random["n_answered"]),("Correct",random["n_correct"]),
                        ("Answered within 60 seconds",random["n_timely"]),("Median reply among answered tasks",f"{float(random['reply_p50']):.2f} s"),
                        ("p95 reply among answered tasks",f"{float(random['reply_p95']):.2f} s"),
                        ("Completed SQL hits per eligible agent call",f"{float(random['sql']):.1f}%"),
                        ("Accepted suffix tokens per valid draft",f"{float(random['suffix']):.1f}%"),
                        ("Cached share of reported prompt tokens",f"{float(random['kv']):.1f}%")]:
        cells=t.add_row().cells;cells[0].text=label;cells[1].text=value
    doc.add_heading("Comparing the baseline",1)
    doc.add_paragraph("The reply clock ends before grading. The answer-only median above includes every answered baseline task after the first minute. Restricting to 866 questions that both baseline and semantic routing answered gives 27.48 s for random and 17.08 s for semantic routing. The four-arm comparison uses a narrower 803-question common cohort. Accuracy and deadline success always retain failures in their denominators.")
    doc.add_paragraph("The complete baseline traces were reduced alongside the semantic run. The accompanying semantic-routing PDF retains all 17 comparative figures, including baseline time series, GPU utilization, worker-level cache metrics and template assignments.")
    doc.save(pilot/"baseline.docx")
    for folder in ("gold-62262467","preformat-62262862"):
        doc=Document()
        doc.sections[0].left_margin=doc.sections[0].right_margin=Inches(.9)
        add_study(doc,root/folder)
        doc.save(root/folder/"report.docx")
