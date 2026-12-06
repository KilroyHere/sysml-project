"""Export the repository's Markdown experiment record as a paginated, linked PDF."""
import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[2]
REPO = "https://github.com/MadBonzz/sysml-project/blob/main/"


def inline(text):
    def link(match):
        label, target = match.groups()
        url = target if target.startswith("https://") else REPO + target
        return f'<a href="{url}" color="#155486">{label}</a>'

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, html.escape(text))
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"`([^`]+)`", r'<font face="Courier" size="8">\1</font>', text)


def export():
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10.2, leading=14, spaceAfter=6)
    cell = ParagraphStyle("cell", parent=body, fontSize=8, leading=10, spaceAfter=0)
    doc = SimpleDocTemplate(str(ROOT / "artifacts/w3-consolidated/agent_summary.pdf"),
                            pagesize=letter, leftMargin=40, rightMargin=40,
                            topMargin=38, bottomMargin=40, title="Agent-aware SQL serving on Perlmutter")
    story = []
    blocks = (ROOT / "agent_summary.md").read_text(encoding="utf-8").split("\n\n")
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        if block.startswith("# "):
            story.append(Paragraph(inline(block[2:]), styles["Title"]))
        elif block.startswith("## "):
            title = block[3:]
            if title.startswith(("Results across", "Cache and", "2.", "3.", "4.", "5.", "6.", "Final embedding", "Reproduction")):
                story.append(PageBreak())
            story.append(Paragraph(inline(title), styles["Heading2"]))
        elif block.startswith("|"):
            lines = block.splitlines()
            rows = [[Paragraph(inline(value.strip()), cell) for value in line.strip("|").split("|")]
                    for line in [lines[0], *lines[2:]]]
            widths = [134, 48, 35, 50, 40, 40, 40, 40, 40, 45] if len(rows[0]) == 10 else [204, 80, 80, 80, 88]
            table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d0e4ef")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f7")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]))
            story.extend([table, Spacer(1, 8)])
        else:
            for line in block.splitlines():
                story.append(Paragraph(inline(line.removeprefix("* ")), body))
            if block.startswith("[Teacher and workload audit]"):
                plot = Image(str(ROOT / "artifacts/w3-repeat-and-fewshot/specialization/cosine.png"))
                plot._restrictSize(515, 230)
                story.append(plot)

    def footer(canvas, document):
        canvas.setFont("Helvetica", 8)
        canvas.drawString(40, 20, "Cornell SysML  /  W3 experiment record")
        canvas.drawRightString(572, 20, str(document.page))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    export()
