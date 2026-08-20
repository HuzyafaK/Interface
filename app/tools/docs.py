"""Document generation (docx, pdf), with markdown understood rather than typed.

Models write markdown. Asked for a Word document or a PDF, they hand over
`## Findings`, `- a point`, `**bold**` and a pipe table, because that is how they
express structure. The previous version handled two heading forms and treated
everything else as a paragraph, so a generated document contained the literal
characters `**bold**` and a table drawn in pipes. The file was produced, and it
was not a document.

This module parses that markdown into real document structures: styled headings,
bullet and numbered lists, actual tables with borders, bold and italic runs, and
monospaced code blocks. Same input, a document someone can send.

The parser is deliberately the same subset the browser renders, so what you see
in the answer is what lands in the file.
"""
from __future__ import annotations

import re

from .fs_tools import ToolError, rel, resolve

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_BULLET = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_NUMBERED = re.compile(r"^(\s*)\d+[.)]\s+(.*)$")
_QUOTE = re.compile(r"^>\s?(.*)$")
_RULE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
_TABLE_ROW = re.compile(r"^\s*\|(.+?)\|?\s*$")
_TABLE_SPLIT = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_FENCE = re.compile(r"^\s*```")

# Inline runs, longest first. Underscore italics are excluded for the same reason
# as in the browser renderer: they would mangle snake_case identifiers.
_INLINE = re.compile(r"(`[^`\n]+`)|(\*\*[^*\n]+\*\*)|(\*[^*\n]+\*)")


def _cells(line: str) -> list[str]:
    return [c.strip() for c in re.sub(r"^\s*\|", "", re.sub(r"\|\s*$", "", line)).split("|")]


def parse_blocks(text: str) -> list[dict]:
    """Markdown to a list of blocks. Shared by both output formats."""
    lines = (text or "").split("\n")
    blocks: list[dict] = []
    paragraph: list[str] = []
    index = 0

    def flush() -> None:
        if paragraph:
            blocks.append({"kind": "paragraph", "text": "\n".join(paragraph)})
            paragraph.clear()

    while index < len(lines):
        line = lines[index]

        if _FENCE.match(line):
            flush()
            body: list[str] = []
            index += 1
            while index < len(lines) and not _FENCE.match(lines[index]):
                body.append(lines[index])
                index += 1
            index += 1
            blocks.append({"kind": "code", "text": "\n".join(body)})
            continue

        if not line.strip():
            flush()
            index += 1
            continue

        if _RULE.match(line):
            flush()
            blocks.append({"kind": "rule"})
            index += 1
            continue

        if heading := _HEADING.match(line):
            flush()
            blocks.append({"kind": "heading", "level": len(heading.group(1)),
                           "text": heading.group(2)})
            index += 1
            continue

        if (_TABLE_ROW.match(line) and index + 1 < len(lines)
                and _TABLE_SPLIT.match(lines[index + 1])):
            flush()
            header = _cells(line)
            rows = []
            index += 2
            while index < len(lines) and _TABLE_ROW.match(lines[index]):
                values = _cells(lines[index])
                values += [""] * (len(header) - len(values))
                rows.append(values[:len(header)] if len(values) > len(header) else values)
                index += 1
            blocks.append({"kind": "table", "header": header, "rows": rows})
            continue

        if _QUOTE.match(line):
            flush()
            body = []
            while index < len(lines) and (match := _QUOTE.match(lines[index])):
                body.append(match.group(1))
                index += 1
            blocks.append({"kind": "quote", "text": "\n".join(body)})
            continue

        if _BULLET.match(line) or _NUMBERED.match(line):
            flush()
            items = []
            while index < len(lines) and (_BULLET.match(lines[index])
                                          or _NUMBERED.match(lines[index])):
                match = _BULLET.match(lines[index]) or _NUMBERED.match(lines[index])
                items.append({
                    "text": match.group(2),
                    "indent": len(match.group(1)),
                    "ordered": bool(_NUMBERED.match(lines[index])),
                })
                index += 1
            blocks.append({"kind": "list", "items": items,
                           "ordered": items[0]["ordered"] if items else False})
            continue

        paragraph.append(line)
        index += 1

    flush()
    return blocks


def inline_runs(text: str) -> list[tuple[str, str]]:
    """Split a line into (style, text) runs: plain, bold, italic or code."""
    runs: list[tuple[str, str]] = []
    cursor = 0
    for match in _INLINE.finditer(text or ""):
        if match.start() > cursor:
            runs.append(("plain", text[cursor:match.start()]))
        token = match.group(0)
        if token.startswith("`"):
            runs.append(("code", token[1:-1]))
        elif token.startswith("**"):
            runs.append(("bold", token[2:-2]))
        else:
            runs.append(("italic", token[1:-1]))
        cursor = match.end()
    if cursor < len(text or ""):
        runs.append(("plain", text[cursor:]))
    return runs or [("plain", text or "")]


def _default_path(args: dict, ext: str):
    raw = (args.get("path") or args.get("output_path") or "").strip()
    if not raw:
        title = (args.get("title") or "document").strip() or "document"
        raw = "".join(c if c.isalnum() or c in " -_" else "" for c in title).strip() or "document"
    if not raw.lower().endswith(ext):
        raw += ext
    return resolve(raw)


# ---------------------------------------------------------------------- docx

def create_docx(args: dict) -> dict:
    try:
        from docx import Document
        from docx.shared import Pt
    except ImportError:
        raise ToolError("python-docx is not installed; run: pip install python-docx")

    body = args.get("body") or args.get("content")
    if not body:
        raise ToolError("create_docx requires 'body'")
    target = _default_path(args, ".docx")
    target.parent.mkdir(parents=True, exist_ok=True)

    doc = Document()
    if title := (args.get("title") or "").strip():
        doc.add_heading(title, level=0)

    def write_runs(paragraph, text: str) -> None:
        for style, chunk in inline_runs(text):
            run = paragraph.add_run(chunk)
            run.bold = style == "bold"
            run.italic = style == "italic"
            if style == "code":
                run.font.name = "Consolas"
                run.font.size = Pt(9.5)

    for block in parse_blocks(body):
        kind = block["kind"]
        if kind == "heading":
            doc.add_heading(block["text"], level=min(block["level"], 4))
        elif kind == "paragraph":
            write_runs(doc.add_paragraph(), block["text"])
        elif kind == "quote":
            write_runs(doc.add_paragraph(style="Intense Quote"), block["text"])
        elif kind == "list":
            for item in block["items"]:
                style = "List Number" if item["ordered"] else "List Bullet"
                paragraph = doc.add_paragraph(style=style)
                if item["indent"] >= 2:
                    paragraph.paragraph_format.left_indent = Pt(36)
                write_runs(paragraph, item["text"])
        elif kind == "code":
            paragraph = doc.add_paragraph()
            run = paragraph.add_run(block["text"])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        elif kind == "table" and block["header"]:
            table = doc.add_table(rows=1, cols=len(block["header"]))
            table.style = "Table Grid"
            for cell, text in zip(table.rows[0].cells, block["header"]):
                cell.text = ""
                run = cell.paragraphs[0].add_run(text)
                run.bold = True
            for values in block["rows"]:
                cells = table.add_row().cells
                for cell, text in zip(cells, values):
                    cell.text = ""
                    write_runs(cell.paragraphs[0], text)
        elif kind == "rule":
            doc.add_paragraph("_" * 40)

    doc.save(target)
    return {"path": rel(target), "bytes": target.stat().st_size, "format": "docx",
            "blocks": len(parse_blocks(body))}


# ----------------------------------------------------------------------- pdf

def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _to_flowable_markup(text: str) -> str:
    """Inline runs as ReportLab's mini-markup, with the source text escaped first.

    Escaping before adding tags is the whole trick: a `<` in the answer must be a
    visible character, not the start of a tag ReportLab tries to parse.
    """
    out = []
    for style, chunk in inline_runs(text):
        safe = _escape(chunk)
        if style == "bold":
            out.append(f"<b>{safe}</b>")
        elif style == "italic":
            out.append(f"<i>{safe}</i>")
        elif style == "code":
            out.append(f'<font face="Courier">{safe}</font>')
        else:
            out.append(safe)
    return "".join(out).replace("\n", "<br/>")


def create_pdf(args: dict) -> dict:
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import LETTER
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import (HRFlowable, ListFlowable, ListItem, Paragraph,
                                        Preformatted, SimpleDocTemplate, Spacer, Table,
                                        TableStyle)
    except ImportError:
        raise ToolError("reportlab is not installed; run: pip install reportlab")

    body = args.get("body") or args.get("content")
    if not body:
        raise ToolError("create_pdf requires 'body'")
    target = _default_path(args, ".pdf")
    target.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    code_style = ParagraphStyle("assistantCode", parent=styles["Code"], fontSize=8.5,
                                leading=11, backColor=colors.HexColor("#f4f4f6"),
                                borderPadding=6)
    quote_style = ParagraphStyle("assistantQuote", parent=styles["BodyText"],
                                 leftIndent=18, textColor=colors.HexColor("#444444"),
                                 borderPadding=0)

    flow = []
    if title := (args.get("title") or "").strip():
        flow += [Paragraph(_escape(title), styles["Title"]), Spacer(1, 10)]

    blocks = parse_blocks(body)
    for block in blocks:
        kind = block["kind"]
        if kind == "heading":
            level = min(block["level"], 4)
            flow += [Paragraph(_to_flowable_markup(block["text"]), styles[f"Heading{level}"])]
        elif kind == "paragraph":
            flow += [Paragraph(_to_flowable_markup(block["text"]), styles["BodyText"]),
                     Spacer(1, 6)]
        elif kind == "quote":
            flow += [Paragraph(_to_flowable_markup(block["text"]), quote_style), Spacer(1, 6)]
        elif kind == "list":
            items = [ListItem(Paragraph(_to_flowable_markup(i["text"]), styles["BodyText"]))
                     for i in block["items"]]
            flow += [ListFlowable(items, bulletType="1" if block["ordered"] else "bullet",
                                  leftIndent=18), Spacer(1, 8)]
        elif kind == "code":
            flow += [Preformatted(block["text"], code_style), Spacer(1, 8)]
        elif kind == "table" and block["header"]:
            data = [[Paragraph(f"<b>{_escape(c)}</b>", styles["BodyText"])
                     for c in block["header"]]]
            for values in block["rows"]:
                data.append([Paragraph(_to_flowable_markup(v), styles["BodyText"])
                             for v in values])
            table = Table(data, hAlign="LEFT", colWidths=[
                (6.5 * inch) / max(len(block["header"]), 1)] * len(block["header"]))
            table.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#b9bec9")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef0f4")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            flow += [table, Spacer(1, 10)]
        elif kind == "rule":
            flow += [HRFlowable(width="100%", color=colors.HexColor("#cccccc")), Spacer(1, 8)]

    SimpleDocTemplate(str(target), pagesize=LETTER,
                      title=args.get("title") or "").build(flow)
    return {"path": rel(target), "bytes": target.stat().st_size, "format": "pdf",
            "blocks": len(blocks)}
