"""Create printable group worksheets as Word (.docx) files.

The Group Assistant's create_worksheet tool calls create_worksheet() with a structured spec
written by Claude from library content. Two kinds:
- education worksheet: teaches a topic's psychoeducation (key ideas, reflection, next step);
- activity worksheet: guides a library activity (purpose, steps, write-in space or a table).

Files are saved in outputs/worksheets/, which git ignores. Every worksheet is labeled as a
draft for clinician review and lists its library sources in small italic print at the end.
"""

import re
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
WORKSHEET_DIR = HERE / "outputs" / "worksheets"
FONT = "Times New Roman"
GRAY = RGBColor(0x6B, 0x6B, 0x6B)
WRITE_LINE = "_" * 72
KIND_LABEL = {"education": "Education Worksheet", "activity": "Activity Worksheet"}

# The tool's input schema (strict: every field required, no extras).
SECTION_SCHEMA = {
    "type": "object",
    "properties": {
        "heading": {"type": "string", "description": "Short section heading."},
        "style": {
            "type": "string",
            "enum": ["paragraph", "bullets", "numbered", "write_in", "table"],
            "description": ("paragraph: items are paragraphs. bullets / numbered: items are list "
                            "lines. write_in: items are prompts, each followed by blank lines to "
                            "write on. table: columns are the column headings; items, if any, "
                            "label the rows (first column); otherwise blank_rows empty rows."),
        },
        "items": {"type": "array", "items": {"type": "string"}},
        "columns": {"type": "array", "items": {"type": "string"},
                    "description": "Table column headings; empty for other styles."},
        "blank_rows": {"type": "integer",
                       "description": "write_in: lines per prompt (1-6). table: empty rows if no items (1-12)."},
    },
    "required": ["heading", "style", "items", "columns", "blank_rows"],
    "additionalProperties": False,
}

TOOL_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["education", "activity"]},
        "title": {"type": "string", "description": "Worksheet title, using the library item's name."},
        "topic": {"type": "string", "description": "The topic's name (no IDs)."},
        "intro": {"type": "string", "description": "One or two plain-language sentences for participants."},
        "sections": {"type": "array", "items": SECTION_SCHEMA},
        "sources": {"type": "array", "items": {"type": "string"},
                    "description": 'Library sources used, e.g. "05 Activity Library, A-01".'},
        "new_content": {"type": "boolean",
                        "description": "True if any part is not in the approved library."},
    },
    "required": ["kind", "title", "topic", "intro", "sections", "sources", "new_content"],
    "additionalProperties": False,
}


def _set_base_font(doc):
    style = doc.styles["Normal"]
    style.font.name = FONT
    style.font.size = Pt(12)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    style.paragraph_format.space_after = Pt(4)
    for section in doc.sections:
        section.left_margin = section.right_margin = Inches(1)
        section.top_margin = section.bottom_margin = Inches(0.9)


def _para(doc, text="", size=None, bold=False, italic=False, color=None, space_before=None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold, run.italic = bold, italic
    if size:
        run.font.size = Pt(size)
    if color:
        run.font.color.rgb = color
    if space_before is not None:
        p.paragraph_format.space_before = Pt(space_before)
    return p


def _clamp(value, low, high, default):
    try:
        return max(low, min(int(value), high))
    except (TypeError, ValueError):
        return default


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50] or "worksheet"


def _add_section(doc, sec):
    _para(doc, sec["heading"].strip(), size=14, bold=True, space_before=12)
    items = [i.strip() for i in sec.get("items", []) if i.strip()]
    style = sec.get("style", "paragraph")

    if style == "paragraph":
        for item in items:
            _para(doc, item)
    elif style == "bullets":
        for item in items:
            doc.add_paragraph(item, style="List Bullet")
    elif style == "numbered":
        # Numbered by hand so each list starts at 1 (Word's list numbering continues across lists).
        for n, item in enumerate(items, 1):
            p = _para(doc, f"{n}.  {item}")
            p.paragraph_format.left_indent = Inches(0.3)
            p.paragraph_format.first_line_indent = Inches(-0.3)
    elif style == "write_in":
        lines = _clamp(sec.get("blank_rows"), 1, 6, 2)
        for item in items:
            _para(doc, item, space_before=6)
            for _ in range(lines):
                _para(doc, WRITE_LINE, color=GRAY)
    elif style == "table":
        columns = [c.strip() for c in sec.get("columns", []) if c.strip()] or ["", ""]
        rows = items or [""] * _clamp(sec.get("blank_rows"), 1, 12, 4)
        table = doc.add_table(rows=1 + len(rows), cols=len(columns))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for cell, heading in zip(table.rows[0].cells, columns):
            cell.text = ""
            cell.paragraphs[0].add_run(heading).bold = True
        for r, label in enumerate(rows, 1):
            table.rows[r].height = Inches(0.5)
            table.rows[r].cells[0].text = label
        doc.add_paragraph()


def create_worksheet(spec, out_dir=WORKSHEET_DIR):
    """Write the worksheet described by `spec` (see TOOL_INPUT_SCHEMA). Returns the file path."""
    title = spec.get("title", "").strip()
    sections = spec.get("sections") or []
    if not title or not sections:
        raise ValueError("A worksheet needs a title and at least one section.")

    doc = Document()
    _set_base_font(doc)
    kind = KIND_LABEL.get(spec.get("kind"), "Worksheet")
    _para(doc, f"Group {kind}  ·  Draft for clinician review", size=9, color=GRAY)
    _para(doc, title, size=20, bold=True, space_before=2)
    if spec.get("topic", "").strip():
        _para(doc, f"Topic: {spec['topic'].strip()}", size=11, color=GRAY)
    _para(doc, "Name: ______________________________      Date: ________________", space_before=8)
    if spec.get("new_content"):
        _para(doc, "Note for facilitators: part of this worksheet is new and not in the approved "
                   "library. Review it before use.", size=10, italic=True, color=GRAY, space_before=6)
    if spec.get("intro", "").strip():
        _para(doc, spec["intro"].strip(), space_before=10)
    for sec in sections:
        _add_section(doc, sec)

    sources = "; ".join(s.strip() for s in spec.get("sources", []) if s.strip())
    _para(doc, f"({sources})" if sources else "", size=8, italic=True, color=GRAY, space_before=18)
    _para(doc, "Fictional examples are for practice only. Group Assistant Reference Library, v1.1.",
          size=8, italic=True, color=GRAY)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{_slug(title)}-{spec.get('kind', 'worksheet')}-{datetime.now():%Y%m%d-%H%M%S}.docx"
    doc.save(path)
    return path
