"""Load the Group Assistant Reference Library (.docx files) as plain text.

Uses only the standard library: a .docx file is a zip whose main text lives in
word/document.xml. Paragraphs become lines; each table row becomes one line with
cells separated by " | ", so the library's tables keep their structure.
"""

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

LIBRARY_DIR = Path(__file__).resolve().parent / "reference-library"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

# Library item IDs: topics T-01, psychoeducation P-01, activities A-01, templates G-01, ...
ITEM_ID_RE = re.compile(r"\b[A-Z]-\d{2}\b")


def _paragraph_text(p):
    return "".join(t.text or "" for t in p.iter(W + "t")).strip()


def _body_lines(body):
    lines = []
    for child in body:
        if child.tag == W + "p":
            text = _paragraph_text(child)
            if text:
                lines.append(text)
        elif child.tag == W + "tbl":
            for row in child.iter(W + "tr"):
                cells = [" ".join(_paragraph_text(p) for p in tc.iter(W + "p")).strip()
                         for tc in row.iter(W + "tc")]
                if any(cells):
                    lines.append(" | ".join(cells))
    return lines


def docx_text(path):
    """Plain text of one .docx file."""
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    return "\n".join(_body_lines(root.find(W + "body")))


def load_library(folder=LIBRARY_DIR):
    """Return [(document name, text), ...] in file-name order (00, 01, ...)."""
    docs = []
    for path in sorted(Path(folder).glob("*.docx")):
        name = path.stem.replace("_", " ")  # "04 Psychoeducation Library"
        docs.append((name, docx_text(path)))
    if not docs:
        raise FileNotFoundError(f"No .docx files found in {folder}")
    return docs


def library_item_ids(docs):
    """Every item ID (T-01, P-01, A-01, G-01, ...) that appears in the library."""
    return {m.group(0) for _, text in docs for m in ITEM_ID_RE.finditer(text)}
