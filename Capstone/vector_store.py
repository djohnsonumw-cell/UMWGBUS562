"""Vector search over the Group Assistant Reference Library (Chroma).

The library's .docx files are split into chunks, one per library item where the document has
items (each topic T-xx, psychoeducation entry P-xx, activity A-xx, template G-xx, and worked
example), and into sections of at most about 1,500 characters for the other documents. Each
chunk starts with its document and section name. The chunks are stored in a local Chroma
database (chroma_db/) using Chroma's built-in embedding model, the same setup as week 3.

The database rebuilds itself automatically when a library file changes, or on request:
    python vector_store.py --rebuild
    python vector_store.py --search "grounding activity"
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import chromadb
from chromadb.config import Settings

from library import LIBRARY_DIR, load_library

HERE = Path(__file__).resolve().parent
DB_DIR = HERE / "chroma_db"
MANIFEST = DB_DIR / "manifest.json"
COLLECTION = "group_library"
MAX_CHUNK_CHARS = 1500

# "P-01 | T-01 — Stress & Coping Skills", "T-01 — Stress & Coping Skills", "G-01 — Group Plan"
ITEM_HEADING_RE = re.compile(r"^([TPAG]-\d{2})(?:\s*\|\s*[TPAG]-\d{2})?\s+—\s+(.+)$")
EXAMPLE_HEADING_RE = re.compile(r"^(Example \d+)\s+—\s+(.+)$")
ITEM_ID_RE = re.compile(r"\b[TPAG]-\d{2}\b")
GOVERNANCE_MARKER = "Document Governance & Maintenance"


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _pack(lines, limit=MAX_CHUNK_CHARS):
    """Group lines into pieces of at most `limit` characters, breaking only between lines."""
    pieces, current = [], []
    for line in lines:
        if current and len("\n".join(current + [line])) > limit:
            pieces.append(current)
            current = []
        current.append(line)
    if current:
        pieces.append(current)
    return pieces


SHORT_LINE = 45
ENDS_WITH_PUNCT_RE = re.compile(r"[.?!:\"”’)]$")


def _is_heading(line, next_line):
    """A section heading in the documents without item IDs: a short line with no end
    punctuation, followed by body text (a long line, a table row, or a full sentence)
    rather than another short label."""
    if len(line) > SHORT_LINE or "|" in line or ENDS_WITH_PUNCT_RE.search(line) or not next_line:
        return False
    return len(next_line) > SHORT_LINE or "|" in next_line or bool(ENDS_WITH_PUNCT_RE.search(next_line))


def _split_by_headings(lines):
    """[(heading, lines)] for a block of lines; text before the first heading is 'Overview'."""
    sections, title, current = [], "Overview", []
    for i, line in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if _is_heading(line, nxt):
            if current:
                sections.append((title, current))
            title, current = line, []
        else:
            current.append(line)
    if current:
        sections.append((title, current))
    return sections


def chunk_document(name, text):
    """Split one library document into chunks: [{text, doc, doc_number, section, item_id}]."""
    lines = text.split("\n")
    body = lines[2:] if len(lines) > 2 and "Reference Library" in lines[1] else lines[1:]
    governance = []
    if GOVERNANCE_MARKER in body:
        cut = body.index(GOVERNANCE_MARKER)
        body, governance = body[:cut], body[cut:]

    # Sections: a new one starts at each library item heading.
    sections, title, item_id, current = [], "Overview", "", []
    for line in body:
        m = ITEM_HEADING_RE.match(line) or EXAMPLE_HEADING_RE.match(line)
        if m and line.count("|") <= 1:
            if current:
                sections.append((title, item_id, current))
            title, item_id, current = line, (m.group(1) if ITEM_HEADING_RE.match(line) else ""), []
            continue
        current.append(line)
    if current:
        sections.append((title, item_id, current))
    # Documents without items (guides, framework, safety rules): split at their own headings.
    split = []
    for title, item_id, sec_lines in sections:
        if item_id or title != "Overview":
            split.append((title, item_id, sec_lines))
        else:
            split += [(heading, "", sub) for heading, sub in _split_by_headings(sec_lines)]
    sections = split
    if governance:
        sections.append(("Document Governance & References", "", governance[1:]))

    chunks = []
    for title, item_id, sec_lines in sections:
        pieces = _pack(sec_lines)
        for n, piece in enumerate(pieces, 1):
            label = title if len(pieces) == 1 else f"{title} (part {n})"
            chunks.append({
                "text": f"{name} — {label}\n" + "\n".join(piece),
                "doc": name, "doc_number": name[:2], "section": label, "item_id": item_id,
            })
    return chunks


def all_chunks(docs=None):
    docs = docs or load_library()
    return [c for name, text in docs for c in chunk_document(name, text)]


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

def _fingerprint():
    """A hash of every library file, so the database rebuilds when the library changes."""
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(LIBRARY_DIR.glob("*.docx"))}


def _client():
    return chromadb.PersistentClient(path=str(DB_DIR), settings=Settings(anonymized_telemetry=False))


def build_index(quiet=False):
    chunks = all_chunks()
    client = _client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass  # nothing to delete on the first build
    collection = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    collection.add(
        ids=[f"chunk-{i:03d}" for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        metadatas=[{k: c[k] for k in ("doc", "doc_number", "section", "item_id")} for c in chunks],
    )
    MANIFEST.write_text(json.dumps(_fingerprint(), indent=2), encoding="utf-8")
    if not quiet:
        print(f"Indexed {len(chunks)} library chunks into {DB_DIR.name}/", file=sys.stderr)
    return collection


def get_collection():
    """The library collection, rebuilt first if it's missing or the library changed."""
    try:
        current = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        current = None
    if current != _fingerprint():
        return build_index()
    try:
        return _client().get_collection(COLLECTION)
    except Exception:
        return build_index()


class LibrarySearch:
    """Search and look-up used by the Group Assistant's tools."""

    def __init__(self):
        self.collection = get_collection()

    def search(self, query, max_results=6):
        max_results = max(1, min(int(max_results or 6), 10))
        res = self.collection.query(query_texts=[query], n_results=max_results)
        return [{"text": t, **m} for t, m in zip(res["documents"][0], res["metadatas"][0])]

    def get_item(self, item_id):
        item_id = item_id.strip().upper()
        res = self.collection.get(where={"item_id": item_id})
        return [{"text": t, **m} for t, m in zip(res["documents"], res["metadatas"])]


def catalog(docs=None):
    """A short map of the library (document names and item titles, no content) for the prompt,
    so Claude knows what exists and which IDs to look up."""
    by_doc = {}
    for c in all_chunks(docs):
        entry = by_doc.setdefault(c["doc"], [])
        if c["item_id"] or c["section"].startswith("Example"):
            title = c["section"].split(" (part")[0]
            if title not in entry:
                entry.append(title)
    lines = []
    for doc, items in by_doc.items():
        lines.append(f"- {doc}")
        lines += [f"    {t}" for t in items]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Group Assistant library vector store")
    parser.add_argument("--rebuild", action="store_true", help="rebuild the database")
    parser.add_argument("--search", help="show the top matches for a query")
    parser.add_argument("--catalog", action="store_true", help="print the library catalog")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.rebuild:
        build_index()
    if args.catalog:
        print(catalog())
    if args.search:
        for hit in LibrarySearch().search(args.search):
            print(f"--- {hit['doc']} | {hit['section']}\n{hit['text']}\n")


if __name__ == "__main__":
    main()
