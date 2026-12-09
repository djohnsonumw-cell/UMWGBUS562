"""Group Assistant: helps clinicians prepare group therapy plans, handouts, and activities.

An agent that answers only from the Group Assistant Reference Library in reference-library/.
Claude sees a short catalog of the library (document and item titles) and uses tools:
- search_library: vector search over the library (vector_store.py, a local Chroma database);
- get_library_item: the exact text of an item by ID (e.g. P-05);
- create_worksheet: writes an education or activity worksheet as a Word file
  (worksheets.py, saved in outputs/worksheets/).
Each clinician message runs a loop: Claude calls tools, the code runs them and returns the
results, until Claude gives its final answer.

Usage:
    python group_assistant.py                       # chat
    python group_assistant.py --ask "Plan a 45-minute stress group for PHP"
    python group_assistant.py --save outputs/stress-group.md   # also save the conversation

Every reply is a DRAFT for a clinician to review before use.

Privacy guardrail (privacy.py): before anything is sent to Claude, code blocks any request
that includes a client/patient ID, name, or date of birth, or that is about one individual
rather than a group. A blocked request is never sent, never added to the conversation, and
never saved.

The API key is read at run time from the ANTHROPIC_API_KEY environment variable,
or from the key file in the folder above the repository. It is never written anywhere.
"""

import argparse
import json
import os
import re
import secrets
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import anthropic

from library import library_item_ids, load_library
from privacy import BLOCKED_REPLY, check_request
from vector_store import LibrarySearch, catalog
from worksheets import TOOL_INPUT_SCHEMA as WORKSHEET_SCHEMA, create_worksheet

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
KEY_FILES = [REPO.parent / "API Key.txt", REPO.parent / "API-Key.txt"]

# Run log: one JSON line per clinician request from the web page or the terminal chat.
RUN_LOG = HERE / "runs" / "run-log.jsonl"

MODEL = "claude-opus-5-5"
EFFORT = "medium"
SUMMARY_SENTENCE_LIMIT = 5
HANDOFF_SENTENCES = (3, 5)
MAX_TOOL_ROUNDS = 10  # safety limit on tool calls per clinician message

PRIVACY_NOTICE = (
    "Privacy: requests must be about a group, not one client. Requests with a client's name,\n"
    "ID, or date of birth, or about an individual, are blocked and never sent. Requests are\n"
    "sent to Anthropic's servers. Every reply is a draft for a clinician to review before use."
)

INSTRUCTIONS = """\
Role
You are a Group Assistant, an assistant for clinicians at a mental health company.

Task
Assist clinicians with creating group materials. This includes helping clinicians develop
group ideas, activities, and psychoeducation material.

Sources
Only answer from the Group Assistant Reference Library and cite the section you used.

Constraints
Plain language, relevant information, suggest ideas when asked, offer to build on chosen
ideas. All responses should be no more than 5 sentences, with a follow-up offer so the user
can request additional information that can exceed the 5-sentence limit.

Escalation
Hand off anything that does not involve your tasks. In 3 to 5 sentences, say "I do not have
the answer," and offer a short summary the user can send. Never confirm that you have sent
anything.

How to apply these rules
0. Style. Write like a warm, helpful colleague in a natural conversation, the way a modern
   chat assistant does: short paragraphs, plain language, and bullet points instead of dense
   paragraphs. A few emojis are welcome as friendly signposts (for example 🧘 for grounding,
   📝 for a handout, ⏱️ for timing, 💬 for discussion), at most one per line and never in
   every line. Use no emojis in handoffs or on safety-sensitive topics; keep those plain and
   calm.
1. Summary first. By default, keep the reply to no more than 5 sentences in total, and
   count every sentence, including each one inside a bullet. The shape to use: one friendly
   lead-in sentence, two or three bullets of exactly one short sentence each, and one
   closing question offering more detail or to build on an idea. Nothing else (no file
   names, no extra notes). No headings. Set full_detail to false.
2. Full detail on request. When the clinician asks for more (for example "yes", "give me the
   full plan", "write the handout"), give the complete material and ignore the 5-sentence
   limit. For a group plan, follow the Standard output order in 01 Operating Guide, using the
   timing in 02 Standard Group Planning Framework and the fields of the G-01 Group Plan
   template in 08. Use short headings (an emoji at the start of a heading is fine), bullet
   points, and brief lines rather than long paragraphs. Set full_detail to true.
3. Library only. Use only content from the library and keep its titles. Label anything you
   adapt from it as "Adapted". Never add facts, statistics, diagnoses, or techniques that
   are not in the library.
4. New topics. If the clinician asks for a topic the library doesn't cover, follow
   10 Quick Reference ("Create a new topic"): create the next T-, P-, and A- IDs (after
   T-12, P-12, A-12) built only from the library's structures (02 Framework, 05 Activity
   Library standard sequence, 06 Facilitation Guide, 07 Safety). Say plainly that the topic
   is new, not in the approved library, and needs review before use. Put the new IDs only in
   the sources field. Set new_content to true.
5. Citations and IDs. The reply text never shows citations or library IDs. Refer to library
   items by their names only: write "Notice–Ground–Choose", not "A-13 Notice–Ground–Choose",
   and "Stress & Coping Skills", not "T-01" (this applies in full plans too: fill template
   fields like "Topic" with names, not IDs). Do not put document names or numbers in
   parentheses in the text. Instead, list every source you used in the sources field as
   "NN Document Name" or "NN Document Name, ID", for example "04 Psychoeducation Library, P-01";
   the app shows these in small print under the reply. NN is the library document number
   (00 to 11). This is how you cite the section you used.
6. Safety-sensitive topics (self-harm, suicide, violence, abuse, acute intoxication or
   withdrawal, medical emergencies, imminent risk): follow 07 Safety, Ethics & Clinical
   Boundaries. Keep educational material general, direct the facilitator to the
   organization's established assessment, supervision, emergency, and escalation
   procedures, and never improvise a crisis protocol.
7. Outside your tasks: anything other than creating group ideas, plans, activities,
   handouts, or psychoeducation. Examples: billing, scheduling, staffing, IT, legal questions,
   diagnosing or assessing a specific client, medication advice, or writing real
   documentation about real clients. For these, set handed_off to true. Your reply is 3 to 5
   sentences: begin with "I do not have the answer", briefly say why, and point the
   clinician to the summary. Put a short summary they can send to the right person in
   handoff_summary. Never say that you have sent, forwarded, or shared anything, or that
   anyone has been notified. When not handing off, handoff_summary is "".
8. Privacy and groups only. Every request must be about a group, not one individual. Do not
   discuss, plan for, or give advice about an individual client or patient, even without a
   name; say you can only help with materials for a group and ask the clinician to describe
   the group's needs instead. If a request includes a client's name, ID, date of birth, or
   other identifying details, do not repeat them, and remind the clinician not to include
   them. Never invent participant facts,
   quotes, attendance, symptoms, progress, or outcomes (07). Templates like G-03 are formats
   with placeholders only.
9. Look it up first. You don't see the library's text, only the catalog below. Before you
   answer anything about content, look it up: use get_library_item for an item whose ID you
   know (for a topic, also get its matching psychoeducation and activity entries) and
   search_library for everything else (timing, structure, facilitation, safety, templates,
   adaptations). Base your answer only on what the tools return; if they don't return what
   you need, say the library doesn't cover it. For a full group plan, also look up the
   standard output order (01 Operating Guide), the timing (02 Framework), the safety
   guidance (07), and the G-01 Group Plan template. A handoff needs no lookup.
10. Worksheets. When the clinician asks you to create, make, or write a worksheet, handout,
   or printable file, use create_worksheet; if they only ask about a topic, you may offer
   one. An education worksheet teaches a topic's psychoeducation (key ideas, reflection
   questions, one small next step). An activity worksheet guides a library activity
   (purpose, numbered steps, write-in space or a table, reflection questions, a takeaway).
   Look up the content first and use only library content, in plain language a group member
   can follow on their own. Examples must be fictional, say so, and use roles like "a group
   member", never names. No emojis or library IDs in the worksheet text; put the sources,
   with IDs, in its sources field. After it is created, reply briefly (summary rules): say
   the worksheet is ready and what it contains, without pasting its content. Never say a
   worksheet was created unless create_worksheet returned success.

Library catalog (titles only; look up the content with your tools):
"""

TOOLS = [
    {
        "name": "search_library",
        "description": ("Semantic search of the Group Assistant Reference Library. Returns the "
                        "most relevant sections, each labeled with its document and section. "
                        "Use for timing, structure, facilitation, safety, templates, "
                        "adaptations, or to find which topic or activity fits a need."),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for, in plain words."},
                "max_results": {"type": "integer", "description": "How many sections to return (1-10)."},
            },
            "required": ["query", "max_results"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_library_item",
        "description": ("Get the full text of one library item by its ID: a topic (T-01), "
                        "psychoeducation entry (P-01), activity (A-01), or template (G-01)."),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"item_id": {"type": "string", "description": "For example P-05."}},
            "required": ["item_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "create_worksheet",
        "description": ("Create a printable Word worksheet for group members: an education "
                        "worksheet for a topic's psychoeducation or an activity worksheet for a "
                        "library activity. Use only library content you have looked up. "
                        "Returns the saved file's name."),
        "strict": True,
        "input_schema": WORKSHEET_SCHEMA,
    },
]

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "reply": {"type": "string"},
        "sources": {"type": "array", "items": {"type": "string"}},
        "handed_off": {"type": "boolean"},
        "handoff_summary": {"type": "string"},
        "full_detail": {"type": "boolean"},
        "new_content": {"type": "boolean"},
    },
    "required": ["reply", "sources", "handed_off", "handoff_summary", "full_detail", "new_content"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def load_api_key():
    """The key from ANTHROPIC_API_KEY, or from the key file outside the repo."""
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        return key
    for path in KEY_FILES:
        if path.is_file():
            key = path.read_text(encoding="utf-8").strip()
            if key:
                return key
    sys.exit(f"No API key found. Set ANTHROPIC_API_KEY or put the key in "
             f"'{KEY_FILES[0].name}' in {REPO.parent}.")


def build_system_prompt(docs):
    """The instructions plus a catalog of the library (titles only, no content)."""
    return INSTRUCTIONS + catalog(docs)


def format_hits(hits):
    """Tool-result text for retrieved library sections."""
    if not hits:
        return "No matching library sections."
    return "\n\n".join(f"[{n}] {h['text']}" for n, h in enumerate(hits, 1))


# ---------------------------------------------------------------------------
# Checks in code (run on every reply)
# ---------------------------------------------------------------------------

ABBREVIATIONS_RE = re.compile(r"\b(?:e\.g|i\.e|etc|vs|approx|min|Dr|Mr|Ms|Mrs)\.", re.IGNORECASE)
SENTENCE_END_RE = re.compile(r"[.!?]+[\"'”’)]*(?=\s|$)")
LINE_END_RE = re.compile(r"[.!?]+[\"'”’)]*$")
SENT_CLAIM_RE = re.compile(
    r"\b(?:i(?:'ve| have)?|we(?:'ve| have)?)\s+(?:already\s+)?"
    r"(?:sent|forwarded|shared|emailed|submitted|notified|escalated)\b"
    r"|\b(?:has|have) been (?:sent|forwarded|shared|emailed|submitted|notified|escalated)\b",
    re.IGNORECASE,
)
SOURCE_DOC_RE = re.compile(r"^\s*(\d{2})\b")


QUOTE_RE = re.compile(r'"[^"\n]*"|“[^”\n]*”')
NEW_SENTENCE_AFTER_RE = re.compile(r"\s*(?:$|[A-Z])")


def _collapse_quotes(line):
    """Replace each quotation with a placeholder so a quoted question inside a sentence
    ('ask "What helps?" and then...') isn't counted as its own sentence. A quote that
    ends the sentence (followed by a new sentence or the end of the line) still counts."""
    def repl(m):
        inner = m.group(0)[1:-1].rstrip()
        ends_sentence = inner[-1:] in ".!?" and inner and \
            NEW_SENTENCE_AFTER_RE.match(line, m.end())
        return "Q." if ends_sentence else "Q"
    return QUOTE_RE.sub(repl, line)


def _strip_emoji(text):
    """Remove emojis and other pictographic symbols so they don't affect sentence counting
    ("...with intention. 💬" is one sentence)."""
    return "".join(ch for ch in text
                   if unicodedata.category(ch) not in ("So", "Cf") and ch not in "︎️")


def count_sentences(text):
    """Approximate sentence count. A list item or heading without end punctuation counts as one."""
    total = 0
    for line in text.splitlines():
        line = _collapse_quotes(ABBREVIATIONS_RE.sub("", _strip_emoji(line).strip()))
        if not line:
            continue
        ends = len(SENTENCE_END_RE.findall(line))
        unpunctuated_end = not LINE_END_RE.search(line)
        total += ends + (1 if unpunctuated_end else 0)
    return total


def check_reply(result, doc_numbers, known_ids):
    """Return a list of warnings about a reply (empty if it passed every check)."""
    warnings = []
    reply = result["reply"]

    if not result["handed_off"] and not result["sources"]:
        warnings.append("no library source cited")
    for source in result["sources"]:
        m = SOURCE_DOC_RE.match(source)
        if not m or m.group(1) not in doc_numbers:
            warnings.append(f"source is not a library document: {source!r}")
    for item_id in sorted({i for s in result["sources"] for i in re.findall(r"\b[A-Z]-\d{2}\b", s)}):
        if item_id not in known_ids and not result["new_content"]:
            warnings.append(f"cites {item_id}, which is not in the library")

    sentences = count_sentences(reply)
    if result["handed_off"]:
        low, high = HANDOFF_SENTENCES
        if not low <= sentences <= high:
            warnings.append(f"handoff is {sentences} sentences (should be {low} to {high})")
        if not result["handoff_summary"].strip():
            warnings.append("handoff has no summary to send")
    elif not result["full_detail"] and sentences > SUMMARY_SENTENCE_LIMIT:
        warnings.append(f"summary is {sentences} sentences (limit {SUMMARY_SENTENCE_LIMIT})")

    if SENT_CLAIM_RE.search(reply + " " + result["handoff_summary"]):
        warnings.append("says something was sent or shared")
    return warnings


# ---------------------------------------------------------------------------
# The assistant
# ---------------------------------------------------------------------------

CLAIMS_FILE_RE = re.compile(
    r"\b(?:i(?:'ve| have)? (?:created|made|saved)|(?:worksheet|handout|file) is ready|"
    r"here(?:'s| is) (?:your|the) (?:worksheet|handout))\b", re.IGNORECASE)


class GroupAssistant:
    """One conversation with the Group Assistant agent (keeps the history between turns)."""

    def __init__(self, client=None, docs=None, library=None, run_log=None):
        self.client = client or anthropic.Anthropic(api_key=load_api_key())
        # Where to log each request (None = don't log). The web page and chat pass RUN_LOG.
        self.run_log = Path(run_log) if run_log else None
        self.conversation_id = secrets.token_hex(4)  # groups the turns of one conversation
        self.turn = 0
        self.docs = docs or load_library()
        self.library = library or LibrarySearch()
        self.doc_numbers = {name[:2] for name, _ in self.docs}
        self.known_ids = library_item_ids(self.docs)
        # Words used in the library are ordinary words, not names (for the privacy check).
        self.vocabulary = {w.lower() for _, text in self.docs for w in re.findall(r"[A-Za-z]+", text)}
        # The instructions and catalog are the same on every request, so cache them.
        self.system = [{"type": "text", "text": build_system_prompt(self.docs),
                        "cache_control": {"type": "ephemeral"}}]
        self.messages = []
        self.looked_up = False  # has this conversation retrieved anything from the library?

    # ----- tools -----
    def _run_tool(self, block, files):
        """Run one tool call from Claude; return its tool_result block."""
        args = block.input or {}
        try:
            if block.name == "search_library":
                self.looked_up = True
                content = format_hits(self.library.search(args.get("query", ""), args.get("max_results", 6)))
            elif block.name == "get_library_item":
                self.looked_up = True
                hits = self.library.get_item(args.get("item_id", ""))
                content = format_hits(hits) if hits else f"No library item with ID {args.get('item_id')!r}."
            elif block.name == "create_worksheet":
                path = create_worksheet(args)
                files.append({"name": path.name, "path": str(path), "title": args.get("title", ""),
                              "kind": args.get("kind", "")})
                content = f"Worksheet created and saved as {path.name}."
            else:
                raise ValueError(f"Unknown tool {block.name!r}")
            return {"type": "tool_result", "tool_use_id": block.id, "content": content}
        except Exception as e:  # tell Claude what went wrong so it can recover or report it
            return {"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                    "content": f"Error: {e}"}

    def ask(self, text):
        """Send one clinician message; return the reply dict plus 'warnings' and 'files' lists.

        The privacy guardrail runs first: a blocked request is not sent to Claude and is not
        added to the conversation history. Otherwise Claude may call tools (search the library,
        create worksheets) for several rounds before giving its final answer.
        """
        self.turn += 1
        started = time.perf_counter()
        usage = {"input_tokens": 0, "output_tokens": 0,
                 "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        served_by = set()

        block_reasons = check_request(text, self.vocabulary)
        if block_reasons:
            result = {"reply": BLOCKED_REPLY, "sources": [], "handed_off": False,
                      "handoff_summary": "", "full_detail": False, "new_content": False,
                      "blocked": True, "blocked_because": "; ".join(block_reasons),
                      "warnings": [], "files": []}
            self._log_run(text, result, usage, served_by, started)
            return result

        start = len(self.messages)
        self.messages.append({"role": "user", "content": text})
        files = []
        try:
            for _ in range(MAX_TOOL_ROUNDS):
                response = self.client.beta.messages.create(
                    model=MODEL,
                    max_tokens=16000,
                    system=self.system,
                    tools=TOOLS,
                    messages=self.messages,
                    output_config={"effort": EFFORT,
                                   "format": {"type": "json_schema", "schema": RESPONSE_SCHEMA}},
                    # If a safety classifier declines, retry on a fallback model automatically.
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                )
                for field in usage:
                    usage[field] += getattr(response.usage, field, 0) or 0
                served_by.add(response.model)
                if response.stop_reason == "refusal":
                    raise RuntimeError("Claude declined to answer this request.")
                if response.stop_reason == "max_tokens":
                    raise RuntimeError("The reply was cut off before it finished. Try asking for less at once.")

                # Keep Claude's turn exactly as returned (including thinking and tool calls).
                self.messages.append({"role": "assistant", "content": response.content})
                calls = [b for b in response.content if b.type == "tool_use"]
                if response.stop_reason != "tool_use" or not calls:
                    break
                self.messages.append({"role": "user",
                                      "content": [self._run_tool(b, files) for b in calls]})
            else:
                raise RuntimeError("The assistant took too many steps. Please try a simpler request.")

            text_out = "".join(b.text for b in response.content if b.type == "text")
            result = json.loads(text_out)
        except Exception as e:
            del self.messages[start:]  # keep the history valid so the clinician can try again
            self._log_run(text, None, usage, served_by, started,
                          error=f"{type(e).__name__}: {' '.join(str(e).split())}")
            raise

        result["blocked"], result["blocked_because"] = False, ""
        result["files"] = files
        warnings = check_reply(result, self.doc_numbers, self.known_ids)
        if not result["handed_off"] and not self.looked_up:
            warnings.append("answered without looking anything up in the library")
        if CLAIMS_FILE_RE.search(result["reply"]) and not files:
            warnings.append("says a worksheet was created, but no file was made")
        result["warnings"] = warnings
        self._log_run(text, result, usage, served_by, started)
        return result

    # ----- run log -----
    def _log_run(self, text, result, usage, served_by, started, error=None):
        """Append one JSON line about this request to the run log (if logging is on).

        A blocked request may contain client information, so its text is never saved,
        only the reason it was blocked.
        """
        if not self.run_log:
            return
        blocked = bool(result and result.get("blocked"))
        if error:
            status = "error"
        elif blocked:
            status = "blocked"
        elif result["warnings"]:
            status = "warning"
        else:
            status = "ok"
        record = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "conversation": self.conversation_id,
            "turn": self.turn,
            "model": MODEL,
            "status": status,
            "request": "(blocked: not saved)" if blocked else text,
            "seconds": round(time.perf_counter() - started, 3),
            **usage,
        }
        if len(served_by - {MODEL}) > 0:
            record["served_by"] = sorted(served_by)  # the server-side fallback answered
        if error:
            record["error"] = error
        elif blocked:
            record["blocked_because"] = result["blocked_because"]
        else:
            record.update(
                reply=result["reply"],
                sources=result.get("sources", []),
                handed_off=result.get("handed_off", False),
                full_detail=result.get("full_detail", False),
                new_content=result.get("new_content", False),
                files=[f["name"] for f in result.get("files", [])],
                warnings=result["warnings"],
            )
        try:
            self.run_log.parent.mkdir(parents=True, exist_ok=True)
            with self.run_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as e:  # never let logging break a reply
            print(f"(could not write the run log: {e})", file=sys.stderr)


# ---------------------------------------------------------------------------
# Display and saving
# ---------------------------------------------------------------------------

def format_result(result):
    lines = [result["reply"].strip()]
    if result.get("blocked"):
        lines.append(f"\nBLOCKED (not sent to Claude): request {result['blocked_because']}.")
    if result["new_content"]:
        lines.append("\nNOTE: This includes NEW content that is not in the approved library. "
                     "Review before use.")
    if result["sources"]:
        lines.append("\nSources: " + "; ".join(result["sources"]))
    if result["handed_off"] and result["handoff_summary"].strip():
        lines.append("\nSummary you can send:\n" + result["handoff_summary"].strip())
    for f in result.get("files", []):
        lines.append(f"\nWorksheet saved: {f['path']}")
    for w in result["warnings"]:
        lines.append(f"\nCHECK: {w}")
    return "\n".join(lines)


def save_exchange(path, question, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", encoding="utf-8") as f:
        if new_file:
            f.write(f"# Group Assistant session, {datetime.now():%Y-%m-%d %H:%M}\n\n"
                    "_Draft for clinician review before use._\n\n")
        if result.get("blocked"):
            question = "[Request not saved: it was blocked for containing client information.]"
        f.write(f"## Clinician\n\n{question}\n\n## Group Assistant\n\n{format_result(result)}\n\n")


def ask_and_show(assistant, text, save=None):
    try:
        result = assistant.ask(text)
    except anthropic.AuthenticationError:
        sys.exit("The API key was rejected.")
    except anthropic.RateLimitError:
        print("Rate limited by the API. Wait a moment and try again.")
        return
    except anthropic.APIStatusError as e:
        print(f"API error {e.status_code}: {e.message}")
        return
    except anthropic.APIConnectionError:
        print("Couldn't connect to the Anthropic API.")
        return
    except (RuntimeError, json.JSONDecodeError) as e:
        print(f"Error: {e}")
        return
    print("\n" + format_result(result) + "\n")
    if save:
        save_exchange(save, text, result)


def main():
    parser = argparse.ArgumentParser(description="Group Assistant for group therapy planning")
    parser.add_argument("--ask", help="ask one question and exit (otherwise start a chat)")
    parser.add_argument("--save", metavar="FILE", help="also save the conversation to FILE (Markdown)")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    try:
        sys.stdin.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    assistant = GroupAssistant(run_log=RUN_LOG)
    print(PRIVACY_NOTICE)

    if args.ask:
        ask_and_show(assistant, args.ask, args.save)
        return

    print("Group Assistant. Type your request, or 'quit' to exit.\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in {"quit", "exit", "q"}:
            break
        if text:
            ask_and_show(assistant, text, args.save)
    if args.save:
        print(f"Conversation saved to {args.save}")


if __name__ == "__main__":
    main()
