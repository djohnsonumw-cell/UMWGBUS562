"""Group Assistant: helps clinicians prepare group therapy plans, handouts, and activities.

Answers only from the Group Assistant Reference Library in reference-library/.
The whole library (about 7,000 tokens) is sent to Claude with every request, so
each answer can draw on and cite any part of it.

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
import sys
from datetime import datetime
from pathlib import Path

import anthropic

from library import library_item_ids, load_library
from privacy import BLOCKED_REPLY, check_request

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
KEY_FILES = [REPO.parent / "API Key.txt", REPO.parent / "API-Key.txt"]

MODEL = "claude-opus-5-5"
EFFORT = "medium"
SUMMARY_SENTENCE_LIMIT = 5
HANDOFF_SENTENCES = (3, 5)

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
Only answer from the Group Assistant Reference Library below and cite the section you used.

Constraints
Plain language, relevant information, suggest ideas when asked, offer to build on chosen
ideas. All responses should be no more than 5 sentences, with a follow-up offer so the user
can request additional information that can exceed the 5-sentence limit.

Escalation
Hand off anything that does not involve your tasks. In 3 to 5 sentences, say "I do not have
the answer," and offer a short summary the user can send. Never confirm that you have sent
anything.

How to apply these rules
1. Summary first. By default, reply in no more than 5 sentences of plain prose, with no
   headings or lists. The 5 sentences include your closing offer to give more detail or to
   build on an idea. Set full_detail to false.
2. Full detail on request. When the clinician asks for more (for example "yes", "give me the
   full plan", "write the handout"), give the complete material and ignore the 5-sentence
   limit. For a group plan, follow the Standard output order in 01 Operating Guide, using the
   timing in 02 Standard Group Planning Framework and the G-01 Group Plan template in 08.
   Headings and lists are fine here. Set full_detail to true.
3. Library only. Use only content from the library. Preserve its IDs and titles (T-, P-, A-,
   G-). Label anything you adapt from it as "Adapted". Never add facts, statistics,
   diagnoses, or techniques that are not in the library.
4. New topics. If the clinician asks for a topic the library doesn't cover, follow
   10 Quick Reference ("Create a new topic"): create the next T-, P-, and A- IDs (after
   T-12, P-12, A-12) built only from the library's structures (02 Framework, 05 Activity
   Library standard sequence, 06 Facilitation Guide, 07 Safety). Say plainly that the topic
   is new, not in the approved library, and needs review before use. Set new_content to true.
5. Citations. Cite inline in plain parentheses, for example (03 Topic Library, T-01) or
   (02 Standard Group Planning Framework). Also list every source in the sources field as
   "NN Document Name" or "NN Document Name, ID", for example "04 Psychoeducation Library, P-01".
   NN is the library document number (00 to 11).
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

The Group Assistant Reference Library follows. Each document is in a <document> tag.
"""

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
    parts = [INSTRUCTIONS]
    for name, text in docs:
        parts.append(f'<document name="{name}">\n{text}\n</document>')
    return "\n\n".join(parts)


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


def count_sentences(text):
    """Approximate sentence count. A list item or heading without end punctuation counts as one."""
    total = 0
    for line in text.splitlines():
        line = _collapse_quotes(ABBREVIATIONS_RE.sub("", line.strip()))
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

class GroupAssistant:
    """One conversation with the Group Assistant (keeps the history between turns)."""

    def __init__(self, client=None, docs=None):
        self.client = client or anthropic.Anthropic(api_key=load_api_key())
        self.docs = docs or load_library()
        self.doc_numbers = {name[:2] for name, _ in self.docs}
        self.known_ids = library_item_ids(self.docs)
        # Words used in the library are ordinary words, not names (for the privacy check).
        self.vocabulary = {w.lower() for _, text in self.docs for w in re.findall(r"[A-Za-z]+", text)}
        # The library is the same on every request, so cache it.
        self.system = [{"type": "text", "text": build_system_prompt(self.docs),
                        "cache_control": {"type": "ephemeral"}}]
        self.messages = []

    def ask(self, text):
        """Send one clinician message; return the reply dict plus a 'warnings' list.

        The privacy guardrail runs first: a blocked request is not sent to Claude and is not
        added to the conversation history.
        """
        block_reasons = check_request(text, self.vocabulary)
        if block_reasons:
            return {"reply": BLOCKED_REPLY, "sources": [], "handed_off": False,
                    "handoff_summary": "", "full_detail": False, "new_content": False,
                    "blocked": True, "blocked_because": "; ".join(block_reasons), "warnings": []}

        self.messages.append({"role": "user", "content": text})
        try:
            response = self.client.beta.messages.create(
                model=MODEL,
                max_tokens=16000,
                system=self.system,
                messages=self.messages,
                output_config={"effort": EFFORT,
                               "format": {"type": "json_schema", "schema": RESPONSE_SCHEMA}},
                # If a safety classifier declines, retry on a fallback model automatically.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except Exception:
            self.messages.pop()  # keep the history valid so the clinician can try again
            raise

        if response.stop_reason == "refusal":
            self.messages.pop()
            raise RuntimeError("Claude declined to answer this request.")
        if response.stop_reason == "max_tokens":
            self.messages.pop()
            raise RuntimeError("The reply was cut off before it finished. Try asking for less at once.")

        self.messages.append({"role": "assistant", "content": response.content})
        text_out = "".join(b.text for b in response.content if b.type == "text")
        result = json.loads(text_out)
        result["blocked"], result["blocked_because"] = False, ""
        result["warnings"] = check_reply(result, self.doc_numbers, self.known_ids)
        return result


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

    assistant = GroupAssistant()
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
