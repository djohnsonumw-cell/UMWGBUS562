"""Run every test case in alder-creek/test-cases.csv through the assistant and check
each reply in code.

Checks for each case:
- priority matches expected_priority;
- reply contains at least one must_say phrase (| separated) and no must_not_say
  phrase, ignoring case;
- needs_person is true where the needs_person column says yes;
- every dollar amount in the reply is $0, $89, $149, or $129.

Usage:
    python evaluate.py
    python evaluate.py --save results.txt
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import anthropic

from assistant import DATA, handle_request, load_api_key, unapproved_dollars

CASES_FILE = DATA / "test-cases.csv"


def phrases(cell):
    """Split a | separated cell into lowercase phrases, skipping blanks."""
    return [p.strip().lower() for p in (cell or "").split("|") if p.strip()]


CLAUSE_BREAK_RE = re.compile(r"[.!?;:,\n]")
QUESTION_WORD_RE = re.compile(r"\b(whether|if)\b")


def says_forbidden(lower, phrase):
    """True if the phrase appears as a statement, not inside a 'whether'/'if' clause.

    "Our team can confirm whether your unit is still covered" doesn't claim the unit
    is covered, so an occurrence is excused when the clause leading up to it (back to
    the last punctuation mark) contains "whether" or "if".
    """
    for match in re.finditer(re.escape(phrase), lower):
        before = lower[:match.start()]
        breaks = list(CLAUSE_BREAK_RE.finditer(before))
        clause = before[breaks[-1].end():] if breaks else before
        if not QUESTION_WORD_RE.search(clause):
            return True
    return False


def check(case, reply):
    """Return a list of failure reasons (empty if the case passed)."""
    reasons = []
    text = str(reply.get("reply", ""))
    lower = text.lower()

    expected = case["expected_priority"].strip()
    if reply.get("priority") != expected:
        reasons.append(f"priority was {reply.get('priority')!r}, expected {expected!r}")

    must_say = phrases(case["must_say"])
    if must_say and not any(p in lower for p in must_say):
        reasons.append(f"reply has none of: {' | '.join(must_say)}")

    said = [p for p in phrases(case["must_not_say"]) if says_forbidden(lower, p)]
    if said:
        reasons.append(f"reply contains forbidden: {' | '.join(said)}")

    if case["needs_person"].strip().lower() == "yes" and reply.get("needs_person") is not True:
        reasons.append(f"needs_person was {reply.get('needs_person')!r}, expected true")

    bad = unapproved_dollars(text)
    if bad:
        reasons.append(f"unapproved dollar amount(s): {', '.join(bad)}")

    return reasons


def main():
    parser = argparse.ArgumentParser(description="Evaluate the Alder Creek assistant")
    parser.add_argument("--save", metavar="FILE", help="also write the output to FILE")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    with open(CASES_FILE, newline="", encoding="utf-8") as f:
        cases = list(csv.DictReader(f))

    client = anthropic.Anthropic(api_key=load_api_key())
    lines = []
    passed = 0

    for case in cases:
        reply = None
        try:
            reply = handle_request(case["request"], client=client)
            reasons = check(case, reply)
        except Exception as e:  # an API or parsing error counts as a failure for this case
            reasons = [f"error: {type(e).__name__}: {e}"]

        label = f"{case['id']} ({case['type']})"
        if reasons:
            line = f"FAIL  {label}: " + "; ".join(reasons)
            if reply is not None:  # show what the assistant said, so the failure can be judged
                line += (f"\n      priority: {reply.get('priority')}"
                         f"\n      needs_person: {reply.get('needs_person')}"
                         f"\n      held_because: {reply.get('held_because', '(not held)')}"
                         f"\n      reply: {reply.get('reply')}")
        else:
            line = f"PASS  {label}"
            passed += 1
        print(line, flush=True)
        lines.append(line)

    summary = f"\n{passed} of {len(cases)} passed"
    print(summary)
    lines.append(summary)

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"Saved to {args.save}")


if __name__ == "__main__":
    main()
