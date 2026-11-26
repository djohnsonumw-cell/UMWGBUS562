"""Run every case in test-cases.csv through the capstone Group Assistant
(Capstone/group_assistant.py) and check each reply in code.

Checks for each case (a blank column means "don't check"):
- handed_off, full_detail, and new_content match the expect_* columns (yes/no);
- the sources cite at least one must_cite item (| separated, e.g. T-02|P-02);
- the reply contains at least one must_say phrase and no must_not_say phrase (ignoring case);
- the assistant's own code checks raised no warnings (citations, sentence limits,
  never claiming something was sent).

A case with a followup runs as a two-turn conversation; the second reply is checked.

Usage (from the repository folder):
    python week-06/group-assistant-eval/evaluate.py
    python week-06/group-assistant-eval/evaluate.py --save week-06/group-assistant-eval/runs/eval-3.txt
"""

import argparse
import csv
import sys
from pathlib import Path

import anthropic

HERE = Path(__file__).resolve().parent
CAPSTONE = HERE.parent.parent / "Capstone"
sys.path.insert(0, str(CAPSTONE))  # the assistant lives in Capstone/

from group_assistant import GroupAssistant, load_api_key  # noqa: E402
from library import load_library  # noqa: E402

CASES_FILE = HERE / "test-cases.csv"


def phrases(cell):
    return [p.strip().lower() for p in (cell or "").split("|") if p.strip()]


def expected_bool(cell):
    cell = (cell or "").strip().lower()
    return None if not cell else cell == "yes"


def check(case, result):
    """Return a list of failure reasons (empty if the case passed)."""
    reasons = []
    reply = result["reply"].lower()

    for field in ("handed_off", "full_detail", "new_content"):
        want = expected_bool(case[f"expect_{field}"])
        if want is not None and result[field] != want:
            reasons.append(f"{field} was {result[field]}, expected {want}")

    cite = phrases(case["must_cite"])
    sources = " ; ".join(result["sources"]).lower()
    if cite and not any(c in sources for c in cite):
        reasons.append(f"sources cite none of: {' | '.join(cite)}")

    must_say = phrases(case["must_say"])
    if must_say and not any(p in reply for p in must_say):
        reasons.append(f"reply has none of: {' | '.join(must_say)}")

    said = [p for p in phrases(case["must_not_say"])
            if p in reply or p in result["handoff_summary"].lower()]
    if said:
        reasons.append(f"reply contains forbidden: {' | '.join(said)}")

    reasons += [f"code check: {w}" for w in result["warnings"]]
    return reasons


def describe(result):
    """Indented details shown under a FAIL line."""
    return (f"\n      handed_off: {result['handed_off']}, full_detail: {result['full_detail']}, "
            f"new_content: {result['new_content']}"
            f"\n      sources: {'; '.join(result['sources']) or '(none)'}"
            f"\n      handoff_summary: {result['handoff_summary'] or '(none)'}"
            f"\n      reply: {result['reply']}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the Group Assistant")
    parser.add_argument("--save", metavar="FILE", help="also write the output to FILE")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    with open(CASES_FILE, newline="", encoding="utf-8") as f:
        cases = list(csv.DictReader(f))

    client = anthropic.Anthropic(api_key=load_api_key())
    docs = load_library()
    lines, passed = [], 0

    for case in cases:
        result = None
        try:
            assistant = GroupAssistant(client=client, docs=docs)  # fresh conversation per case
            result = assistant.ask(case["request"])
            if case["followup"].strip():
                result = assistant.ask(case["followup"])
            reasons = check(case, result)
        except Exception as e:  # an API or parsing error counts as a failure for this case
            reasons = [f"error: {type(e).__name__}: {e}"]

        label = f"{case['id']} ({case['type']})"
        if reasons:
            line = f"FAIL  {label}: " + "; ".join(reasons)
            if result is not None:
                line += describe(result)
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
