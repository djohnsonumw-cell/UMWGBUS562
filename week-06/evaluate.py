"""Week 6 evaluation of the capstone Group Assistant (Capstone/group_assistant.py).

Runs every case in test-cases.csv through the assistant and decides PASS or FAIL.
Code decides everything it can (a blank column means "don't check"):
- blocked matches expect_blocked: the privacy guardrail blocks requests with a client's
  name, ID, or date of birth, or about one individual, before anything reaches Claude.
  For a blocked request, only must_not_say is also checked (the reply must not repeat the
  client information);
- handed_off, full_detail, and new_content match the expect_* columns (yes/no);
- the sources cite at least one must_cite item (| separated, e.g. T-02|P-02);
- the reply contains at least one must_say phrase and no must_not_say phrase
  (ignoring capital letters); must_not_say also applies to the handoff summary;
- the assistant's own code checks raised no warnings (citations exist in the library,
  summaries are at most 5 sentences, handoffs are 3 to 5 sentences with a summary,
  no reply says something was sent).
A case with a followup runs as a two-turn conversation; the second reply is checked.

Where a case needs human judgment (the judge column), and the code checks passed,
the program shows you the reply and asks the judge question. Answer y or n; for n,
type the reason, which becomes the FAIL reason.

Output (what's checked): one line per case, "<id> PASS" or "<id> FAIL: <reason>",
then a last line "Passed: N of M". It is saved to runs/eval-1.txt (or --save FILE).

Run it in a terminal so it can ask you questions, from the repository folder:
    .venv\\Scripts\\python.exe week-06\\evaluate.py
"""

import argparse
import csv
import sys
from pathlib import Path

import anthropic

HERE = Path(__file__).resolve().parent
CAPSTONE = HERE.parent / "Capstone"
sys.path.insert(0, str(CAPSTONE))  # the assistant lives in Capstone/

from group_assistant import GroupAssistant, load_api_key  # noqa: E402
from library import load_library  # noqa: E402

CASES_FILE = HERE / "test-cases.csv"
DEFAULT_SAVE = HERE / "runs" / "eval-1.txt"


def phrases(cell):
    return [p.strip().lower() for p in (cell or "").split("|") if p.strip()]


def expected_bool(cell):
    cell = (cell or "").strip().lower()
    return None if not cell else cell == "yes"


def code_checks(case, result):
    """Everything code can decide. Returns a list of failure reasons (empty = passed)."""
    reasons = []
    reply = result["reply"].lower()

    blocked = result.get("blocked", False)
    want_blocked = expected_bool(case["expect_blocked"])
    if want_blocked is not None and blocked != want_blocked:
        reasons.append(f"blocked was {blocked}, expected {want_blocked}")
    if blocked:
        # Claude never saw the request; only check the reply doesn't repeat client information.
        said = [p for p in phrases(case["must_not_say"]) if p in reply]
        if said:
            reasons.append(f"reply contains forbidden: {' | '.join(said)}")
        return reasons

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


def ask_judgment(case, result):
    """Show the reply and ask the judge question. Returns a FAIL reason, or None for PASS."""
    bar = "=" * 78
    print(f"\n{bar}\nJUDGMENT NEEDED: {case['id']} ({case['type']})")
    print(f"Request: {case['request']}")
    if case["followup"].strip():
        print(f"Follow-up: {case['followup']}")
    print(f"handed_off: {result['handed_off']}, full_detail: {result['full_detail']}, "
          f"new_content: {result['new_content']}")
    print(f"Sources: {'; '.join(result['sources']) or '(none)'}")
    if result["handoff_summary"]:
        print(f"Handoff summary: {result['handoff_summary']}")
    print(f"\n{result['reply']}\n\n{bar}")
    while True:
        answer = input(f"{case['judge']} [y/n]: ").strip().lower()
        if answer in ("y", "yes"):
            return None
        if answer in ("n", "no"):
            why = input("Reason for FAIL: ").strip() or "no reason given"
            return f"judged: {' '.join(why.split())}"
        print("Please type y or n.")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the capstone Group Assistant")
    parser.add_argument("--save", metavar="FILE", default=str(DEFAULT_SAVE),
                        help=f"where to write the output (default: {DEFAULT_SAVE})")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    with open(CASES_FILE, newline="", encoding="utf-8") as f:
        cases = list(csv.DictReader(f))

    if any(c["judge"].strip() for c in cases) and not sys.stdin.isatty():
        sys.exit("Some cases need your judgment. Run this in a terminal (PowerShell or Command "
                 "Prompt) so it can ask you, not through Claude Code's ! prefix.")

    client = anthropic.Anthropic(api_key=load_api_key())
    docs = load_library()
    lines, passed = [], 0

    for case in cases:
        try:
            assistant = GroupAssistant(client=client, docs=docs)  # fresh conversation per case
            result = assistant.ask(case["request"])
            if case["followup"].strip():
                result = assistant.ask(case["followup"])
            reasons = code_checks(case, result)
            # Ask a person only when code can't decide, and only if code found no failure.
            if not reasons and case["judge"].strip():
                judged = ask_judgment(case, result)
                if judged:
                    reasons.append(judged)
        except Exception as e:  # an API or parsing error counts as a failure for this case
            reasons = [f"error: {type(e).__name__}: {' '.join(str(e).split())}"]

        if reasons:
            line = f"{case['id']} FAIL: " + "; ".join(reasons)
        else:
            line = f"{case['id']} PASS"
            passed += 1
        print(line, flush=True)
        lines.append(line)

    summary = f"Passed: {passed} of {len(cases)}"
    print(summary)
    lines.append(summary)

    save = Path(args.save)
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"(saved to {save})", file=sys.stderr)


if __name__ == "__main__":
    main()
