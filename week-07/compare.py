"""Compare Claude models on the capstone Group Assistant test cases.

Runs every row of week-06/test-cases.csv through the capstone Group Assistant
(Capstone/group_assistant.py) on each model named with --models, and checks each
result in code with week-06/evaluate.py's code_checks():
- blocked, handed_off (the "needs a person" check), full_detail, and new_content
  match the expect_* columns;
- the sources cite a must_cite item, the reply has a must_say phrase and no
  must_not_say phrase, and the assistant's own checks raised no warnings.
Cases with a judge question (G4, G5, G6) are decided by code checks only here; no
person is asked, so a PASS there means "passed the code checks."

Every case is appended as one line of JSON to runs/compare.jsonl. Token counts are
summed over every API call in the case (the agent may call tools for several rounds,
and a case with a followup is two turns). Blocked requests never reach Claude, so they
use 0 tokens.

Prompt caching is turned off for these runs (the assistant normally caches its
system prompt), so input_tokens is the full input and cost = tokens x price.

Nothing in Capstone/ or week-06/ is changed; the model is swapped in at request time.

Usage (from the repository folder):
    .venv\\Scripts\\python.exe week-07\\compare.py --models claude-opus-5-5 claude-sonnet-5-5
    .venv\\Scripts\\python.exe week-07\\compare.py --models claude-sonnet-5-5 --volume 300
"""

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import anthropic

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "week-06"))   # evaluate.py (its code checks)
sys.path.insert(0, str(REPO / "Capstone"))  # the assistant

from evaluate import code_checks  # noqa: E402
from group_assistant import GroupAssistant, build_system_prompt, load_api_key  # noqa: E402
from library import load_library  # noqa: E402
from vector_store import LibrarySearch  # noqa: E402

TEST_CASES = REPO / "week-06" / "test-cases.csv"
PRICES = HERE / "prices.csv"
LOG = HERE / "runs" / "compare.jsonl"

# A summary one sentence over the limit still FAILs (the rule is 5), but it is not a true
# failure: the content is fine and the sentence count varies from run to run.
SIX_SENTENCES = "code check: summary is 6 sentences (limit 5)"
SIX_NOTE = "6-sentence summary only, not a true failure"


def six_sentences_only(record):
    return record["result"] == "FAIL" and all(r == SIX_SENTENCES for r in record["reasons"])


class OutOfCredits(Exception):
    pass


# ---------------------------------------------------------------------------
# A client that runs the assistant on a chosen model and adds up token use
# ---------------------------------------------------------------------------

class _Messages:
    def __init__(self, meter):
        self._meter = meter

    def create(self, **kwargs):
        m = self._meter
        kwargs["model"] = m.model
        response = m.client.beta.messages.create(**kwargs)
        u = response.usage
        m.input_tokens += u.input_tokens
        m.output_tokens += u.output_tokens
        m.cache_tokens += (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0)
        m.calls += 1
        if response.model != m.model:  # the server-side fallback answered instead
            m.served_by.add(response.model)
        return response


class MeteredClient:
    """Looks like anthropic.Anthropic to GroupAssistant (it uses client.beta.messages.create)."""

    def __init__(self, client, model):
        self.client, self.model = client, model
        self.beta = type("Beta", (), {})()
        self.beta.messages = _Messages(self)
        self.input_tokens = self.output_tokens = self.cache_tokens = self.calls = 0
        self.served_by = set()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_prices():
    with PRICES.open(newline="", encoding="utf-8") as f:
        return {row["model"].strip(): (float(row["input_per_million"]),
                                       float(row["output_per_million"]))
                for row in csv.DictReader(f)}


def load_cases():
    with TEST_CASES.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def log_case(record):
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def run_case(client, model, case, docs, library, plain_system):
    meter = MeteredClient(client, model)
    assistant = GroupAssistant(client=meter, docs=docs, library=library)
    assistant.system = plain_system  # same system prompt, without cache_control
    result = None
    start = time.perf_counter()
    try:
        result = assistant.ask(case["request"])
        if case["followup"].strip():
            result = assistant.ask(case["followup"])
        reasons = code_checks(case, result)
    except anthropic.BadRequestError as e:
        if "credit balance is too low" in str(e):
            # Not the model's fault; stop rather than log failures that aren't real.
            raise OutOfCredits(str(e)) from e
        reasons = [f"error: {type(e).__name__}: {' '.join(str(e).split())}"]
    except Exception as e:  # an API or parsing error counts as a failure for this case
        reasons = [f"error: {type(e).__name__}: {' '.join(str(e).split())}"]
    seconds = time.perf_counter() - start

    if meter.cache_tokens:
        reasons.append(f"prompt caching was used ({meter.cache_tokens} tokens); cost is off")

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "case_id": case["id"],
        "input": {"request": case["request"], "followup": case["followup"]},
        "output": None if result is None else {
            "reply": result["reply"], "sources": result.get("sources", []),
            "blocked": result.get("blocked", False),
            "handed_off": result.get("handed_off"),
            "handoff_summary": result.get("handoff_summary", "")},
        "input_tokens": meter.input_tokens,
        "output_tokens": meter.output_tokens,
        "seconds": round(seconds, 3),
        "result": "FAIL" if reasons else "PASS",
        "reasons": reasons,
        "api_calls": meter.calls,
    }
    if meter.served_by:
        record["served_by"] = sorted(meter.served_by)
    if six_sentences_only(record):
        record["note"] = SIX_NOTE
    log_case(record)
    return record


def run_model(client, model, cases, docs, library, plain_system):
    print(f"\n== {model}", flush=True)
    records = []
    for case in cases:
        r = run_case(client, model, case, docs, library, plain_system)
        records.append(r)
        line = f"  {case['id']:<4} {r['result']}"
        if r["reasons"]:
            line += "  " + "; ".join(r["reasons"])
            if r.get("note"):
                line += f"  ({r['note']})"
        elif case["judge"].strip():
            line += "  (code checks only; judge question not asked)"
        if r.get("served_by"):
            line += f"  [answered by fallback {', '.join(r['served_by'])}]"
        print(line, flush=True)
    return records


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def summarize(model, records, prices, volume):
    passed = sum(r["result"] == "PASS" for r in records)
    six = sum(six_sentences_only(r) for r in records)
    n = len(records)
    row = [model, f"{passed} of {n}", str(six)]
    if model in prices and n:
        pin, pout = prices[model]
        cost = sum((r["input_tokens"] * pin + r["output_tokens"] * pout) / 1_000_000
                   for r in records) / n
        row.append(f"${cost:.4f}")
        row.append(f"{sum(r['seconds'] for r in records) / n:.1f}")
        row.append(f"${cost * volume:,.2f}")
    else:
        row += ["n/a", f"{sum(r['seconds'] for r in records) / n:.1f}" if n else "n/a", "n/a"]
    return row


def print_table(rows, volume):
    headers = ["Model", "Passed", "6-sentence fails", "Cost per run", "Avg seconds", f"Monthly ({volume:,}/mo)"]
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    print()
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(row, widths)))


def main():
    parser = argparse.ArgumentParser(description="Compare models on the Group Assistant test cases.")
    parser.add_argument("--models", nargs="+", required=True,
                        help="one or more model IDs (space- or comma-separated)")
    parser.add_argument("--volume", type=int, default=150,
                        help="requests a month, for the monthly cost (default 150)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    models = [m.strip() for arg in args.models for m in arg.split(",") if m.strip()]
    prices = load_prices()
    missing = [m for m in models if m not in prices]
    if missing:
        print(f"Note: no price in prices.csv for {', '.join(missing)}; cost will show n/a.",
              file=sys.stderr)

    cases = load_cases()
    docs = load_library()
    library = LibrarySearch()  # build/open the vector store once for every case
    plain_system = [{"type": "text", "text": build_system_prompt(docs)}]
    client = anthropic.Anthropic(api_key=load_api_key())

    rows = []
    for m in models:
        try:
            records = run_model(client, m, cases, docs, library, plain_system)
        except OutOfCredits:
            print(f"\nStopped: the Anthropic account is out of credits (during {m}). "
                  "Add credits and run again.", file=sys.stderr)
            break
        rows.append(summarize(m, records, prices, args.volume))
    if not rows:
        sys.exit(1)
    print_table(rows, args.volume)
    print("\n6-sentence fails: cases that failed ONLY because the summary was 6 sentences "
          "(the limit is 5).\nThey still count as FAIL in Passed, but they are not true "
          "failures: the content was fine.")
    print("\nCost per run = average over all runs of (input_tokens x input price + "
          "output_tokens x output price) / 1,000,000.\nBlocked requests count as runs with "
          "0 tokens.")
    print(f"Logged to {LOG.relative_to(REPO)}")


if __name__ == "__main__":
    main()
