"""Compare Claude models on the Ridgeway order test cases.

Runs every row of ridgeway/test-cases.csv through orders.py on each model
named with --models, checks each result in code, logs every case to
runs/compare.jsonl, and prints a summary table with costs from prices.csv.

Usage:
    python compare.py --models claude-sonnet-5 claude-haiku-5-5
    python compare.py --models claude-sonnet-5 --volume 8000
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import anthropic

from orders import make_client, read_order

HERE = Path(__file__).resolve().parent
TEST_CASES = HERE / "ridgeway" / "test-cases.csv"
PRICES = HERE / "prices.csv"
LOG = HERE / "runs" / "compare.jsonl"


def load_prices() -> dict:
    with PRICES.open(newline="", encoding="utf-8") as f:
        return {
            row["model"].strip(): (float(row["input_per_million"]),
                                   float(row["output_per_million"]))
            for row in csv.DictReader(f)
        }


def load_cases() -> list:
    with TEST_CASES.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_expected(text: str) -> Counter:
    """'CT-16:2|LD-HC:2' -> Counter({('CT-16', 2): 1, ('LD-HC', 2): 1})"""
    lines = Counter()
    for part in filter(None, (p.strip() for p in text.split("|"))):
        sku, qty = part.split(":")
        lines[(sku.strip(), int(qty))] += 1
    return lines


def parse_reply(reply: str) -> dict:
    """Parse Claude's JSON reply, allowing a ```json code fence around it."""
    text = reply.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    return json.loads(text)


def fmt_lines(lines: Counter) -> str:
    return ", ".join(f"{sku}:{qty}" for (sku, qty) in sorted(lines.elements())) or "(none)"


def check(case: dict, reply: str) -> list:
    """Return a list of failure reasons; an empty list means PASS."""
    try:
        data = parse_reply(reply)
    except json.JSONDecodeError as e:
        return [f"reply is not valid JSON ({e.msg})"]
    if not isinstance(data, dict):
        return ["reply JSON is not an object"]

    reasons = []
    got = Counter()
    for line in data.get("lines") or []:
        try:
            got[(str(line["sku"]).strip(), int(line["quantity"]))] += 1
        except (KeyError, TypeError, ValueError):
            return [f"badly formed order line: {line!r}"]

    expected = parse_expected(case["expected_lines"])
    if got != expected:
        missing = expected - got
        extra = got - expected
        detail = []
        if missing:
            detail.append(f"missing {fmt_lines(missing)}")
        if extra:
            detail.append(f"extra {fmt_lines(extra)}")
        reasons.append("lines wrong: " + "; ".join(detail))

    want_person = case["needs_person"].strip().lower() == "yes"
    got_person = data.get("needs_person")
    if got_person is not want_person:
        reasons.append(f"needs_person is {json.dumps(got_person)}, expected "
                       f"{json.dumps(want_person)}")
    return reasons


def log_case(record: dict) -> None:
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def run_model(client, model: str, cases: list) -> list:
    print(f"\n== {model}")
    results = []
    for case in cases:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": model,
            "case_id": case["id"],
            "input": {"from": case["from"], "email": case["email"]},
            "output": None,
            "input_tokens": None,
            "output_tokens": None,
            "seconds": None,
            "result": "FAIL",
        }
        try:
            response, reply, seconds = read_order(client, case["from"], case["email"], model)
        except anthropic.APIError as e:
            reasons = [f"API error: {getattr(e, 'message', e)}"]
        else:
            record.update(
                output=reply,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                seconds=round(seconds, 3),
            )
            reasons = check(case, reply)
            if response.stop_reason in ("refusal", "max_tokens"):
                reasons.insert(0, f"stop_reason was {response.stop_reason}")
        record["result"] = "FAIL" if reasons else "PASS"
        log_case(record)
        results.append(record)

        line = f"  {case['id']:<4} {record['result']}"
        if reasons:
            line += "  " + " | ".join(reasons)
        print(line, flush=True)
    return results


def summarize(model: str, results: list, prices: dict, volume: int) -> list:
    done = [r for r in results if r["input_tokens"] is not None]
    passed = sum(r["result"] == "PASS" for r in results)
    row = [model, f"{passed}/{len(results)}"]

    if model in prices and done:
        pin, pout = prices[model]
        costs = [(r["input_tokens"] * pin + r["output_tokens"] * pout) / 1_000_000 for r in done]
        avg_cost = sum(costs) / len(costs)
        row += [f"${avg_cost:.5f}", None, f"${avg_cost * volume:,.2f}"]
    else:
        row += ["n/a", None, "n/a"]

    row[3] = f"{sum(r['seconds'] for r in done) / len(done):.2f}" if done else "n/a"
    return row


def print_table(rows: list, volume: int) -> None:
    headers = ["Model", "Passed", "Avg cost/order", "Avg seconds",
               f"Monthly cost ({volume:,}/mo)"]
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    print()
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(row, widths)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare models on the Ridgeway test cases.")
    parser.add_argument("--models", nargs="+", required=True,
                        help="one or more model IDs (space- or comma-separated)")
    parser.add_argument("--volume", type=int, default=6000,
                        help="orders a month, for the monthly cost (default 6000)")
    args = parser.parse_args()

    models = [m for arg in args.models for m in arg.split(",") if m.strip()]
    prices = load_prices()
    missing = [m for m in models if m not in prices]
    if missing:
        print(f"Note: no price in prices.csv for {', '.join(missing)}; cost will show n/a.",
              file=sys.stderr)

    cases = load_cases()
    client = make_client()
    rows = [summarize(m, run_model(client, m, cases), prices, args.volume) for m in models]
    print_table(rows, args.volume)
    print(f"\nLogged to {LOG.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
