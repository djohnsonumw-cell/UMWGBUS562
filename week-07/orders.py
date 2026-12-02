"""Ridgeway order reader.

Sends a customer's email to Claude with the order-desk system prompt, the
catalog, and the standing orders, then prints Claude's JSON reply, the token
counts, and how long the call took.

Usage:
    python orders.py --from orders@blueherondiner.example --email "Just send our usual order."
    python orders.py --from ... --email "..." --model claude-opus-5-5

The API key is read at run time from the ANTHROPIC_API_KEY environment
variable, or else from API-Key.txt (or "API Key.txt") in the folder above the
repository. It is never written to a file or printed.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import anthropic

HERE = Path(__file__).resolve().parent
DATA = HERE / "ridgeway"
# week-07 -> UMWGBUS562 (repo) -> folder above the repo
KEY_FOLDER = HERE.parent.parent
KEY_FILES = ["API-Key.txt", "API Key.txt"]

DEFAULT_MODEL = "claude-sonnet-5"


def load_api_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        return key
    for name in KEY_FILES:
        path = KEY_FOLDER / name
        if path.is_file():
            key = path.read_text(encoding="utf-8").strip()
            if key:
                return key
    sys.exit(
        "No API key found. Set ANTHROPIC_API_KEY or put the key in "
        f"{' or '.join(KEY_FILES)} in {KEY_FOLDER}."
    )


def build_system_prompt() -> str:
    prompt = (DATA / "order-prompt.txt").read_text(encoding="utf-8").strip()
    catalog = (DATA / "catalog.csv").read_text(encoding="utf-8").strip()
    standing = (DATA / "standing-orders.csv").read_text(encoding="utf-8").strip()
    return (
        f"{prompt}\n\n"
        f"Catalog (catalog.csv):\n{catalog}\n\n"
        f"Standing orders (standing-orders.csv):\n{standing}\n"
    )


def make_client() -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=load_api_key())


def read_order(client: anthropic.Anthropic, sender: str, email: str, model: str):
    """Send one order email to Claude. Returns (response, reply_text, seconds).

    API errors are raised to the caller.
    """
    user_message = f"From: {sender}\n\n{email}"
    start = time.perf_counter()
    response = client.messages.create(
        model=model,
        max_tokens=16000,
        system=build_system_prompt(),
        messages=[{"role": "user", "content": user_message}],
    )
    seconds = time.perf_counter() - start
    reply = "".join(b.text for b in response.content if b.type == "text").strip()
    return response, reply, seconds


def main() -> None:
    parser = argparse.ArgumentParser(description="Read a Ridgeway order email with Claude.")
    parser.add_argument("--from", dest="sender", required=True,
                        help="the customer's email address")
    parser.add_argument("--email", required=True, help="the text of the customer's email")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Claude model ID (default: {DEFAULT_MODEL})")
    args = parser.parse_args()

    client = make_client()
    try:
        response, reply, elapsed = read_order(client, args.sender, args.email, args.model)
    except anthropic.AuthenticationError:
        sys.exit("The API rejected the key (authentication error).")
    except anthropic.NotFoundError:
        sys.exit(f"Model not found: {args.model}")
    except anthropic.RateLimitError:
        sys.exit("Rate limited by the API; try again shortly.")
    except anthropic.APIStatusError as e:
        sys.exit(f"API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        sys.exit("Could not connect to the Anthropic API.")

    if response.stop_reason == "refusal":
        print("Claude declined this request.", file=sys.stderr)
    elif response.stop_reason == "max_tokens":
        print("Warning: the reply hit max_tokens and may be cut off.", file=sys.stderr)

    print(reply)
    print()
    print(f"Input tokens:  {response.usage.input_tokens}")
    print(f"Output tokens: {response.usage.output_tokens}")
    print(f"Seconds:       {elapsed:.2f}")


if __name__ == "__main__":
    main()
