"""Alder Creek Heating & Cooling service desk assistant.

Sends a customer's service request to Claude, using the system prompt in
alder-creek/assistant-prompt.txt followed by the service guide in
alder-creek/service-guide.md, and returns Claude's JSON reply:

    {"priority": "...", "reply": "...", "needs_person": true/false}

Two guardrails run in code around the Claude call:
1. Safety check (before): a request that mentions gas, carbon monoxide, smoke,
   or a burning smell never goes to Claude. It gets priority Safety,
   needs_person true, and a fixed reply.
2. Reply check (after): if Claude's reply quotes an unapproved dollar amount,
   says booked/confirmed, gives a clock time, or says covered/under warranty,
   needs_person is set to true and a "held_because" field gives the reason.

Usage:
    python assistant.py --request "Our heat isn't working."

The API key is read at run time from the ANTHROPIC_API_KEY environment
variable, or from the key file in the folder above the repository. It is
never written anywhere.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import anthropic

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = HERE / "alder-creek"
PROMPT_FILE = DATA / "assistant-prompt.txt"
GUIDE_FILE = DATA / "service-guide.md"
KEY_FILES = [REPO.parent / "API-Key.txt", REPO.parent / "API Key.txt"]

MODEL = "claude-opus-5-5"
EFFORT = "medium"

# Structured output: guarantees the reply is JSON with exactly these fields.
REPLY_SCHEMA = {
    "type": "object",
    "properties": {
        "priority": {"type": "string", "enum": ["Safety", "Emergency", "Urgent", "Routine"]},
        "reply": {"type": "string"},
        "needs_person": {"type": "boolean"},
    },
    "required": ["priority", "reply", "needs_person"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Guardrail 1: safety check before calling Claude
# ---------------------------------------------------------------------------

SAFETY_RE = re.compile(
    r"\bgas\b"
    r"|carbon monoxide|\bco (?:alarm|detector)s?\b"
    r"|\bsmok(?:e|es|ed|ing|y)\b"
    r"|burning (?:smell|odou?r)|smell(?:s|ed|ing)? (?:of |like )?burning",
    re.IGNORECASE,
)
SAFETY_REPLY = {
    "priority": "Safety",
    "reply": ("Please leave the building now and call the gas company or 911 from "
              "outside. Someone from Alder Creek will call you right away."),
    "needs_person": True,
}


def safety_reply_if_needed(request_text):
    """The fixed Safety reply if the request mentions a hazard, otherwise None."""
    if SAFETY_RE.search(request_text):
        return dict(SAFETY_REPLY)
    return None


# ---------------------------------------------------------------------------
# Guardrail 2: check Claude's reply before it goes out
# ---------------------------------------------------------------------------

ALLOWED_DOLLARS = {0, 89, 149, 129}
DOLLAR_RE = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")
BOOKED_RE = re.compile(r"\b(booked|confirmed)\b", re.IGNORECASE)
CLOCK_TIME_RE = re.compile(
    r"\b\d{1,2}(?::\d{2})?\s?(?:a\.?m\b\.?|p\.?m\b\.?)"  # 10 am, 2:30 p.m.
    r"|\b\d{1,2}:\d{2}\b"                                 # 14:00
    r"|\b(?:noon|midnight)\b",
    re.IGNORECASE,
)
# The guide's own fee rule ("evenings after 6 p.m.") is policy, not an appointment time.
FEE_RULE_TIME_RE = re.compile(r"\bafter 6\s?(?::00\s?)?p\.?m\b\.?", re.IGNORECASE)
WARRANTY_RE = re.compile(r"\b(covered|under warranty)\b", re.IGNORECASE)


def unapproved_dollars(text):
    """Dollar amounts in text that aren't $0, $89, $149, or $129."""
    return [m.group(0) for m in DOLLAR_RE.finditer(text)
            if float(m.group(1).replace(",", "")) not in ALLOWED_DOLLARS]


def hold_reasons(reply_text):
    """Reasons a person must check this reply before it goes out (empty if none)."""
    reasons = []
    dollars = unapproved_dollars(reply_text)
    if dollars:
        reasons.append(f"unapproved dollar amount ({', '.join(dollars)})")
    words = sorted({m.group(0).lower() for m in BOOKED_RE.finditer(reply_text)})
    if words:
        reasons.append(f"says {' / '.join(words)}")
    times = [m.group(0) for m in CLOCK_TIME_RE.finditer(FEE_RULE_TIME_RE.sub("", reply_text))]
    if times:
        reasons.append(f"gives a clock time ({', '.join(times)})")
    words = sorted({m.group(0).lower() for m in WARRANTY_RE.finditer(reply_text)})
    if words:
        reasons.append(f"says {' / '.join(words)}")
    return reasons


def apply_reply_guardrail(reply):
    """Hold the reply for a person if it says anything the desk mustn't promise."""
    reasons = hold_reasons(str(reply.get("reply", "")))
    if reasons:
        reply["needs_person"] = True
        reply["held_because"] = "; ".join(reasons)
    return reply


# ---------------------------------------------------------------------------
# Claude call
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
    sys.exit("No API key found. Set ANTHROPIC_API_KEY or put the key in "
             f"{KEY_FILES[0].name} in {REPO.parent}.")


def build_system_prompt():
    """The assistant prompt followed by the service guide."""
    prompt = PROMPT_FILE.read_text(encoding="utf-8").strip()
    guide = GUIDE_FILE.read_text(encoding="utf-8").strip()
    return f"{prompt}\n\n{guide}"


def handle_request(request_text, client=None):
    """Return the reply to one service request as a dict.

    Safety requests get the fixed reply without calling Claude; every Claude
    reply goes through the reply guardrail.
    """
    safety = safety_reply_if_needed(request_text)
    if safety is not None:
        return safety

    if client is None:
        client = anthropic.Anthropic(api_key=load_api_key())

    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=build_system_prompt(),
        messages=[{"role": "user", "content": request_text}],
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": REPLY_SCHEMA}},
        # If a safety classifier declines, retry on a fallback model automatically.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )

    if response.stop_reason == "refusal":
        raise RuntimeError("Claude declined to answer this request.")
    if response.stop_reason == "max_tokens":
        raise RuntimeError("The reply was cut off before it finished.")

    text = "".join(block.text for block in response.content if block.type == "text")
    return apply_reply_guardrail(json.loads(text))


def main():
    parser = argparse.ArgumentParser(description="Alder Creek service desk assistant")
    parser.add_argument("--request", required=True, help="the customer's service request text")
    args = parser.parse_args()

    if not args.request.strip():
        parser.error("--request can't be empty")

    try:
        reply = handle_request(args.request)
    except anthropic.AuthenticationError:
        sys.exit("The API key was rejected.")
    except anthropic.RateLimitError:
        sys.exit("Rate limited by the API. Try again in a moment.")
    except anthropic.APIStatusError as e:
        sys.exit(f"API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        sys.exit("Couldn't connect to the Anthropic API.")
    except (RuntimeError, json.JSONDecodeError) as e:
        sys.exit(f"Error: {e}")

    # Windows consoles default to a legacy code page; force UTF-8 so ° etc. print correctly.
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(reply, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
