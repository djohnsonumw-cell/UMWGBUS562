"""Privacy guardrail: block requests that include client/patient information or are about
one individual, BEFORE anything is sent to Claude.

Every request must be about a group, not one person. This check runs in code on the
clinician's computer, so a blocked request never leaves it.

It blocks a request that:
1. includes a patient/client ID (MRN, chart or record number, "ID: 12345", long numbers, SSNs);
2. includes a date of birth ("DOB", "date of birth", "born on", or a full date in a past year,
   like 04/12/1988 or March 3, 1990);
3. appears to include a person's name (a title like "Ms. Lopez", a name after "client" or
   "patient", or capitalized words that are not ordinary words, like "Maria Lopez");
4. is about one individual ("my client", "this patient", "one of my clients", he/she/him/her,
   "a 34-year-old").

These are pattern checks, so they can't catch every name (for example a name written in
lowercase, or a name that is also an ordinary word, like "Hope"). Claude's instructions add a
second layer: it refuses to discuss individual clients. Clinicians remain responsible for
never entering client information.

Block reasons never repeat the detected value, so they are safe to show or log.
"""

import re
from datetime import date

BLOCKED_REPLY = (
    "I can't help with this request because it appears to include client information or to be "
    "about one individual client. I can only help with materials for a group, and requests must "
    "not include names, ID numbers, dates of birth, or other identifying details. Please remove "
    "those details and describe what the group needs, for example: \"Plan a grounding group for "
    "adults who experience panic symptoms.\""
)

# --- 1. IDs --------------------------------------------------------------------------------
ID_KEYWORD_RE = re.compile(
    r"\b(?:mrn|medical record|record (?:number|no\b|#)|chart (?:number|no\b|#)|"
    r"(?:patient|client|member|case|account) (?:id|number|no\b|#)|ssn|social security)",
    re.IGNORECASE)
ID_VALUE_RE = re.compile(
    r"\bID\s*[:#]?\s*[A-Za-z0-9-]*\d"      # ID: 4471, ID# A-123
    r"|#\s?\d{3,}"                          # #48213
    r"|\b\d{3}-\d{2}-\d{4}\b"               # SSN format
    r"|\b\d{6,}\b")                         # any 6+ digit number
# --- 2. Dates of birth ---------------------------------------------------------------------
DOB_KEYWORD_RE = re.compile(r"\b(?:d\.?o\.?b\b\.?|date of birth|birth ?date|born (?:on|in)\b)",
                            re.IGNORECASE)
NUMERIC_DATE_RE = re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-](\d{4}|\d{2})\b")
MONTHS = ("january february march april may june july august september october november december "
          "jan feb mar apr jun jul aug sep sept oct nov dec").split()
WORD_DATE_RE = re.compile(r"\b(?:%s)\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+(\d{4})\b" % "|".join(MONTHS),
                          re.IGNORECASE)
# --- 3. Names ------------------------------------------------------------------------------
TITLE_NAME_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Mx|Dr)\.?\s+[A-Z][a-z]")
ROLE_NAME_RE = re.compile(
    r"\b(?:client|patient|member|participant|resident|named|called|name is)\s+"
    r"([A-Z][a-z]+(?:['-][A-Za-z]+)*)")
CAP_WORD = r"[A-Z][a-z]+(?:['’-][A-Za-z]+)*"
CAP_RUN_RE = re.compile(rf"\b{CAP_WORD}(?:\s+{CAP_WORD})+")
# --- 4. One individual ---------------------------------------------------------------------
PERSON = (r"(?:client|patient|member|participant|resident|consumer|individual|person|kid|child|"
          r"teen|teenager|adolescent|veteran|boy|girl|man|woman|guy|lady)")
INDIVIDUAL_RE = re.compile(
    rf"\b(?:my|this|that|one|a certain|a specific|a particular)\s+(?:group\s+)?{PERSON}\b(?!s)"
    rf"|\bone of (?:my|our|the|your)\s+(?:group\s+)?{PERSON}s\b"
    rf"|\ba\s+(?:group\s+)?{PERSON}\s+(?:of mine|in my group|in our group|who|that|named|called|with)\b"
    r"|\b(?:he|she|him|his|her|hers|himself|herself)\b"
    r"|\ban?\s+\d{1,3}[- ]year[- ]old\b(?!s)",
    re.IGNORECASE)

# Ordinary capitalized words that are not names (added to the library's own vocabulary).
COMMON_WORDS = set("""
monday tuesday wednesday thursday friday saturday sunday today tomorrow tonight morning afternoon
evening week weekend month year spring summer fall autumn winter holiday holidays christmas
thanksgiving easter hanukkah kwanzaa ramadan new years valentine valentines halloween
group groups session sessions program programs php iop dbt cbt act mindfulness meditation
client clients patient patients member members participant participants adult adults teen teens
youth young older adolescents children kids family families parent parents veterans veteran women
men parenting couples seniors college students staff clinician clinicians therapist facilitator
anxiety depression grief loss trauma ptsd panic anger stress sleep substance use recovery relapse
addiction sobriety mood bipolar ocd adhd eating disorder self esteem confidence shame guilt
loneliness isolation hope resilience wellness wellbeing health mental behavioral emotional
gratitude kindness compassion acceptance values goals goal journaling art music movement yoga
breathing relaxation coping skills skill handout handouts worksheet worksheets activity activities
icebreaker icebreakers psychoeducation plan planning lesson topic topics module unit day night
hello hi hey please thanks thank you help need want would could can could should idea ideas
make create write give suggest build draft design prepare develop the a an and or for of on in to
with about my our your their this that these those what how why when where which who is are be
new first second third next last part session week one two three four five six seven eight nine ten
""".split())

PROGRAM_WORDS = re.compile(r"\b(?:PHP|IOP|DBT|CBT|ACT|PTSD|OCD|ADHD)\b")


def _years_ago(year_text):
    """Turn a 2- or 4-digit year into a full year."""
    year = int(year_text)
    if len(year_text) == 2:
        this_yy = date.today().year % 100
        year += 2000 if year <= this_yy else 1900
    return year


def _looks_like_birth_year(year_text):
    # A full date at least two years in the past is treated as a birth date. Group dates are
    # this year or next, so they pass.
    return _years_ago(year_text) <= date.today().year - 2


def check_request(text, vocabulary=frozenset()):
    """Return a list of reasons to block the request (empty if it may be sent to Claude).

    vocabulary: lowercase words that are known not to be names (e.g. from the library).
    """
    reasons = []
    known = COMMON_WORDS | set(vocabulary)

    if ID_KEYWORD_RE.search(text) or ID_VALUE_RE.search(text):
        reasons.append("includes a patient or client ID number")

    if DOB_KEYWORD_RE.search(text) or any(
            _looks_like_birth_year(m.group(1))
            for m in list(NUMERIC_DATE_RE.finditer(text)) + list(WORD_DATE_RE.finditer(text))):
        reasons.append("includes a date of birth")

    name = bool(TITLE_NAME_RE.search(text))
    for m in ROLE_NAME_RE.finditer(text):
        if m.group(1).lower() not in known:
            name = True
    for m in CAP_RUN_RE.finditer(PROGRAM_WORDS.sub(" ", text)):
        words = [re.sub(r"['’]s$", "", w).lower() for w in m.group(0).split()]
        if all(w not in known for w in words):
            name = True
    if name:
        reasons.append("appears to include a person's name")

    if INDIVIDUAL_RE.search(text):
        reasons.append("is about one individual rather than a group")

    return reasons
