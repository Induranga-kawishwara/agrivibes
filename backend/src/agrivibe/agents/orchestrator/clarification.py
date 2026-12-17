"""Ask First (Case 5): before any specialist runs, check the question has the details it needs.

Deterministic on purpose: it runs before the orchestrator's first model call, costs nothing, and a test
can pin exactly when it asks. It only decides whether to ask; the orchestrator still does the routing.
"""

import re
from typing import Literal

QuestionType = Literal["knowledge", "market", "field_state", "sell_decision", "decision"]

# What each question type needs before AgriVibe runs any agent (Must have 1).
REQUIRED_SLOTS: dict[QuestionType, tuple[str, ...]] = {
    "knowledge": (),
    "market": (),
    "field_state": ("field_id",),
    "sell_decision": ("field_id",),  # Market and Weather: weather needs the field
    "decision": ("field_id", "problem"),
}

FIELD_ALIASES: dict[str, str] = {
    "minneriya": "SL-PADDY-MINNERIYA",
    "sammanthurai": "SL-PADDY-SAMMANTHURAI",
    "kala wewa": "SL-PADDY-KALA-WEWA",
    "kala-wewa": "SL-PADDY-KALA-WEWA",
    "kalawewa": "SL-PADDY-KALA-WEWA",
}

FIELD_ID_RE = re.compile(r"\bSL-PADDY-[A-Z0-9-]+\b", re.IGNORECASE)
# The problem behind a field decision: a pest, a disease, a crop condition, or a named input or task.
# Bare actions ("spray", "sell") are not problems: "Should I spray?" still needs to know against what.
PROBLEM_RE = re.compile(
    r"\b(?:blast|blight|sheath|rot|fung\w*|disease\w*|pest\w*|bug\w*|borer\w*|caterpillar\w*|"
    r"\w*hopper\w*|thrips|mite\w*|weed\w*|yellow\w*|wilt\w*|stress\w*|drought|flood\w*|lodging|"
    r"urea|fertilis\w*|fertiliz\w*|nitrogen|potash|top dressing|herbicide|insecticide|"
    r"irrigat\w*|water\w*|harvest\w*)\b",
    re.IGNORECASE,
)
SELL_RE = re.compile(r"\b(?:sell|selling|sold)\b", re.IGNORECASE)
MARKET_RE = re.compile(r"\b(?:price|prices|market|guaranteed|lkr|mill[- ]gate)\b", re.IGNORECASE)
DECISION_RE = re.compile(
    r"\b(?:should i|shall i|can i|when should|do i need to|whether to|is it (?:ok|safe|time)|recommend)\b",
    re.IGNORECASE,
)
# The state of a field. Crop-health words always mean the farmer's field; weather words only when the message
# is about their field ("Has it rained on my field?"), not "the leaflet says ... if rainfall is over 50 mm".
FIELD_HEALTH_RE = re.compile(r"\b(?:stressed|healthy|health|ndvi|satellite)\b", re.IGNORECASE)
WEATHER_RE = re.compile(r"\b(?:rain\w*|weather|forecast)\b", re.IGNORECASE)
MY_FIELD_RE = re.compile(r"\b(?:my|our)\b|\bfield\b|SL-PADDY-", re.IGNORECASE)


CLARIFICATION_QUESTIONS: dict[str, str] = {
    "field_id": "Which field is this about (for example Minneriya, Sammanthurai or Kala Wewa)?",
    "problem": "What problem are you seeing, or what is it for (for example leaf blast, weeds or top dressing)?",
}


def classify_question(message: str) -> QuestionType:
    """Sorts the farmer's message into one of the question types REQUIRED_SLOTS knows."""
    if SELL_RE.search(message) and DECISION_RE.search(message):
        return "sell_decision"
    if MARKET_RE.search(message) and not DECISION_RE.search(message):
        return "market"
    if DECISION_RE.search(message):
        return "decision"
    if FIELD_HEALTH_RE.search(message) or (WEATHER_RE.search(message) and MY_FIELD_RE.search(message)):
        return "field_state"
    return "knowledge"


def extract_slots(
    message: str, saved_farm: dict | None = None, prior_slots: dict[str, str] | None = None
) -> dict[str, str]:
    """The field and problem known so far: from earlier replies in the thread, saved memory, then this message."""
    slots: dict[str, str] = dict(prior_slots or {})
    if saved_farm and saved_farm.get("field_id") and "field_id" not in slots:
        slots["field_id"] = saved_farm["field_id"]

    match = FIELD_ID_RE.search(message)
    if match:
        slots["field_id"] = match.group(0).upper()
    else:
        lower = message.lower()
        for alias, field_id in FIELD_ALIASES.items():
            if alias in lower:
                slots["field_id"] = field_id
                break

    problem = PROBLEM_RE.search(message)
    if problem:
        slots["problem"] = problem.group(0).lower()
    return slots


def is_answer_to(question_slot: str | None, message: str) -> bool:
    """A short reply to a problem question is the problem, even when it is a word we don't list."""
    return question_slot == "problem" and len(message.split()) <= 6 and not FIELD_ID_RE.search(message)


def check_clarification_needed(
    message: str,
    saved_farm: dict | None = None,
    prior_slots: dict[str, str] | None = None,
    prior_question_type: QuestionType | None = None,
    clarification_count: int = 0,
    max_clarifications: int = 2,
    asked_for: str | None = None,
) -> tuple[str | None, dict[str, str], QuestionType, str | None]:
    """Returns (question or None, slots, question type, the slot the question asks for).

    No question once every required slot is known, or once `max_clarifications` questions were
    asked in a row: then the orchestrator goes ahead with what it has.
    """
    qtype = prior_question_type or classify_question(message)
    slots = extract_slots(message, saved_farm=saved_farm, prior_slots=prior_slots)
    if "problem" not in slots and is_answer_to(asked_for, message):
        slots["problem"] = message.strip().rstrip(".!?").lower()
    if clarification_count >= max_clarifications:
        return None, slots, qtype, None
    for required in REQUIRED_SLOTS[qtype]:
        if not slots.get(required):
            return CLARIFICATION_QUESTIONS[required], slots, qtype, required
    return None, slots, qtype, None
