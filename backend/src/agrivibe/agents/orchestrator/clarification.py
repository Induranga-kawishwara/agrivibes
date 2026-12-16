"""Ask First: slot-filling & clarification gate before specialists run (Case 5)."""

import re
from typing import Literal

QuestionType = Literal["knowledge", "field_state", "decision", "market"]

# Required slots per question type (Case 5 Must-have #1).
REQUIRED_SLOTS: dict[QuestionType, tuple[str, ...]] = {
    "knowledge": (),
    "market": (),
    "field_state": ("field_id",),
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
PROBLEM_RE = re.compile(
    r"\b(?:spray|fungicide|pesticide|fertilis\w*|urea|nitrogen|sell|harvest|irrigat\w*|water|"
    r"stress\w*|disease|blast|pest|hopper|weed\w*|yellow\w*)\b",
    re.IGNORECASE,
)
MARKET_RE = re.compile(r"\b(?:price|market|sell|guaranteed|lkr|rate)\b", re.IGNORECASE)
DECISION_RE = re.compile(r"\b(?:should i|can i|when should|do i need to|whether to|recommend)\b", re.IGNORECASE)
FIELD_STATE_RE = re.compile(
    r"\b(?:stressed|healthy|ndvi|satellite|rain|rained|rainfall|weather|forecast|my field)\b", re.IGNORECASE
)

CLARIFICATION_QUESTIONS: dict[str, str] = {
    "field_id": "Which field are you asking about (for example, Minneriya, Sammanthurai, or Kala Wewa)?",
    "problem": "What specific action or problem are you asking about (for example, spraying, fertilising, or selling)?",
}


def classify_question(message: str) -> QuestionType:
    """Classifies the farmer's message into one of the four question types."""
    if MARKET_RE.search(message) and not DECISION_RE.search(message):
        return "market"
    if DECISION_RE.search(message):
        return "decision"
    if FIELD_STATE_RE.search(message):
        return "field_state"
    return "knowledge"


def extract_slots(message: str, saved_farm: dict | None = None, prior_slots: dict[str, str] | None = None) -> dict[str, str]:
    """Extracts known field_id and problem from the message, prior thread slots, and saved farm memory."""
    slots: dict[str, str] = dict(prior_slots or {})
    if saved_farm and saved_farm.get("field_id") and "field_id" not in slots:
        slots["field_id"] = saved_farm["field_id"]

    m = FIELD_ID_RE.search(message)
    if m:
        slots["field_id"] = m.group(0).upper()
    else:
        lower = message.lower()
        for alias, fid in FIELD_ALIASES.items():
            if alias in lower:
                slots["field_id"] = fid
                break

    pm = PROBLEM_RE.search(message)
    if pm:
        slots["problem"] = pm.group(0).lower()
    return slots


def check_clarification_needed(
    message: str,
    saved_farm: dict | None = None,
    prior_slots: dict[str, str] | None = None,
    prior_question_type: QuestionType | None = None,
    clarification_count: int = 0,
    max_clarifications: int = 2,
) -> tuple[str | None, dict[str, str], QuestionType]:
    """Returns (clarification_question, updated_slots, question_type).

    Returns None for clarification_question when all required slots are present or
    when `clarification_count >= max_clarifications`.
    """
    qtype = prior_question_type or classify_question(message)
    slots = extract_slots(message, saved_farm=saved_farm, prior_slots=prior_slots)
    if clarification_count >= max_clarifications:
        return None, slots, qtype
    for required in REQUIRED_SLOTS[qtype]:
        if not slots.get(required):
            return CLARIFICATION_QUESTIONS[required], slots, qtype
    return None, slots, qtype
