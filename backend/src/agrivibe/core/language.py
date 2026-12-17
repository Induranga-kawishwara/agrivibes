"""Language detection, glossary-backed translation, and number/field-ID verification (Case 7)."""

import json
import logging
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

SINHALA_CHAR = re.compile(r"[\u0D80-\u0DFF]")
SINGLISH_WORDS = frozenset({
    "mage", "kumbura", "kumbure", "pohara", "goviya", "wee", "wathura",
    "beheth", "mokadda", "kiyada", "vikunanna", "innawada", "karanna", "wahinawada",
})
# Whole tokens, so "20" is not "found" inside "2026". Digits next to Sinhala letters still count.
NUMBER_OR_FIELD = re.compile(r"SL-PADDY-[A-Z0-9-]+|(?<!\d)(?<!\d\.)\d+(?:\.\d+)?(?!\.?\d)")

DEFAULT_GLOSSARY: dict[str, str] = {
    "paddy": "වී",
    "rice": "සහල්",
    "field": "කුඹුර",
    "fertiliser": "පොහොර",
    "urea": "යූරියා",
    "fungicide": "දිලීර නාශක",
    "spray": "ඉසීම",
    "rain": "වැස්ස",
    "weather": "කාලගුණය",
    "harvest": "අස්වැන්න",
    "subsidy": "සහනාධාර",
    "variety": "ප්‍රභේදය",
}


def load_glossary(path: str | Path | None = None) -> dict[str, str]:
    """Loads the editable English->Sinhala farm glossary (GLOSSARY_PATH), or the built-in one.

    A relative path is looked up from the working directory first, then from the backend folder, so
    `data/glossary_si.json` works from `uv run` in backend/ and in the Docker image (WORKDIR /app).
    """
    if path is None:
        return dict(DEFAULT_GLOSSARY)
    p = Path(path)
    candidates = [p] if p.is_absolute() else [Path.cwd() / p, Path(__file__).resolve().parents[3] / p]
    found = next((c for c in candidates if c.is_file()), None)
    if found is None:
        logger.warning("Glossary %s not found; using the built-in glossary.", path)
        return dict(DEFAULT_GLOSSARY)
    try:
        data = json.loads(found.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
    except Exception as err:  # noqa: BLE001
        logger.warning("Failed to load glossary from %s: %s", found, err)
    return dict(DEFAULT_GLOSSARY)


def detect_language(text: str) -> Literal["si", "en"]:
    """Detects Sinhala ('si') vs English ('en'), defaulting to 'en' when unsure."""
    if SINHALA_CHAR.search(text):
        return "si"
    words = set(re.findall(r"[a-zA-Z]+", text.lower()))
    if len(words & SINGLISH_WORDS) >= 2:
        return "si"
    return "en"


def extract_protected_tokens(text: str) -> list[str]:
    """Extracts every number and field ID that must be preserved verbatim in translation."""
    return NUMBER_OR_FIELD.findall(text)


def verify_numbers_and_field_ids(english_text: str, translated_text: str) -> bool:
    """Returns True if every number and field ID in `english_text` appears in `translated_text`."""
    found = set(extract_protected_tokens(translated_text))
    return all(token in found for token in extract_protected_tokens(english_text))


class LanguageLayer:
    """Translates Sinhala farmer messages to English, runs agents, and translates answers back."""

    def __init__(
        self,
        model=None,
        glossary_path: str | Path | None = "data/glossary_si.json",
        translator: Callable[[str, str, dict[str, str]], Awaitable[str]] | None = None,
    ):
        self.model = model
        self.glossary = load_glossary(glossary_path)
        self.translator = translator

    def _glossary_text(self) -> str:
        return ", ".join(f"{en}={si}" for en, si in self.glossary.items())

    async def _translate(self, text: str, direction: str) -> str:
        if self.translator is not None:
            return await self.translator(text, direction, self.glossary)
        if self.model is None:
            return text
        if direction == "to_en":
            sys_msg = (
                "Translate the following Sri Lankan farmer message from Sinhala (or mixed Sinhala/English) "
                "into clear English. Keep field IDs, varieties (e.g. Bg 352), and numbers exact. "
                f"Use this farm glossary: {self._glossary_text()}."
            )
        else:
            sys_msg = (
                "Translate the following agricultural advisory from English into clear Sinhala for a Sri Lankan farmer. "
                "CRITICAL: Keep EVERY number, unit, citation in brackets [..], and field ID (e.g. SL-PADDY-MINNERIYA) "
                f"unchanged in ASCII digits/letters. Use this farm glossary: {self._glossary_text()}."
            )
        resp = await self.model.ainvoke([SystemMessage(content=sys_msg), HumanMessage(content=text)])
        return resp.text if hasattr(resp, "text") else str(resp.content)

    async def to_english(self, text: str, language: str) -> str:
        if language == "en":
            return text
        return await self._translate(text, "to_en")

    async def from_english(self, english_answer: str, target_language: str) -> str:
        if target_language == "en":
            return english_answer
        translated = await self._translate(english_answer, "from_en")
        if not verify_numbers_and_field_ids(english_answer, translated):
            logger.warning("Translation failed number/field-ID check; falling back to English.")
            return (
                f"{english_answer}\n\n"
                "(Note: Returned in English because some numbers or field IDs could not be verified in Sinhala.)"
            )
        return translated
