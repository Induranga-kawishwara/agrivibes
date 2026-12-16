"""Tests for Case 7: Language Layer (Sinhala detection, translation, glossary, number check)."""

import asyncio

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.weather import build_weather_agent
from agrivibe.core.language import (
    LanguageLayer,
    detect_language,
    load_glossary,
    verify_numbers_and_field_ids,
)
from agrivibe.dependencies import get_chat_service
from agrivibe.main import app
from agrivibe.service.chatting import ChatService
from tests.fakes import ScriptedChatModel, load_fake_fieldsat
from tests.test_chat import chat


def test_detect_language_and_glossary():
    assert detect_language("මගේ කුඹුරට පොහොර දාන්නද?") == "si"
    assert detect_language("mage kumbura pohara danna mokadda") == "si"
    assert detect_language("Should I apply urea to my Minneriya field?") == "en"
    assert detect_language("Hello") == "en"

    glossary = load_glossary("data/glossary_si.json")
    assert len(glossary) >= 10
    assert glossary["paddy"] == "වී"
    assert glossary["urea"] == "යූරියා"


def test_verify_numbers_and_field_ids():
    en = "SL-PADDY-MINNERIYA had 46 mm rain; apply 50 kg/ha."
    good_si = "SL-PADDY-MINNERIYA කුඹුරට වැස්ස 46 mm ලැබී ඇත; 50 kg/ha යොදන්න."
    bad_si = "කුඹුරට වැස්ස ලැබී ඇත; පොහොර යොදන්න."
    assert verify_numbers_and_field_ids(en, good_si) is True
    assert verify_numbers_and_field_ids(en, bad_si) is False


def test_sinhala_chat_translates_round_trip_and_checks_numbers(client, vector_store):
    fieldsat = asyncio.run(load_fake_fieldsat())
    orch = ScriptedChatModel(replies=[
        AIMessage(content="SL-PADDY-MINNERIYA received 46 mm rain."),
        AIMessage(content="SL-PADDY-MINNERIYA received 46 mm rain."),
    ])
    agent = build_orchestrator(
        orch,
        fieldsat,
        build_weather_agent(ScriptedChatModel(replies=[]), fieldsat),
        build_farm_context_agent(ScriptedChatModel(replies=[]), fieldsat),
        build_fieldoracle_agent(ScriptedChatModel(replies=[]), vector_store),
        build_advisory_agent(ScriptedChatModel(replies=[])),
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )

    # 1. Good translation preserving numbers and field ID
    async def good_translator(text: str, direction: str, glossary: dict) -> str:
        assert len(glossary) >= 10
        if direction == "to_en":
            return "Did it rain on SL-PADDY-MINNERIYA?"
        return "SL-PADDY-MINNERIYA කුඹුරට 46 mm වැස්සක් ලැබී ඇත."

    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        agent, language_layer=LanguageLayer(translator=good_translator)
    )
    r1 = chat(client, "මගේ SL-PADDY-MINNERIYA කුඹුරට වැස්සද?")
    assert r1["language"] == "si"
    assert "46 mm" in r1["answer"]
    assert "SL-PADDY-MINNERIYA" in r1["answer"]
    assert "වැස්සක්" in r1["answer"]

    # 2. Bad translation dropping numbers -> falls back to English with note
    async def bad_translator(text: str, direction: str, glossary: dict) -> str:
        if direction == "to_en":
            return "Did it rain on SL-PADDY-MINNERIYA?"
        return "කුඹුරට වැස්සක් ලැබී ඇත."

    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        agent, language_layer=LanguageLayer(translator=bad_translator)
    )
    r2 = chat(client, "මගේ කුඹුරට වැස්සද?")
    assert r2["language"] == "si"
    assert "SL-PADDY-MINNERIYA received 46 mm rain." in r2["answer"]
    assert "Note: Returned in English" in r2["answer"]
