from api.models import Finding, Source, Turn
from contracts import messages

TURN = Turn(
    message="Is my field stressed?",
    answer="Yes. [cg-06-fert-3]",
    tools_called=["list_fields", "save_requirements", "ask_weather_agent", "ask_farm_context_agent", "ask_knowledge_agent"],
    requirements={"field_id": "SL-PADDY-SAT-FAIL", "crop": "paddy", "problem": "stress", "timeframe": "now"},
    findings={
        "weather": Finding(summary="**46 mm** forecast.", data={"rainfall_last_7_days_mm": 112.0, "heavy_rain_expected": True}),
        "farm_context": Finding(summary="Satellite data timed out.", data={}),
        "knowledge": Finding(
            summary="Wait. [cg-06-fert-3]",
            data={"found": True, "citations": ["cg-06-fert-3"]},
            sources=[Source(id="cg-06-fert-3", source="CG-06.pdf", page=3, text="Avoid spraying before rain.", rerank_score=0.991)],
        ),
    },
    seconds=44.9,
)


def test_a_turn_is_question_then_trace_then_answer_then_sources():
    turn = messages.turn_messages(TURN, 0)
    titles = [m.get("metadata", {}).get("title") for m in turn]

    assert turn[0] == {"role": "user", "content": "Is my field stressed?"}
    assert titles[1:7] == [
        "Worked with 3 agents",
        "Looked up your registered fields",
        "Saved what you need to memory",
        "Weather agent",
        "Farm context agent",
        "Knowledge agent",
    ]
    assert turn[7] == {"role": "assistant", "content": "Yes. [1]"}
    assert titles[8] == "Used 1 source"


def test_the_trace_nests_every_step_and_flags_the_specialist_that_had_no_data():
    parent, *steps = messages.trace(TURN, 4)

    assert parent["metadata"] == {"title": "Worked with 3 agents", "id": "turn-4", "status": "done", "duration": 45,
                                  "log": "No data from Farm context"}
    assert all(step["metadata"]["parent_id"] == "turn-4" for step in steps)
    weather, satellite = steps[2], steps[3]
    assert weather["metadata"]["log"] == "Done" and "Rainfall last 7 days **112 mm**" in weather["content"]
    assert satellite["metadata"]["log"] == "No data"
    assert steps[1]["content"] == "SL-PADDY-SAT-FAIL · paddy · stress · now"


def test_a_turn_with_no_tools_has_no_trace():
    assert messages.trace(Turn(message="Thanks", answer="You're welcome.", tools_called=[]), 0) == []


def test_sources_list_the_passages_with_their_page_score_and_a_quote():
    (sources,) = messages.source_list(TURN)
    assert sources["metadata"] == {"title": "Used 1 source", "status": "done"}
    assert sources["content"] == "1. **CG-06.pdf**, page 3 · relevance 0.99\n\n   > Avoid spraying before rain."


def test_pending_and_failed_questions_are_shown_after_the_conversation():
    pending = messages.chat_messages([TURN], pending="And tomorrow?")
    assert pending[-2] == {"role": "user", "content": "And tomorrow?"}
    assert pending[-1]["metadata"] == {"title": "Asking the agents", "status": "pending"}

    failed = messages.chat_messages([], failed=("Hi", "AgriVibe took too long."))
    assert failed[-1]["content"] == "⚠️ **No answer this time.** AgriVibe took too long."


def test_a_market_answer_shows_the_agent_and_its_prices():
    turn = Turn(
        message="Price of Nadu?", answer="116 LKR/kg.", tools_called=["ask_market_agent"],
        findings={"market": Finding(summary="Nadu was 116.", data={
            "get_paddy_prices": {"variety": "Nadu", "unit": "LKR/kg", "latest_price_lkr_per_kg": 118.5, "prices": [{}]},
        })},
    )
    parent, step = messages.trace(turn, 0)
    assert parent["metadata"]["title"] == "Worked with 1 agent"
    assert step["metadata"]["title"] == "Market agent"
    assert "Latest price **118.5 LKR/kg**" in step["content"]


def test_missing_specialists_are_named_under_the_answer():
    turn = Turn(message="Q", answer="Wait.", tools_called=[], missing=["weather", "market"])
    assert messages.turn_messages(turn, 0)[-1]["content"] == (
        "Wait.\n\n⚠️ **Not available for this answer:** Weather, Market prices"
    )


def test_a_clarifying_question_a_refusal_and_a_translation_are_visible():
    def titles(**fields):
        turn = Turn(message="Q", answer="A", tools_called=[], **fields)
        return [m["metadata"]["title"] for m in messages.turn_messages(turn, 0) if m.get("metadata")]

    assert titles(status="needs_clarification") == ["Needs one more detail"]
    assert titles(guardrails=["prompt_injection"]) == ["Stopped by the safety check"]
    assert titles(language="si") == ["Sinhala message"]
    assert titles() == []


def test_a_source_shows_its_document_id_date_and_that_it_is_old():
    old = Source(id="circular-2025-old-1a2b3c-0", source="circular_2025_old.pdf", page=1, text="Rs. 10,000",
                 doc_id="circular-2025-old-1a2b3c", status="old", effective_from="2025-05-01")
    turn = Turn(message="Q", answer="Rs. 10,000 [circular-2025-old-1a2b3c-0].", tools_called=["ask_knowledge_agent"],
                findings={"knowledge": Finding(summary="", data={"found": True}, sources=[old])})
    *_, answer, sources = messages.turn_messages(turn, 0)
    assert answer["content"] == "Rs. 10,000 [1]."
    assert "`circular-2025-old-1a2b3c` · effective 2025-05-01 · **old document**" in sources["content"]


def test_two_documents_with_similar_names_keep_their_own_numbers():
    def source(doc_id):
        return Source(id=f"{doc_id}-0", source="fertiliser_subsidy_circular.pdf", page=1, text="", doc_id=doc_id)

    sources = [source("fertiliser-subsidy-circular-2026-aaaaaa"), source("fertiliser-subsidy-circular-2025-old-bbbbbb")]
    text = "New [fertiliser-subsidy-circular-2026-aaaaaa-0]. Old [fertiliser-subsidy-circular-2025-old-bbbbbb-0]."
    assert messages.cite(text, sources) == "New [1]. Old [2]."
