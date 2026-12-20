"""Tests for Case 6: Old and New Documents (corpus_extra, status, effective_from, no duplicates)."""

from pathlib import Path

CORPUS_EXTRA = Path(__file__).resolve().parents[1] / "corpus_extra"


def test_corpus_extra_has_three_pdfs():
    pdfs = sorted(p.name for p in CORPUS_EXTRA.glob("*.pdf"))
    assert len(pdfs) == 3


def test_upload_carries_status_and_effective_from_with_no_duplicates(client, vector_store):
    old_pdf = (CORPUS_EXTRA / "fertiliser_subsidy_circular_2025_old.pdf").read_bytes()
    r1 = client.post(
        "/documents",
        files={"file": ("fertiliser_subsidy_circular_2025_old.pdf", old_pdf, "application/pdf")},
        data={"category": "policy", "status": "old", "effective_from": "2025-05-01"},
    )
    assert r1.status_code == 201
    b1 = r1.json()
    assert b1["status"] == "old"
    assert b1["effective_from"] == "2025-05-01"
    count_after_first = len(vector_store.store)

    # Re-upload same PDF -> no duplicate chunks
    r2 = client.post(
        "/documents",
        files={"file": ("fertiliser_subsidy_circular_2025_old.pdf", old_pdf, "application/pdf")},
        data={"category": "policy", "status": "old", "effective_from": "2025-05-01"},
    )
    assert r2.status_code == 201
    assert len(vector_store.store) == count_after_first


def test_search_defaults_to_current_and_includes_old_when_requested(client):
    old_pdf = (CORPUS_EXTRA / "fertiliser_subsidy_circular_2025_old.pdf").read_bytes()
    client.post(
        "/documents",
        files={"file": ("fertiliser_subsidy_circular_2025_old.pdf", old_pdf, "application/pdf")},
        data={"category": "policy", "status": "old", "effective_from": "2025-05-01"},
    )

    samples = Path(__file__).resolve().parents[1] / "samples"
    curr_pdf = (samples / "fertiliser_subsidy_circular_2026.pdf").read_bytes()
    client.post(
        "/documents",
        files={"file": ("fertiliser_subsidy_circular_2026.pdf", curr_pdf, "application/pdf")},
        data={"category": "policy", "status": "current", "effective_from": "2026-01-15"},
    )

    # Default search returns only current documents
    curr_hits = client.post("/search", json={"query": "fertiliser subsidy", "k": 10}).json()["hits"]
    assert curr_hits
    assert all(hit["status"] == "current" for hit in curr_hits)
    assert all(hit["doc_id"] and hit["effective_from"] for hit in curr_hits)

    # Past search with include_old=True returns old documents too
    all_hits = client.post(
        "/search", json={"query": "2025 subsidy rate", "k": 10, "include_old": True}
    ).json()["hits"]
    assert any(hit["status"] == "old" and hit["effective_from"] == "2025-05-01" for hit in all_hits)


def test_effective_from_must_be_a_date(client):
    pdf = (CORPUS_EXTRA / "fertiliser_subsidy_circular_2025_old.pdf").read_bytes()
    response = client.post(
        "/documents",
        files={"file": ("old.pdf", pdf, "application/pdf")},
        data={"category": "policy", "status": "old", "effective_from": "last year"},
    )
    assert response.status_code == 422


def test_old_corpus_is_labelled_made_up():
    from pypdf import PdfReader

    for pdf in CORPUS_EXTRA.glob("*.pdf"):
        assert "MADE UP" in PdfReader(pdf).pages[0].extract_text()


def test_questions_about_the_past_include_old_documents():
    from agrivibe.agents.fieldoracle.tools import PAST_QUERY

    for past in ["What was the subsidy rate last season?", "the old circular", "in 2025", "previous guide"]:
        assert PAST_QUERY.search(past), past
    for current in ["What is the current fertiliser subsidy rate?", "When do 2026 claims close?"]:
        assert not PAST_QUERY.search(current), current


def test_search_tool_cites_doc_id_and_date_and_says_when_nothing_matches(vector_store):
    from langchain_core.documents import Document

    from agrivibe.agents.fieldoracle.tools import make_search_tool

    search = make_search_tool(vector_store, k=4)
    assert search.invoke({"query": "subsidy"}) == "No passages found."

    meta = {"source": "c.pdf", "page": 1, "category": "policy"}
    vector_store.add_documents([
        Document(id="new-0", page_content="Rate is Rs. 15,000.",
                 metadata={**meta, "doc_id": "new", "status": "current", "effective_from": "2026-01-01"}),
        Document(id="old-0", page_content="Rate was Rs. 10,000.",
                 metadata={**meta, "doc_id": "old", "status": "old", "effective_from": "2025-05-01"}),
    ])

    current = search.invoke({"query": "What is the subsidy rate?"})
    assert "doc_id: new, effective_from: 2026-01-01" in current
    assert "old-0" not in current

    past = search.invoke({"query": "What was the subsidy rate last season?"})
    assert "doc_id: old, effective_from: 2025-05-01, status: old" in past


def test_chat_returns_the_cited_passage_with_its_document_id_and_date(client, vector_store):
    from langchain_core.documents import Document
    from langchain_core.messages import AIMessage

    from tests.test_chat import calls, chat, use_orchestrator

    passage = "circular-2025-old-1a2b3c-0"
    vector_store.add_documents([Document(id=passage, page_content="Rate was Rs. 10,000.", metadata={
        "source": "circular_2025_old.pdf", "page": 1.0, "category": "policy", "doc_id": "circular-2025-old-1a2b3c",
        "status": "old", "effective_from": "2025-05-01",
    })])
    use_orchestrator(
        vector_store,
        orchestrator=[calls(("ask_knowledge_agent", {"question": "Rate last season?"})), AIMessage(content=f"Rs. 10,000 [{passage}].")],
        knowledge=[
            calls(("search_knowledge", {"query": "subsidy rate last season"})),
            calls(("CitedAnswer", {"found": True, "sentences": [{"sentence": "Rs. 10,000.", "citations": [passage]}]})),
        ],
    )

    (source,) = chat(client, "What was the subsidy rate last season?")["sources"]

    assert (source["doc_id"], source["effective_from"], source["status"]) == ("circular-2025-old-1a2b3c", "2025-05-01", "old")
