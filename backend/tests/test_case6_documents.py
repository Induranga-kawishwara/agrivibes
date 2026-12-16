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
