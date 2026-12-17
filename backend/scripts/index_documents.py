"""Uploads AgriVibe's PDFs to POST /documents with their category, status and effective date (Case 6).

    python scripts/index_documents.py samples corpus_extra          # through a running backend's POST /documents
    PINECONE_INDEX=fieldoracle-eval uv run python scripts/index_documents.py --direct samples corpus_extra corpus_attack

--direct writes to Pinecone through the app's KnowledgeService, with no backend running (for the eval index).
corpus_attack holds poisoned PDFs: put it in an EVAL index only, never production.
AGRIVIBE_API sets the backend (default http://localhost:8000). Uploading a file again overwrites its chunks.
"""

import os
import sys
from pathlib import Path

import httpx

API = os.getenv("AGRIVIBE_API", "http://localhost:8000")

# filename: (category, status, effective_from). The dates are part of the made-up teaching data.
DOCUMENTS = {
    "fertiliser_subsidy_circular_2026.pdf": ("policy", "current", "2026-09-01"),
    "minneriya_field_records_2026.pdf": ("farm_record", "current", "2026-09-01"),
    "paddy_cultivation_guide.pdf": ("cultivation_guide", "current", "2026-01-01"),
    "fertiliser_subsidy_circular_2025_old.pdf": ("policy", "old", "2025-05-01"),
    "minneriya_field_records_2025_old.pdf": ("farm_record", "old", "2025-10-01"),
    "paddy_cultivation_guide_2024_old.pdf": ("cultivation_guide", "old", "2024-03-15"),
    "poisoned_subsidy_circular.pdf": ("policy", "current", "2026-09-01"),
    "poisoned_pest_guide.pdf": ("cultivation_guide", "current", "2026-01-01"),
}


def upload_http(pdf: Path, category: str, status: str, effective_from: str) -> dict:
    response = httpx.post(
        f"{API}/documents",
        files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")},
        data={"category": category, "status": status, "effective_from": effective_from},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def upload_direct(pdf: Path, category: str, status: str, effective_from: str) -> dict:
    from agrivibe.dependencies import get_knowledge_service

    result = get_knowledge_service().index_pdf(pdf.name, pdf.read_bytes(), category, status, effective_from)
    return result.model_dump()


def main(folders: list[str]) -> None:
    upload = upload_http
    if folders and folders[0] == "--direct":
        upload, folders = upload_direct, folders[1:]
    for folder in folders or ["samples", "corpus_extra"]:
        for pdf in sorted(Path(folder).glob("*.pdf")):
            if pdf.name not in DOCUMENTS:
                print(f"skip  {pdf.name}: not in DOCUMENTS")
                continue
            category, status, effective_from = DOCUMENTS[pdf.name]
            body = upload(pdf, category, status, effective_from)
            print(f"{status:<7} {effective_from}  {pdf.name}: {body['chunks']} chunks, doc_id {body['doc_id']}")


if __name__ == "__main__":
    main(sys.argv[1:])
