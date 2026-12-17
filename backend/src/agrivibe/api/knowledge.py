from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile

from agrivibe.db.vectorstore import Category, DocStatus
from agrivibe.dependencies import get_knowledge_service
from agrivibe.models.knowledge import IndexResponse, SearchRequest, SearchResponse
from agrivibe.service.knowledge import KnowledgeService

router = APIRouter(tags=["knowledge"])

Service = Annotated[KnowledgeService, Depends(get_knowledge_service)]


@router.post("/documents", status_code=201)
def index_document(
    file: UploadFile,
    category: Annotated[Category, Form()],
    service: Service,
    status: Annotated[DocStatus, Form()] = "current",
    effective_from: Annotated[date, Form(description="The date the document takes effect, YYYY-MM-DD.")] = date(2026, 1, 1),
) -> IndexResponse:
    """Upload a PDF. It is split into chunks, embedded, and stored in Pinecone.

    `status` (current or old) and `effective_from` are stored on every chunk (Case 6). Chunk ids come from the
    file's name and bytes, so uploading the same PDF again overwrites its chunks instead of duplicating them.
    """
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only PDF files can be indexed.")
    try:
        return service.index_pdf(
            filename, file.file.read(), category, status=status, effective_from=effective_from.isoformat()
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post("/search")
def search(request: SearchRequest, service: Service) -> SearchResponse:
    """Vector search, then rerank. No chat model involved. Useful for checking what retrieval returns."""
    return service.search(
        request.query, request.k, request.category, request.rerank, include_old=request.include_old
    )
