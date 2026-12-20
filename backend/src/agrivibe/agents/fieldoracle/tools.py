import re

from langchain.tools import BaseTool, tool
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.vectorstores import VectorStore

from agrivibe.core.reranker import Reranker
from agrivibe.db.vectorstore import Category, search_chunks

PAST_QUERY = re.compile(r"\b(?:202[0-5]|old|previous|last year|last season|past|earlier|former)\b", re.IGNORECASE)


def format_passages(docs: list[Document]) -> str:
    """Formats retrieved chunks as text for the model to read.

    Includes doc_id and effective_from date so citations show document ID and date (Case 6).
    """
    if not docs:
        return "No passages found."
    blocks = []
    for doc in docs:
        meta = doc.metadata
        doc_id = meta.get("doc_id") or doc.id
        effective_from = meta.get("effective_from", "unknown")
        status = meta.get("status", "current")
        header = f"[{doc.id}] {meta['source']} (doc_id: {doc_id}, effective_from: {effective_from}, status: {status}), page {meta['page']}"
        blocks.append(header + "\n" + doc.page_content)
    return "\n\n".join(blocks)


def cited_sources(messages: list[BaseMessage], citations: list[str]) -> list[dict]:
    """The passages an answer cites, with document id and date, so the page can show them (Case 6)."""
    found = {
        doc.id: doc
        for message in messages
        if isinstance(message, ToolMessage) and message.name == "search_knowledge"
        for doc in message.artifact or []
    }
    return [
        {
            "id": doc.id,
            "source": doc.metadata["source"],
            "page": int(doc.metadata["page"]),  # Pinecone returns numbers as floats
            "category": doc.metadata["category"],
            "doc_id": doc.metadata.get("doc_id"),
            "status": doc.metadata.get("status", "current"),
            "effective_from": doc.metadata.get("effective_from"),
            "text": doc.page_content,
            "rerank_score": doc.metadata.get("rerank_score"),
        }
        for citation in citations
        if (doc := found.get(citation)) is not None
    ]


def make_search_tool(vector_store: VectorStore, k: int, reranker: Reranker | None = None) -> BaseTool:
    """Wraps the vector store search as a tool the agent can call."""

    @tool(response_format="content_and_artifact", parse_docstring=True)
    def search_knowledge(query: str, category: Category | None = None, include_old: bool = False) -> tuple[str, list[Document]]:
        """Search the FieldOracle knowledge base for passages about a question.

        Args:
            query: What to search for, written as a short search query, not the farmer's full message.
            category: Limit the search to one document class. cultivation_guide covers how to grow a
                crop. policy covers government circulars, subsidies and mandates. farm_record covers
                what happened on a specific registered field. Leave empty to search everything.
            include_old: Set True when the question asks about past seasons, previous years, or old circulars.

        Returns:
            The passages as text for the model, and the documents themselves as the artifact.
        """
        want_old = include_old or bool(PAST_QUERY.search(query))
        docs = [doc for doc, _score in search_chunks(vector_store, query, k, category, reranker, include_old=want_old)]
        return format_passages(docs), docs

    return search_knowledge
