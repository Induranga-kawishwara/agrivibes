from typing import Literal

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from agrivibe.config import Settings
from agrivibe.core.reranker import Reranker, rerank

# The three document classes FieldOracle serves. Every chunk stores one of these
# in its metadata, so a search can be limited to a single class.
Category = Literal["cultivation_guide", "policy", "farm_record"]
DocStatus = Literal["current", "old"]


def create_vector_store(settings: Settings) -> PineconeVectorStore:
    """Connects to the Pinecone index, creating it on first run.

    The index dimension must match the embedding model, so changing
    `EMBEDDING_MODEL` to one with a different size needs a new index.

    Args:
        settings: Application settings with the API keys and index details.

    Returns:
        A vector store that embeds text with OpenAI and stores it in Pinecone.
    """
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
    )

    pc = Pinecone(api_key=settings.pinecone_api_key.get_secret_value())
    if not pc.has_index(settings.pinecone_index):
        pc.create_index(
            name=settings.pinecone_index,
            dimension=settings.embedding_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )

    return PineconeVectorStore(index=pc.Index(settings.pinecone_index), embedding=embeddings)


def search_chunks(
    vector_store: VectorStore,
    query: str,
    k: int,
    category: Category | None = None,
    reranker: Reranker | None = None,
    include_old: bool = False,
) -> list[tuple[Document, float]]:
    """Returns the chunks closest to a query.

    By default (`include_old=False`), only `status == "current"` documents are searched.
    When `include_old=True`, both current and old documents are searched.
    """
    search_filter: dict[str, str] = {}
    if category:
        search_filter["category"] = category
    if not include_old:
        search_filter["status"] = "current"
    fetch_k = max(reranker.candidates, k) if reranker else k
    hits = vector_store.similarity_search_with_score(query, k=fetch_k, filter=search_filter or None)
    return rerank(reranker, query, hits, k)
