"""
Dependency injection providers for FastAPI.

Each function is decorated with @lru_cache so the expensive initialization
(loading the embedding model, connecting to ChromaDB, loading Ollama) happens
only ONCE per process lifetime, not on every request.
"""

import logging
from functools import lru_cache

from app.config import settings
from app.services.document_processor import DocumentProcessor
from app.services.google_drive import GoogleDriveService
from app.services.rag_chain import RAGChain
from app.services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStoreService:
    """Singleton: ChromaDB + SentenceTransformer embeddings."""
    logger.info("Creating VectorStoreService singleton…")
    return VectorStoreService(
        persist_dir=settings.CHROMA_PERSIST_DIR,
        collection_name=settings.CHROMA_COLLECTION_NAME,
        embedding_model=settings.EMBEDDING_MODEL,
    )


@lru_cache(maxsize=1)
def get_drive_service() -> GoogleDriveService:
    """Singleton: Google Drive API client (lazy OAuth on first use)."""
    logger.info("Creating GoogleDriveService singleton…")
    return GoogleDriveService(
        credentials_file=settings.GOOGLE_CREDENTIALS_FILE,
        token_file=settings.GOOGLE_TOKEN_FILE,
    )


@lru_cache(maxsize=1)
def get_document_processor() -> DocumentProcessor:
    """Singleton: document chunking processor."""
    logger.info("Creating DocumentProcessor singleton…")
    return DocumentProcessor(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )


@lru_cache(maxsize=1)
def get_rag_chain() -> RAGChain:
    """Singleton: full RAG chain (retriever + Ollama LLM)."""
    logger.info("Creating RAGChain singleton…")
    vs = get_vector_store()
    retriever = vs.get_retriever(
        k=settings.TOP_K_RESULTS,
        lambda_mult=settings.MMR_LAMBDA_MULT,
    )
    return RAGChain(
        llm_model=settings.OLLAMA_MODEL,
        ollama_base_url=settings.OLLAMA_BASE_URL,
        retriever=retriever,
    )
