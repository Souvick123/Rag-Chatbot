"""
Vector store service — ChromaDB with SentenceTransformers (all-MiniLM-L6-v2).

Wraps langchain-chroma + langchain-huggingface to provide a clean interface
for adding, retrieving, and deleting document chunks.
"""

import logging
from typing import List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)


class VectorStoreService:
    """
    Persistent ChromaDB vector store backed by SentenceTransformers embeddings.

    Args:
        persist_dir:      Directory where ChromaDB stores its data on disk.
        collection_name:  Name of the ChromaDB collection.
        embedding_model:  SentenceTransformers model identifier
                          (default: ``all-MiniLM-L6-v2``).
    """

    def __init__(
        self,
        persist_dir: str,
        collection_name: str,
        embedding_model: str = "all-MiniLM-L6-v2",
    ) -> None:
        logger.info(f"Loading embedding model: '{embedding_model}' …")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        logger.info(
            f"Connecting to ChromaDB at '{persist_dir}' "
            f"(collection: '{collection_name}') …"
        )
        self.vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=persist_dir,
        )
        logger.info("VectorStoreService ready.")

    # ── Write ─────────────────────────────────────────────────────────────────

    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Embed and persist a list of Documents.

        Returns:
            List of ChromaDB-assigned document IDs.
        """
        ids = self.vector_store.add_documents(documents)
        logger.info(f"Stored {len(documents)} chunk(s) in ChromaDB.")
        return ids

    def delete_by_file_id(self, file_id: str) -> None:
        """
        Delete ALL chunks associated with a given Google Drive ``file_id``.

        Uses the underlying chromadb collection's ``where`` filter so that
        the operation is atomic and does not require iterating over all docs.
        """
        collection = self.vector_store._collection
        result = collection.get(where={"file_id": file_id})
        ids: List[str] = result.get("ids", [])
        if ids:
            collection.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} chunk(s) for file_id='{file_id}'.")
        else:
            logger.debug(f"No chunks found for file_id='{file_id}' — nothing deleted.")

    # ── Read ──────────────────────────────────────────────────────────────────

    def similarity_search(
        self, query: str, k: int = 5
    ) -> List[Document]:
        """Return the top-k most similar Documents for ``query``."""
        return self.vector_store.similarity_search(query, k=k)

    def similarity_search_with_score(
        self, query: str, k: int = 5
    ) -> List[tuple]:
        """Return top-k Documents with their relevance scores (0–1)."""
        return self.vector_store.similarity_search_with_relevance_scores(query, k=k)

    def get_retriever(self, k: int = 5, lambda_mult: float = 0.5):
        """Return a LangChain ``VectorStoreRetriever`` using MMR search.

        MMR (Maximal Marginal Relevance) retrieves chunks that are both
        relevant to the query AND diverse from each other, giving the LLM
        richer context than plain similarity search.

        Args:
            k:            Number of chunks to return.
            lambda_mult:  Diversity factor — 1.0 = pure relevance,
                          0.0 = pure diversity, 0.5 = balanced (default).
        """
        return self.vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "lambda_mult": lambda_mult},
        )

    # ── Metadata helpers ──────────────────────────────────────────────────────

    def get_all_sources(self) -> List[dict]:
        """
        Return a deduplicated list of indexed documents.

        Each entry contains ``file_id`` and ``source`` (file name).
        """
        collection = self.vector_store._collection
        result = collection.get()
        seen: dict = {}
        for meta in result.get("metadatas", []) or []:
            if meta:
                fid = meta.get("file_id", "")
                if fid and fid not in seen:
                    seen[fid] = {
                        "file_id": fid,
                        "source": meta.get("source", "Unknown"),
                    }
        return list(seen.values())

    def get_document_count(self) -> int:
        """Return the total number of stored chunks."""
        try:
            return self.vector_store._collection.count()
        except Exception:
            return 0
