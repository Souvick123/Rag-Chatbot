"""
RAG (Retrieval-Augmented Generation) chain.

Pipeline:
  1. Retrieve the top-k relevant Document chunks from ChromaDB.
  2. Format them into a structured context string.
  3. Fill the RAG prompt template.
  4. Call the Ollama llama3 LLM.
  5. Return the answer + source metadata.
"""

import logging
import re
from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

logger = logging.getLogger(__name__)

# ── Prompt ────────────────────────────────────────────────────────────────────

RAG_PROMPT_TEMPLATE = """\
You are a helpful AI assistant. Answer the question using ONLY the document \
excerpts provided below. Do NOT use external knowledge.

Rules:
- Answer directly and concisely. Do NOT begin with phrases like \
"Based on the provided documents" or end with phrases like \
"These are the achievements mentioned in the provided documents".
- Do NOT reference or mention the documents/context in your answer.
- Just state the facts as if you already know them.
- If the context does not contain enough information, respond with: \
"I don't have enough information to answer this question."

────────────────────────────────────────────────────────────────
CONTEXT:
{context}
────────────────────────────────────────────────────────────────

QUESTION: {question}

ANSWER:\
"""


class RAGChain:
    """
    Retrieval-Augmented Generation chain using Ollama (llama3) and a
    LangChain retriever backed by ChromaDB.

    Args:
        llm_model:       Ollama model name (e.g. ``"llama3"``).
        ollama_base_url: Base URL of the Ollama server.
        retriever:       Any LangChain-compatible retriever.
        temperature:     LLM temperature (lower = more deterministic).
    """

    def __init__(
        self,
        llm_model: str,
        ollama_base_url: str,
        retriever: Any,
        temperature: float = 0.1,
    ) -> None:
        logger.info(
            f"Initialising Ollama LLM: model='{llm_model}', url='{ollama_base_url}'"
        )
        self.llm = OllamaLLM(
            model=llm_model,
            base_url=ollama_base_url,
            temperature=temperature,
        )
        self.retriever = retriever
        self.prompt_template = PromptTemplate(
            template=RAG_PROMPT_TEMPLATE,
            input_variables=["context", "question"],
        )
        logger.info("RAGChain ready.")

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _build_context(self, docs: List[Document]) -> str:
        """
        Format retrieved Documents into a numbered context block.

        Each entry shows the source file (and page number for PDFs) followed
        by the chunk text, separated by a horizontal rule.
        """
        parts: List[str] = []
        for i, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page")
            header = f"[Excerpt {i} — {source}" + (f", p.{page}]" if page else "]")
            parts.append(f"{header}\n{doc.page_content}")
        return "\n\n---\n\n".join(parts)

    def _deduplicate_sources(self, docs: List[Document]) -> List[Dict]:
        """
        Build the source-document list for the API response.

        Deduplicates by (source, page) so the same page is not reported twice.
        Truncates ``content`` to 500 characters to keep responses lean.
        """
        seen: set = set()
        result: List[Dict] = []
        for doc in docs:
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page")
            key = f"{source}::{page}"
            if key not in seen:
                seen.add(key)
                result.append(
                    {
                        "content": doc.page_content[:500],
                        "source": source,
                        "page": page,
                    }
                )
        return result

    # ── Public interface ──────────────────────────────────────────────────────

    def query(self, question: str) -> Dict:
        """
        Run the RAG pipeline for a given question.

        Steps:
          1. Retrieve top-k chunks from ChromaDB.
          2. Build context string.
          3. Fill prompt template.
          4. Invoke Ollama LLM.
          5. Return ``{answer, source_documents}``.

        Args:
            question: Natural-language question from the user.

        Returns:
            Dict with keys ``answer`` (str) and ``source_documents`` (list).
        """
        logger.info(f"Query: {question[:120]!r}")

        # Step 1 — Retrieve
        docs: List[Document] = self.retriever.invoke(question)
        logger.info(f"Retrieved {len(docs)} chunk(s) from ChromaDB.")

        if not docs:
            return {
                "answer": (
                    "No relevant documents found in the knowledge base. "
                    "Please sync your Google Drive documents via POST /documents/sync."
                ),
            }

        # Step 2 — Build context
        context = self._build_context(docs)

        # Step 3 — Fill prompt
        prompt = self.prompt_template.format(context=context, question=question)

        # Step 4 — LLM
        logger.info("Sending prompt to Ollama…")
        answer: str = self.llm.invoke(prompt)
        logger.info("LLM response received.")

        # Step 5 — Strip residual filler phrases the LLM may still produce
        answer = self._strip_filler(answer.strip())

        return {"answer": answer}

    # ── Private helpers ───────────────────────────────────────────────────────

    _FILLER_PATTERNS = [
        r"^Based on (the )?provided documents[,.]?\s*",
        r"^According to (the )?provided documents[,.]?\s*",
        r"^Based on (the )?context[,.]?\s*",
        r"^According to (the )?context[,.]?\s*",
        r"[.\s]*These are (the )?\w+ mentioned in (the )?provided documents\.?\s*$",
        r"[.\s]*This (information |)is (from|based on) (the )?provided documents\.?\s*$",
    ]

    def _strip_filler(self, text: str) -> str:
        """Remove common LLM boilerplate phrases from the answer."""
        for pattern in self._FILLER_PATTERNS:
            text = re.sub(pattern, "", text, flags=re.IGNORECASE).strip()
        return text
