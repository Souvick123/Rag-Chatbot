"""
Document processor service.

Converts raw file bytes (PDF / DOCX / TXT / Google Docs) into a list of
LangChain Document objects, then splits them into overlapping chunks ready
for embedding.
"""

import io
import logging
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


# ── Private per-format extractors ────────────────────────────────────────────


def _extract_pdf(content: bytes, file_name: str, file_id: str) -> List[Document]:
    """Extract text from a PDF, one Document per page."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(content))
    docs: List[Document] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": file_name,
                        "file_id": file_id,
                        "page": page_num,
                    },
                )
            )
    logger.info(f"PDF '{file_name}': extracted {len(docs)} non-empty page(s).")
    return docs


def _extract_docx(content: bytes, file_name: str, file_id: str) -> List[Document]:
    """Extract text from a DOCX file as a single Document."""
    from docx import Document as DocxDocument

    doc = DocxDocument(io.BytesIO(content))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    full_text = "\n\n".join(paragraphs)
    logger.info(f"DOCX '{file_name}': extracted {len(paragraphs)} paragraph(s).")
    return [
        Document(
            page_content=full_text,
            metadata={"source": file_name, "file_id": file_id},
        )
    ]


def _extract_txt(content: bytes, file_name: str, file_id: str) -> List[Document]:
    """Extract text from a plain-text file as a single Document."""
    text = content.decode("utf-8", errors="replace")
    logger.info(f"TXT '{file_name}': extracted {len(text)} character(s).")
    return [
        Document(
            page_content=text,
            metadata={"source": file_name, "file_id": file_id},
        )
    ]


# ── Public processor class ────────────────────────────────────────────────────


class DocumentProcessor:
    """
    Dispatches file content to the correct extractor, then splits the
    resulting Documents into overlapping chunks for embedding.

    Args:
        chunk_size:    Maximum number of characters per chunk.
        chunk_overlap: Number of characters shared between adjacent chunks.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            # Split on logical boundaries first, then fall back to characters
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def process_file(
        self,
        content: bytes,
        file_name: str,
        file_id: str,
        mime_type: str,
    ) -> List[Document]:
        """
        Extract text from ``content`` and return a list of chunked Documents.

        Supported MIME types:
          - ``application/pdf``
          - ``application/vnd.google-apps.document``  (exported as PDF)
          - ``application/vnd.openxmlformats-officedocument.wordprocessingml.document``
          - ``text/plain``

        Returns:
            List of Document chunks with metadata: source, file_id, (page).

        Raises:
            ValueError: If the MIME type is not supported.
        """
        if mime_type in (
            "application/pdf",
            "application/vnd.google-apps.document",
        ):
            raw_docs = _extract_pdf(content, file_name, file_id)
        elif mime_type == (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ):
            raw_docs = _extract_docx(content, file_name, file_id)
        elif mime_type == "text/plain":
            raw_docs = _extract_txt(content, file_name, file_id)
        else:
            raise ValueError(
                f"Unsupported MIME type: '{mime_type}'. "
                "Supported: PDF, DOCX, TXT, Google Docs."
            )

        chunks = self.text_splitter.split_documents(raw_docs)
        logger.info(
            f"'{file_name}' → {len(raw_docs)} raw doc(s) split into {len(chunks)} chunk(s)."
        )
        return chunks
