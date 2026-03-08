"""
Chat router — POST /chat/

Accepts a natural-language question, runs the RAG pipeline, and returns
the LLM answer together with the source document excerpts used.
"""

import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException, status

from app.dependencies import get_rag_chain
from app.models import ChatRequest, ChatResponse
from app.services.rag_chain import RAGChain

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post(
    "/",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a question",
    description=(
        "Submit a natural-language question. The system retrieves the most "
        "relevant chunks from your indexed Google Drive documents and generates "
        "an answer using Ollama (llama3)."
    ),
    responses={
        503: {"description": "Ollama is not running or unreachable."},
        500: {"description": "Internal server error."},
    },
)
async def chat(
    request: ChatRequest,
    rag_chain: RAGChain = Depends(get_rag_chain),
) -> ChatResponse:
    """
    RAG Q&A endpoint.

    - Retrieves top-k relevant document chunks from ChromaDB.
    - Constructs a grounded prompt and queries Ollama llama3.
    - Returns the answer and the source excerpts.
    """
    logger.info(f"Chat request: {request.question[:100]!r}")

    try:
        result = rag_chain.query(request.question)
    except ConnectionRefusedError:
        logger.error("Ollama connection refused.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Could not connect to Ollama. "
                "Make sure Ollama is running: `ollama serve`"
            ),
        )
    except Exception as exc:
        logger.exception(f"Unexpected error during chat: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )

    return ChatResponse(
        answer=result["answer"],
        conversation_id=request.conversation_id or str(uuid.uuid4()),
    )
