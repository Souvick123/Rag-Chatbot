from typing import List, Optional

from pydantic import BaseModel, Field

from app.config import settings


# ─── Chat ─────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        description="The question to ask the RAG chatbot.",
    )
    conversation_id: Optional[str] = Field(
        None,
        description="Optional client-supplied ID to group messages in a conversation.",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "question": "What are the key findings in the Q4 financial report?",
                "conversation_id": "conv_abc123",
            }
        }
    }


class SourceDocument(BaseModel):
    content: str = Field(..., description="Excerpt from the source document chunk.")
    source: str = Field(..., description="Name of the originating file.")
    page: Optional[int] = Field(None, description="Page number (PDF only).")


class ChatResponse(BaseModel):
    answer: str = Field(..., description="LLM-generated answer.")
    conversation_id: Optional[str] = Field(None, description="Echoed conversation ID.")


# ─── Documents ────────────────────────────────────────────────────────────────

class SyncRequest(BaseModel):
    folder_id: Optional[str] = Field(
        default_factory=lambda: settings.GOOGLE_DRIVE_FOLDER_ID or None,
        description=(
            "Google Drive folder ID to sync. "
            "Leave blank to sync all supported files in the entire Drive."
        ),
    )

    model_config = {
        "json_schema_extra": {
            "example": {"folder_id": settings.GOOGLE_DRIVE_FOLDER_ID or ""}
        }
    }


class SyncResponse(BaseModel):
    status: str
    files_processed: int
    files_failed: int
    message: str


class DocumentInfo(BaseModel):
    file_id: str = Field(..., description="Google Drive file ID.")
    source: str = Field(..., description="File display name.")


class StatsResponse(BaseModel):
    total_chunks: int
    total_documents: int
    documents: List[DocumentInfo]
