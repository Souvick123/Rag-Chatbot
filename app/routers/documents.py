"""
Documents router — /documents/*

Endpoints for syncing Google Drive files into ChromaDB, listing indexed
documents, viewing store statistics, and deleting documents.
"""

import logging
from typing import List

from fastapi import APIRouter, Depends, HTTPException, status

from app.dependencies import (
    get_document_processor,
    get_drive_service,
    get_vector_store,
)
from app.models import DocumentInfo, StatsResponse, SyncRequest, SyncResponse
from app.services.document_processor import DocumentProcessor
from app.services.google_drive import GoogleDriveService
from app.services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])


# ── POST /documents/sync ─────────────────────────────────────────────────────


@router.post(
    "/sync",
    response_model=SyncResponse,
    status_code=status.HTTP_200_OK,
    summary="Sync Google Drive → ChromaDB",
    description=(
        "Downloads all supported files from Google Drive (optionally restricted "
        "to a specific folder) and indexes them in ChromaDB. "
        "Re-syncing a file replaces its existing chunks.\n\n"
        "Supported formats: **PDF, DOCX, TXT, Google Docs** (exported as PDF)."
    ),
)
async def sync_documents(
    request: SyncRequest,
    vector_store: VectorStoreService = Depends(get_vector_store),
    drive_service: GoogleDriveService = Depends(get_drive_service),
    doc_processor: DocumentProcessor = Depends(get_document_processor),
) -> SyncResponse:
    """
    Full sync pipeline:

    1. List supported files from Google Drive (with optional folder filter).
    2. For each file:
       a. Download binary content.
       b. Extract & chunk text.
       c. Delete stale chunks from ChromaDB (idempotent).
       d. Embed & store new chunks.
    3. Return a summary of processed / failed files.
    """
    folder_id = request.folder_id or None
    logger.info(f"Starting Google Drive sync. folder_id={folder_id!r}")

    # ── 1. List files ─────────────────────────────────────────────────────────
    try:
        files = drive_service.list_files(folder_id=folder_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except Exception as exc:
        logger.exception(f"Failed to list Drive files: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        )

    if not files:
        return SyncResponse(
            status="completed",
            files_processed=0,
            files_failed=0,
            message="No supported files found in Google Drive.",
        )

    # ── 2. Process each file ──────────────────────────────────────────────────
    processed = 0
    failed = 0

    for file in files:
        file_name: str = file["name"]
        file_id: str = file["id"]
        mime_type: str = file["mimeType"]

        try:
            logger.info(f"Processing '{file_name}' ({mime_type}) …")

            # Download
            content = drive_service.download_file(file_id, mime_type)

            # Chunk
            chunks = doc_processor.process_file(
                content=content,
                file_name=file_name,
                file_id=file_id,
                mime_type=mime_type,
            )

            # Upsert (delete old + add new)
            vector_store.delete_by_file_id(file_id)
            vector_store.add_documents(chunks)

            processed += 1
            logger.info(f"  ✓ '{file_name}' → {len(chunks)} chunks stored.")

        except Exception as exc:
            failed += 1
            logger.error(f"  ✗ '{file_name}' failed: {exc}")

    msg = (
        f"Sync complete: {processed} file(s) indexed successfully, "
        f"{failed} failed."
    )
    logger.info(msg)

    return SyncResponse(
        status="completed",
        files_processed=processed,
        files_failed=failed,
        message=msg,
    )


# ── GET /documents/ ───────────────────────────────────────────────────────────


@router.get(
    "/",
    response_model=List[DocumentInfo],
    summary="List indexed documents",
    description="Returns every unique document currently stored in ChromaDB.",
)
async def list_documents(
    vector_store: VectorStoreService = Depends(get_vector_store),
) -> List[DocumentInfo]:
    try:
        sources = vector_store.get_all_sources()
        return [DocumentInfo(**s) for s in sources]
    except Exception as exc:
        logger.exception(f"list_documents error: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        )


# ── GET /documents/stats ──────────────────────────────────────────────────────


@router.get(
    "/stats",
    response_model=StatsResponse,
    summary="Vector store statistics",
    description="Returns chunk count, document count, and a document list.",
)
async def get_stats(
    vector_store: VectorStoreService = Depends(get_vector_store),
) -> StatsResponse:
    try:
        sources = vector_store.get_all_sources()
        total_chunks = vector_store.get_document_count()
        return StatsResponse(
            total_chunks=total_chunks,
            total_documents=len(sources),
            documents=[DocumentInfo(**s) for s in sources],
        )
    except Exception as exc:
        logger.exception(f"get_stats error: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        )


# ── DELETE /documents/{file_id} ───────────────────────────────────────────────


@router.delete(
    "/{file_id}",
    summary="Delete a document",
    description=(
        "Remove all chunks for the given Google Drive file ID from ChromaDB. "
        "This does NOT delete the file from Google Drive."
    ),
)
async def delete_document(
    file_id: str,
    vector_store: VectorStoreService = Depends(get_vector_store),
) -> dict:
    try:
        vector_store.delete_by_file_id(file_id)
        return {"message": f"Document '{file_id}' removed from the knowledge base."}
    except Exception as exc:
        logger.exception(f"delete_document error: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        )
