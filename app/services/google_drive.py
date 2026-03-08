"""
Google Drive API v3 service.

Handles OAuth2 authentication, file listing, and file downloads.
Supports: PDF, DOCX, TXT, and Google Docs (exported as PDF).
"""

import io
import logging
import os
from typing import List, Optional

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

logger = logging.getLogger(__name__)

# Read-only access is sufficient for downloading documents
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

# MIME types the system can process
SUPPORTED_MIME_TYPES: List[str] = [
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/plain",
    "application/vnd.google-apps.document",  # exported as PDF
]


class GoogleDriveService:
    """Wraps the Google Drive API v3 with lazy OAuth2 authentication."""

    def __init__(self, credentials_file: str, token_file: str) -> None:
        self.credentials_file = credentials_file
        self.token_file = token_file
        self._service = None  # lazy — authenticated on first use

    # ── Authentication ────────────────────────────────────────────────────────

    @property
    def service(self):
        """Return authenticated Drive service, initialising it if necessary."""
        if self._service is None:
            self._service = self._authenticate()
        return self._service

    def _authenticate(self):
        """
        Perform OAuth2 authentication.

        Flow:
        1. Try loading a saved token from disk.
        2. Refresh if expired.
        3. Run the local browser-based OAuth flow if no valid token exists.
        4. Persist the new token to disk for future runs.
        """
        creds: Optional[Credentials] = None

        if os.path.exists(self.token_file):
            creds = Credentials.from_authorized_user_file(self.token_file, SCOPES)
            logger.info("Loaded existing Google OAuth token.")

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                logger.info("Refreshing expired Google OAuth token…")
                creds.refresh(Request())
            else:
                if not os.path.exists(self.credentials_file):
                    raise FileNotFoundError(
                        f"Google credentials file not found: '{self.credentials_file}'\n"
                        "Download 'credentials.json' from the Google Cloud Console "
                        "(APIs & Services → Credentials → OAuth 2.0 Client IDs) "
                        "and place it in the credentials/ folder."
                    )
                logger.info("Starting Google OAuth2 browser flow…")
                flow = InstalledAppFlow.from_client_secrets_file(
                    self.credentials_file, SCOPES
                )
                # Use a fixed port so the redirect_uri never changes.
                # Register http://localhost:8080/ in Google Cloud Console:
                # APIs & Services → Credentials → OAuth 2.0 Client ID → Authorised redirect URIs
                creds = flow.run_local_server(port=8080)

            # Persist token
            os.makedirs(os.path.dirname(os.path.abspath(self.token_file)), exist_ok=True)
            with open(self.token_file, "w") as fh:
                fh.write(creds.to_json())
            logger.info(f"Google OAuth token saved to: {self.token_file}")

        return build("drive", "v3", credentials=creds)

    # ── File Listing ──────────────────────────────────────────────────────────

    def list_files(
        self,
        folder_id: Optional[str] = None,
        page_size: int = 100,
    ) -> List[dict]:
        """
        List all supported files in Google Drive (with pagination).

        Args:
            folder_id: Restrict listing to a specific folder. None = entire Drive.
            page_size:  Number of results per API page (max 1000).

        Returns:
            List of file metadata dicts: {id, name, mimeType, modifiedTime, size}.
        """
        # Build MIME-type filter
        mime_filter = " or ".join(
            [f"mimeType = '{m}'" for m in SUPPORTED_MIME_TYPES]
        )
        query = f"trashed = false and ({mime_filter})"
        if folder_id:
            query += f" and '{folder_id}' in parents"

        files: List[dict] = []
        page_token: Optional[str] = None

        while True:
            response = (
                self.service.files()
                .list(
                    q=query,
                    pageSize=page_size,
                    fields="nextPageToken, files(id, name, mimeType, modifiedTime, size)",
                    pageToken=page_token,
                )
                .execute()
            )
            batch = response.get("files", [])
            files.extend(batch)
            logger.debug(f"Fetched {len(batch)} files (total so far: {len(files)}).")

            page_token = response.get("nextPageToken")
            if not page_token:
                break

        logger.info(f"Listed {len(files)} supported file(s) from Google Drive.")
        return files

    # ── File Download ─────────────────────────────────────────────────────────

    def download_file(self, file_id: str, mime_type: str) -> bytes:
        """
        Download a file's binary content from Google Drive.

        Google Docs are exported as PDF since they have no binary representation.

        Args:
            file_id:   Google Drive file ID.
            mime_type: MIME type of the file.

        Returns:
            Raw bytes of the file content.
        """
        if mime_type == "application/vnd.google-apps.document":
            # Export native Google Doc → PDF
            request = self.service.files().export_media(
                fileId=file_id, mimeType="application/pdf"
            )
        else:
            request = self.service.files().get_media(fileId=file_id)

        buffer = io.BytesIO()
        downloader = MediaIoBaseDownload(buffer, request)
        done = False
        while not done:
            status, done = downloader.next_chunk()
            if status:
                pct = int(status.progress() * 100)
                logger.debug(f"Download progress for {file_id}: {pct}%")

        return buffer.getvalue()
