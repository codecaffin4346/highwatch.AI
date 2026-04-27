"""
Google Drive Connector — OAuth2 & Service Account support.
Handles file listing, downloading, and incremental sync.
"""

import io
import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

from app.config import settings

logger = logging.getLogger(__name__)

# Google Drive API scopes
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

# MIME types we process
SUPPORTED_MIME_TYPES = {
    "application/pdf": ".pdf",
    "application/vnd.google-apps.document": ".txt",  # exported as plain text
    "text/plain": ".txt",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
}

# Export MIME mapping for Google Workspace files
EXPORT_MIME_MAP = {
    "application/vnd.google-apps.document": "text/plain",
    "application/vnd.google-apps.spreadsheet": "text/csv",
}


class SyncDatabase:
    """SQLite-backed sync state tracker for incremental sync."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """Create the sync metadata table if it doesn't exist."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS drive_files (
                    file_id TEXT PRIMARY KEY,
                    file_name TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    modified_time TEXT NOT NULL,
                    local_path TEXT,
                    sync_status TEXT DEFAULT 'pending',
                    synced_at TEXT,
                    file_hash TEXT
                )
            """)
            conn.commit()

    def get_file_record(self, file_id: str) -> Optional[Dict]:
        """Get stored metadata for a file."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM drive_files WHERE file_id = ?", (file_id,)
            ).fetchone()
            return dict(row) if row else None

    def upsert_file(self, file_id: str, file_name: str, mime_type: str,
                    modified_time: str, local_path: str, sync_status: str = "synced"):
        """Insert or update a file record."""
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO drive_files (file_id, file_name, mime_type, modified_time, local_path, sync_status, synced_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_id) DO UPDATE SET
                    file_name = excluded.file_name,
                    mime_type = excluded.mime_type,
                    modified_time = excluded.modified_time,
                    local_path = excluded.local_path,
                    sync_status = excluded.sync_status,
                    synced_at = excluded.synced_at
            """, (file_id, file_name, mime_type, modified_time, local_path, sync_status, now))
            conn.commit()

    def get_all_files(self) -> List[Dict]:
        """Get all synced file records."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM drive_files WHERE sync_status = 'synced'"
            ).fetchall()
            return [dict(row) for row in rows]

    def remove_file(self, file_id: str) -> bool:
        """Remove a single file record from the sync database."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM drive_files WHERE file_id = ?", (file_id,)
            )
            conn.commit()
            return cursor.rowcount > 0

    def reset_all(self) -> int:
        """Remove all file records. Returns count of removed rows."""
        with sqlite3.connect(self.db_path) as conn:
            count = conn.execute("SELECT COUNT(*) FROM drive_files").fetchone()[0]
            conn.execute("DELETE FROM drive_files")
            conn.commit()
            return count


class GoogleDriveConnector:
    """Google Drive file connector with OAuth2 and Service Account support."""

    def __init__(self):
        self.service = None
        self.sync_db = SyncDatabase(settings.db_file)

    def authenticate(self) -> None:
        """Authenticate with Google Drive API."""
        creds = None

        if settings.DRIVE_AUTH_MODE == "service_account":
            creds = service_account.Credentials.from_service_account_file(
                settings.GOOGLE_APPLICATION_CREDENTIALS,
                scopes=SCOPES,
            )
            logger.info("Authenticated via Service Account")
        else:
            # OAuth2 flow
            token_path = Path(settings.GOOGLE_TOKEN_PATH)
            if token_path.exists():
                creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    creds.refresh(Request())
                else:
                    flow = InstalledAppFlow.from_client_secrets_file(
                        settings.GOOGLE_APPLICATION_CREDENTIALS, SCOPES
                    )
                    creds = flow.run_local_server(port=0)

                # Save token for future use
                with open(str(token_path), "w") as f:
                    f.write(creds.to_json())

            logger.info("Authenticated via OAuth2")

        self.service = build("drive", "v3", credentials=creds)

    def _ensure_authenticated(self):
        """Ensure we have an authenticated service."""
        if self.service is None:
            self.authenticate()

    def list_files(
        self,
        folder_id: Optional[str] = None,
        mime_types: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        List files from Google Drive with optional folder and mime type filtering.
        Handles pagination automatically.
        """
        self._ensure_authenticated()

        query_parts = ["trashed = false"]

        if folder_id:
            query_parts.append(f"'{folder_id}' in parents")

        if mime_types:
            mime_clauses = " or ".join(f"mimeType = '{mt}'" for mt in mime_types)
            query_parts.append(f"({mime_clauses})")
        else:
            # Default: fetch supported types
            mime_clauses = " or ".join(
                f"mimeType = '{mt}'" for mt in SUPPORTED_MIME_TYPES
            )
            query_parts.append(f"({mime_clauses})")

        query = " and ".join(query_parts)
        logger.info(f"Drive query: {query}")

        all_files = []
        page_token = None

        while True:
            response = self.service.files().list(
                q=query,
                spaces="drive",
                fields="nextPageToken, files(id, name, mimeType, modifiedTime, size)",
                pageToken=page_token,
                pageSize=100,
            ).execute()

            files = response.get("files", [])
            all_files.extend(files)
            logger.info(f"Fetched {len(files)} files (total: {len(all_files)})")

            page_token = response.get("nextPageToken")
            if not page_token:
                break

        return all_files

    def download_file(self, file_id: str, file_name: str, mime_type: str) -> Path:
        """
        Download a file from Google Drive.
        Google Docs are exported as plain text; other files are downloaded as-is.
        """
        self._ensure_authenticated()

        ext = SUPPORTED_MIME_TYPES.get(mime_type, ".bin")
        # For Google Docs exported as txt, adjust the filename
        if mime_type in EXPORT_MIME_MAP:
            safe_name = Path(file_name).stem + ext
        else:
            safe_name = file_name

        # Sanitize filename
        safe_name = "".join(c if c.isalnum() or c in ".-_ " else "_" for c in safe_name)
        local_path = settings.documents_path / f"{file_id}_{safe_name}"

        if mime_type in EXPORT_MIME_MAP:
            # Export Google Workspace files
            export_mime = EXPORT_MIME_MAP[mime_type]
            request = self.service.files().export_media(
                fileId=file_id, mimeType=export_mime
            )
        else:
            # Download binary files
            request = self.service.files().get_media(fileId=file_id)

        buffer = io.BytesIO()
        downloader = MediaIoBaseDownload(buffer, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()

        with open(local_path, "wb") as f:
            f.write(buffer.getvalue())

        logger.info(f"Downloaded: {file_name} → {local_path}")
        return local_path

    def sync_drive(
        self, folder_id: Optional[str] = None
    ) -> Tuple[int, int, List[Dict]]:
        """
        Sync documents from Google Drive with incremental support.

        Returns:
            Tuple of (documents_synced, documents_skipped, synced_file_records)
        """
        self._ensure_authenticated()

        target_folder = folder_id or settings.DRIVE_FOLDER_ID
        files = self.list_files(folder_id=target_folder)

        synced = 0
        skipped = 0
        synced_records = []

        for file_info in files:
            file_id = file_info["id"]
            file_name = file_info["name"]
            mime_type = file_info["mimeType"]
            modified_time = file_info["modifiedTime"]

            # Skip unsupported mime types
            if mime_type not in SUPPORTED_MIME_TYPES:
                logger.debug(f"Skipping unsupported type: {mime_type} ({file_name})")
                continue

            # Check for incremental sync — skip if not modified
            existing = self.sync_db.get_file_record(file_id)
            if existing and existing["modified_time"] == modified_time:
                logger.info(f"Skipping (unchanged): {file_name}")
                skipped += 1
                synced_records.append(existing)
                continue

            # Download the file
            try:
                local_path = self.download_file(file_id, file_name, mime_type)

                # Update sync database
                self.sync_db.upsert_file(
                    file_id=file_id,
                    file_name=file_name,
                    mime_type=mime_type,
                    modified_time=modified_time,
                    local_path=str(local_path),
                    sync_status="synced",
                )

                record = self.sync_db.get_file_record(file_id)
                synced_records.append(record)
                synced += 1
                logger.info(f"Synced: {file_name}")

            except Exception as e:
                logger.error(f"Failed to sync {file_name}: {e}")
                self.sync_db.upsert_file(
                    file_id=file_id,
                    file_name=file_name,
                    mime_type=mime_type,
                    modified_time=modified_time,
                    local_path="",
                    sync_status="error",
                )

        return synced, skipped, synced_records

    def get_all_synced_files(self) -> List[Dict]:
        """Get all successfully synced files from the database."""
        return self.sync_db.get_all_files()
