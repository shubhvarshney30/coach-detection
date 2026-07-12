"""Azure Blob helpers for model sync and job artifact persistence."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from app.config import settings

logger = logging.getLogger(__name__)


def blob_enabled() -> bool:
    return bool(
        settings.AZURE_STORAGE_CONNECTION_STRING
        or settings.AZURE_STORAGE_ACCOUNT_URL
    )


def _get_blob_client(blob_path: str):
    from azure.storage.blob import BlobClient, BlobServiceClient

    if settings.AZURE_STORAGE_CONNECTION_STRING:
        service = BlobServiceClient.from_connection_string(
            settings.AZURE_STORAGE_CONNECTION_STRING
        )
        return service.get_blob_client(
            container=settings.BLOB_CONTAINER,
            blob=blob_path,
        )

    # Account URL + DefaultAzureCredential (managed identity on ACA)
    from azure.identity import DefaultAzureCredential

    credential = DefaultAzureCredential()
    return BlobClient(
        account_url=settings.AZURE_STORAGE_ACCOUNT_URL.rstrip("/"),
        container_name=settings.BLOB_CONTAINER,
        blob_name=blob_path,
        credential=credential,
    )


def download_blob_to_path(blob_path: str, dest: Path) -> bool:
    """Download blob to local path. Returns False if blob missing or Blob disabled."""
    if not blob_enabled():
        return False
    try:
        client = _get_blob_client(blob_path)
        if not client.exists():
            logger.warning("Blob not found: %s/%s", settings.BLOB_CONTAINER, blob_path)
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = client.download_blob().readall()
        dest.write_bytes(data)
        logger.info("Downloaded blob %s → %s (%d bytes)", blob_path, dest, len(data))
        return True
    except Exception:
        logger.exception("Failed to download blob %s", blob_path)
        return False


def upload_bytes(blob_path: str, data: bytes, overwrite: bool = True) -> bool:
    if not blob_enabled():
        return False
    try:
        client = _get_blob_client(blob_path)
        client.upload_blob(data, overwrite=overwrite)
        logger.info("Uploaded %d bytes → %s/%s", len(data), settings.BLOB_CONTAINER, blob_path)
        return True
    except Exception:
        logger.exception("Failed to upload blob %s", blob_path)
        return False


def upload_file(blob_path: str, local_path: Path, overwrite: bool = True) -> bool:
    if not local_path.exists():
        return False
    return upload_bytes(blob_path, local_path.read_bytes(), overwrite=overwrite)


def sync_model_from_blob(
    local_path: Optional[Path] = None,
    force: bool = False,
) -> bool:
    """
    Ensure local YOLO weights exist by pulling from Blob Production path.
    """
    dest = Path(local_path or settings.YOLO_MODEL_PATH)
    if not dest.is_absolute():
        dest = settings.project_root / dest

    min_bytes = 1_000_000  # ignore empty or stub files
    if dest.exists() and dest.stat().st_size >= min_bytes and not force:
        logger.info("Local model present: %s (%d bytes)", dest, dest.stat().st_size)
        return True
    if not blob_enabled():
        logger.warning(
            "No local model at %s and Blob not configured",
            dest,
        )
        return dest.exists() and dest.stat().st_size >= min_bytes
    return download_blob_to_path(settings.MODEL_BLOB_PATH, dest)
