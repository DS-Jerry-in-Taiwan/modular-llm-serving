"""Content-addressed asset store for media inputs and outputs.

Layout under ``root``: ``<hex[:2]>/<hex>`` holds the bytes and
``<hex[:2]>/<hex>.json`` the index entry (media type, size, creation time).
The root is chosen by the caller (local configuration, outside the repo).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Callable

from inference_lab.media_contract import ASSET_NOT_FOUND, AssetRef, MediaError, asset_hex, check_asset_upload


class AssetStore:
    """Put is idempotent by content: the same bytes always give the same ID.

    Bytes re-uploaded under another media type keep the first stored type.
    """

    def __init__(self, root: str | os.PathLike[str], *, clock: Callable[[], float] = time.time):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._lock = threading.RLock()

    def put(self, data: bytes, media_type: str) -> AssetRef:
        check_asset_upload(data, media_type)
        blob = bytes(data)
        digest = hashlib.sha256(blob).hexdigest()
        with self._lock:
            existing = self.ref("sha256:" + digest)
            if existing is not None:
                return existing
            blob_path, index_path = self._paths(digest)
            blob_path.parent.mkdir(parents=True, exist_ok=True)
            self._write_atomic(blob_path, blob)
            entry = {"media_type": media_type, "size_bytes": len(blob), "created_at": self._clock()}
            self._write_atomic(index_path, json.dumps(entry, sort_keys=True).encode())
            return AssetRef("sha256:" + digest, media_type)

    def fetch(self, asset_id: str) -> bytes:
        """Return the stored bytes or raise ``MediaError(asset_not_found)``."""
        digest = asset_hex(asset_id)
        with self._lock:
            if self.ref(asset_id) is None:
                raise MediaError(ASSET_NOT_FOUND, "asset is not in the store")
            return self._paths(digest)[0].read_bytes()

    def exists(self, asset_id: str) -> bool:
        return self.ref(asset_id) is not None

    def ref(self, asset_id: str) -> AssetRef | None:
        """The stored ``AssetRef`` (with its media type), or ``None``."""
        digest = asset_hex(asset_id)
        blob_path, index_path = self._paths(digest)
        with self._lock:
            if not blob_path.is_file() or not index_path.is_file():
                return None
            entry = json.loads(index_path.read_text())
            return AssetRef("sha256:" + digest, entry["media_type"])

    def _paths(self, digest: str) -> tuple[Path, Path]:
        shard = self.root / digest[:2]
        return shard / digest, shard / f"{digest}.json"

    @staticmethod
    def _write_atomic(path: Path, data: bytes) -> None:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise
