"""Content-addressed asset store for media inputs and outputs.

Layout under ``root``: ``<hex[:2]>/<hex>`` holds the bytes and
``<hex[:2]>/<hex>.json`` the index entry (media type, size, creation time,
last access time).  The root is chosen by the caller (local configuration,
outside the repo); :func:`default_asset_root` resolves the usual default.

Limits: each asset is at most ``max_asset_bytes`` (64 MB by default) and must
have one of the four contract ``MEDIA_TYPES``.  With ``max_total_bytes`` set,
a put that would exceed the cap first evicts the least recently used assets
(``put`` and ``fetch`` count as access).  Pinned assets are never evicted.

Pinning: whoever admits a job that references assets calls ``pin(*ids)``
(all or nothing; raises ``asset_not_found`` for a missing asset, so it doubles
as the existence check) and calls ``unpin(*ids)`` once that job is terminal.
Pins are counted, so two jobs referencing one asset need two unpins.  Pins
live in memory only: after a restart no job is queued or running.  The store
never calls back into its users, so callers may pin while holding their own
lock (lock order: caller's lock, then the store's).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Callable

from inference_lab.media_contract import (
    ASSET_NOT_FOUND, QUEUE_FULL, AssetRef, InvalidMediaRequest, MediaError, asset_hex, check_asset_upload,
)

DEFAULT_MAX_ASSET_BYTES = 64 * 1024 * 1024
#: Environment variable naming the asset store root (absolute path, outside the repo).
ASSET_ROOT_ENV = "INFERENCE_LAB_ASSET_ROOT"
_REPO_ROOT = Path(__file__).resolve().parents[2]


def default_asset_root(environ: Mapping[str, str] | None = None, *, home: str | os.PathLike[str] | None = None) -> Path:
    """``$INFERENCE_LAB_ASSET_ROOT`` or ``~/.cache/inference-lab/assets`` (next to the model cache).

    Raises ``ValueError`` for a relative path or one inside this repository.
    """
    env = os.environ if environ is None else environ
    raw = env.get(ASSET_ROOT_ENV)
    if raw:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            raise ValueError(f"{ASSET_ROOT_ENV} must be an absolute path")
    else:
        path = Path(home if home is not None else Path.home()) / ".cache" / "inference-lab" / "assets"
    path = path.resolve()
    if path == _REPO_ROOT or _REPO_ROOT in path.parents:
        raise ValueError("the asset store must live outside the repository")
    return path


def _mb(size: int) -> str:
    return f"{size / (1024 * 1024):g} MB"


class AssetStore:
    """Put is idempotent by content: the same bytes always give the same ID.

    Bytes re-uploaded under another media type keep the first stored type.
    """

    def __init__(self, root: str | os.PathLike[str], *, clock: Callable[[], float] = time.time,
                 max_asset_bytes: int = DEFAULT_MAX_ASSET_BYTES, max_total_bytes: int | None = None):
        if type(max_asset_bytes) is not int or max_asset_bytes <= 0:
            raise ValueError("max_asset_bytes must be a positive integer")
        if max_total_bytes is not None and (type(max_total_bytes) is not int or max_total_bytes <= 0):
            raise ValueError("max_total_bytes must be a positive integer or None")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._lock = threading.RLock()
        self.max_asset_bytes = max_asset_bytes
        self.max_total_bytes = max_total_bytes
        self._pins: Counter[str] = Counter()
        # digest -> (size_bytes, last_access); rebuilt from the index files.
        self._usage: dict[str, tuple[int, float]] = {}
        self._load_usage()

    def put(self, data: bytes, media_type: str) -> AssetRef:
        check_asset_upload(data, media_type)
        size = len(data) if not isinstance(data, memoryview) else data.nbytes
        if size > self.max_asset_bytes:
            raise InvalidMediaRequest(
                f"asset is {size} bytes; the per-asset limit is {_mb(self.max_asset_bytes)} ({self.max_asset_bytes} bytes)")
        if self.max_total_bytes is not None and size > self.max_total_bytes:
            raise InvalidMediaRequest(
                f"asset is {size} bytes; the asset store holds at most {self.max_total_bytes} bytes")
        blob = bytes(data)
        digest = hashlib.sha256(blob).hexdigest()
        with self._lock:
            existing = self.ref("sha256:" + digest)
            if existing is not None:
                self._touch(digest)
                return existing
            self._make_room(size)
            blob_path, index_path = self._paths(digest)
            blob_path.parent.mkdir(parents=True, exist_ok=True)
            self._write_atomic(blob_path, blob)
            now = self._clock()
            entry = {"media_type": media_type, "size_bytes": size, "created_at": now, "last_access": now}
            self._write_atomic(index_path, json.dumps(entry, sort_keys=True).encode())
            self._usage[digest] = (size, now)
            return AssetRef("sha256:" + digest, media_type)

    def fetch(self, asset_id: str) -> bytes:
        """Return the stored bytes or raise ``MediaError(asset_not_found)``."""
        digest = asset_hex(asset_id)
        with self._lock:
            if self.ref(asset_id) is None:
                raise MediaError(ASSET_NOT_FOUND, "asset is not in the store")
            data = self._paths(digest)[0].read_bytes()
            self._touch(digest)
            return data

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

    def pin(self, *asset_ids: str) -> None:
        """Protect assets from eviction until a matching ``unpin``; all or nothing."""
        with self._lock:
            digests = [asset_hex(asset_id) for asset_id in asset_ids]
            for asset_id in asset_ids:
                if self.ref(asset_id) is None:
                    raise MediaError(ASSET_NOT_FOUND, "asset is not in the store")
            self._pins.update(digests)

    def unpin(self, *asset_ids: str) -> None:
        """Release one pin per ID; unpinning an unpinned asset does nothing."""
        with self._lock:
            for asset_id in asset_ids:
                digest = asset_hex(asset_id)
                if self._pins[digest] > 1:
                    self._pins[digest] -= 1
                else:
                    self._pins.pop(digest, None)

    def is_pinned(self, asset_id: str) -> bool:
        with self._lock:
            return self._pins[asset_hex(asset_id)] > 0

    def total_bytes(self) -> int:
        with self._lock:
            return sum(size for size, _ in self._usage.values())

    def _make_room(self, incoming: int) -> None:
        """Evict LRU unpinned assets so ``incoming`` fits, or raise without evicting."""
        if self.max_total_bytes is None:
            return
        excess = self.total_bytes() + incoming - self.max_total_bytes
        if excess <= 0:
            return
        victims, freed = [], 0
        for digest, (size, _) in sorted(self._usage.items(), key=lambda item: (item[1][1], item[0])):
            if freed >= excess:
                break
            if self._pins[digest] > 0:
                continue
            victims.append(digest)
            freed += size
        if freed < excess:
            raise MediaError(QUEUE_FULL, "asset store is full of assets used by queued or running jobs; retry later")
        for digest in victims:
            self._evict(digest)

    def _evict(self, digest: str) -> None:
        blob_path, index_path = self._paths(digest)
        for path in (index_path, blob_path):  # index first: a blob without index is not visible
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        self._usage.pop(digest, None)

    def _touch(self, digest: str) -> None:
        now = self._clock()
        index_path = self._paths(digest)[1]
        entry = json.loads(index_path.read_text())
        entry["last_access"] = now
        self._write_atomic(index_path, json.dumps(entry, sort_keys=True).encode())
        self._usage[digest] = (int(entry["size_bytes"]), now)

    def _load_usage(self) -> None:
        for index_path in self.root.glob("??/*.json"):
            digest = index_path.stem
            if len(digest) != 64 or not (index_path.parent / digest).is_file():
                continue
            try:
                entry = json.loads(index_path.read_text())
                self._usage[digest] = (int(entry["size_bytes"]),
                                       float(entry.get("last_access", entry["created_at"])))
            except (OSError, ValueError, KeyError, TypeError):
                continue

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
