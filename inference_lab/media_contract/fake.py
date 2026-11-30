"""In-memory ``MediaClient`` for tests: no GPU, deterministic output bytes."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import threading
from typing import Any, Iterable

from . import errors
from .client import JobStatus, WaitOutcome
from .errors import ErrorEnvelope, InvalidMediaRequest, MediaError
from .schema import AssetRef, MediaGenerationRequest, MediaGenerationResult, asset_hex, check_asset_upload

FAKE_FPS = 24


def request_fingerprint(request: MediaGenerationRequest) -> str:
    """Canonical identity of a request apart from its idempotency key."""
    data = asdict(request)
    data.pop("idempotency_key", None)
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def fake_mp4_bytes(request: MediaGenerationRequest) -> bytes:
    """Small MP4-shaped bytes (``ftyp`` + ``mdat`` boxes), fixed per request content."""
    digest = hashlib.sha256(request_fingerprint(request).encode()).digest()
    ftyp = b"ftyp" + b"isom" + (512).to_bytes(4, "big") + b"isomiso2mp41"
    mdat = b"mdat" + b"fake-media:" + digest
    return b"".join(len(box).to_bytes(4, "big") + box for box in (ftyp, mdat))


def fake_result(request: MediaGenerationRequest, output: AssetRef, *, fps: int = FAKE_FPS,
                run_id: str | None = None) -> MediaGenerationResult:
    """The result a fake engine reports for ``request`` with output ``output``."""
    evidence = {"engine": "fake-media", "request": request_fingerprint(request), "output": output.asset_id}
    return MediaGenerationResult(
        request_id=request.request_id, run_id=run_id or request.request_id, config_id=request.config_id,
        output=output, width=request.width, height=request.height, frames=request.frames, fps=fps,
        duration_seconds=round(request.frames / fps, 6), seed=request.seed,
        evidence_sha256=hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest(),
    )


class FakeMediaJob:
    def __init__(self, request: MediaGenerationRequest, outcome: WaitOutcome):
        self.request_id = request.request_id
        self.request = request
        self._outcome = outcome

    def status(self) -> JobStatus:
        if isinstance(self._outcome, MediaGenerationResult):
            return JobStatus.COMPLETED
        if self._outcome.code == errors.CANCELLED:
            return JobStatus.CANCELLED
        if self._outcome.code == errors.DEADLINE_EXCEEDED:
            return JobStatus.DEADLINE_EXCEEDED
        return JobStatus.FAILED

    def cancel(self) -> bool:
        return False  # fake jobs are terminal as soon as they are submitted

    def wait(self, timeout: float | None = None) -> WaitOutcome:
        return self._outcome


class FakeMediaClient:
    """Completes every job at once with :func:`fake_mp4_bytes` as its output.

    ``config_ids`` (optional) is the known catalog; other IDs fail with
    ``unknown_config``.  :meth:`fail_next` injects an error code into the next
    submitted job's outcome.
    """

    def __init__(self, config_ids: Iterable[str] | None = None, *, fps: int = FAKE_FPS):
        self._config_ids = frozenset(config_ids) if config_ids is not None else None
        self._fps = fps
        self._assets: dict[str, tuple[bytes, str]] = {}
        self._jobs: dict[str, FakeMediaJob] = {}
        self._idempotency: dict[str, tuple[str, FakeMediaJob]] = {}
        self._inject: list[tuple[str, str | None]] = []
        self._lock = threading.RLock()

    def fail_next(self, code: str, message: str | None = None) -> None:
        if code not in errors.ERROR_CODES:
            raise ValueError(f"unknown error code {code!r}")
        with self._lock:
            self._inject.append((code, message))

    def put_asset(self, data: bytes, media_type: str) -> AssetRef:
        check_asset_upload(data, media_type)
        blob = bytes(data)
        ref = AssetRef("sha256:" + hashlib.sha256(blob).hexdigest(), media_type)
        with self._lock:
            stored = self._assets.setdefault(ref.asset_id, (blob, media_type))
        return AssetRef(ref.asset_id, stored[1])

    def fetch_asset(self, asset_id: str) -> bytes:
        asset_hex(asset_id)
        with self._lock:
            stored = self._assets.get(asset_id)
        if stored is None:
            raise MediaError(errors.ASSET_NOT_FOUND, "asset is not in the store")
        return stored[0]

    def submit(self, request: MediaGenerationRequest) -> FakeMediaJob:
        if not isinstance(request, MediaGenerationRequest):
            raise InvalidMediaRequest("request must be a MediaGenerationRequest")
        rid = request.request_id
        fingerprint = request_fingerprint(request)
        with self._lock:
            if request.idempotency_key is not None:
                previous = self._idempotency.get(request.idempotency_key)
                if previous is not None:
                    if previous[0] != fingerprint:
                        raise MediaError(errors.IDEMPOTENCY_CONFLICT, "idempotency key is bound to another request",
                                         request_id=rid)
                    return previous[1]
            if self._config_ids is not None and request.config_id not in self._config_ids:
                raise MediaError(errors.UNKNOWN_CONFIG, "config_id is not in the catalog", request_id=rid)
            for ref in request.input_assets:
                if ref.asset_id not in self._assets:
                    raise MediaError(errors.ASSET_NOT_FOUND, "input asset is not in the store", request_id=rid)
            if self._inject:
                code, message = self._inject.pop(0)
                outcome: WaitOutcome = ErrorEnvelope.for_code(code, message, rid)
            else:
                output = self.put_asset(fake_mp4_bytes(request), "video/mp4")
                outcome = fake_result(request, output, fps=self._fps)
            job = FakeMediaJob(request, outcome)
            self._jobs[rid] = job
            if request.idempotency_key is not None:
                self._idempotency[request.idempotency_key] = (fingerprint, job)
            return job

    def get(self, request_id: str) -> FakeMediaJob | None:
        with self._lock:
            return self._jobs.get(request_id)
