"""In-process ``MediaClient`` that submits through the real admission queue."""
from __future__ import annotations

from inference_lab.media_contract import (
    CANCELLED, DEADLINE_EXCEEDED, ENGINE_ERROR, ENGINE_START_FAILED, WAIT_TIMEOUT, AssetRef, ErrorEnvelope,
    InvalidMediaRequest, JobStatus, MediaError, MediaGenerationRequest, MediaGenerationResult, WaitOutcome,
)

from ..serving.admission import AdmissionQueue, AdmissionRejected, AdmissionResult, AdmissionStatus, JobHandle
from ..serving.supervisor import SupervisorError
from .assets import AssetStore


def outcome_from_admission(result: AdmissionResult) -> WaitOutcome:
    """Map a terminal admission result to a media result or a bounded error."""
    rid = result.request_id
    if result.status is AdmissionStatus.COMPLETED:
        if isinstance(result.value, MediaGenerationResult):
            return result.value
        return ErrorEnvelope.for_code(ENGINE_ERROR, "engine returned no media result", rid)
    if result.status is AdmissionStatus.CANCELLED:
        return ErrorEnvelope.for_code(CANCELLED, "media job was cancelled", rid)
    if result.status is AdmissionStatus.DEADLINE_EXCEEDED:
        return ErrorEnvelope.for_code(DEADLINE_EXCEEDED, "media job deadline exceeded", rid)
    error = result.error
    if isinstance(error, MediaError):
        return ErrorEnvelope.for_code(error.code, error.envelope.message, rid)
    if isinstance(error, SupervisorError):
        return ErrorEnvelope.for_code(ENGINE_START_FAILED, "media engine could not be started", rid)
    # Raw engine output never crosses the contract.
    return ErrorEnvelope.for_code(ENGINE_ERROR, "media engine failed", rid)


class LocalMediaJob:
    def __init__(self, handle: JobHandle):
        self._handle = handle
        self.request_id = handle.request_id

    def status(self) -> JobStatus:
        return JobStatus(self._handle.status.value)

    def cancel(self) -> bool:
        return self._handle.cancel()

    def wait(self, timeout: float | None = None) -> WaitOutcome:
        try:
            result = self._handle.result(timeout)
        except TimeoutError:
            return ErrorEnvelope.for_code(WAIT_TIMEOUT, "media job is not terminal yet", self.request_id)
        return outcome_from_admission(result)


class LocalMediaClient:
    """In-process client over one ``AdmissionQueue`` and one ``AssetStore``.

    The client attaches ``assets`` to the queue as its media asset store, so a
    submitted job's input assets stay pinned (safe from eviction) until the
    job is terminal.  A queue already bound to another store is refused.
    """

    def __init__(self, queue: AdmissionQueue, assets: AssetStore):
        self.queue = queue
        self.assets = assets
        queue.use_media_assets(assets)

    def put_asset(self, data: bytes, media_type: str) -> AssetRef:
        return self.assets.put(data, media_type)

    def fetch_asset(self, asset_id: str) -> bytes:
        return self.assets.fetch(asset_id)

    def submit(self, request: MediaGenerationRequest) -> LocalMediaJob:
        if not isinstance(request, MediaGenerationRequest):
            raise InvalidMediaRequest("request must be a MediaGenerationRequest")
        try:
            handle = self.queue.submit(request, timeout=request.deadline_seconds)
        except AdmissionRejected as exc:
            raise MediaError(exc.code, str(exc), request_id=request.request_id) from exc
        return LocalMediaJob(handle)

    def get(self, request_id: str) -> LocalMediaJob | None:
        """Return the media job for ``request_id``; text jobs share the ID space but are ``None`` here."""
        handle = self.queue.get(request_id)
        if handle is None or not isinstance(handle.request, MediaGenerationRequest):
            return None
        return LocalMediaJob(handle)
