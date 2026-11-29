"""The application-facing media client interface."""
from __future__ import annotations

from enum import Enum
from typing import Protocol, Union, runtime_checkable

from .errors import ErrorEnvelope
from .schema import AssetRef, MediaGenerationRequest, MediaGenerationResult


class JobStatus(str, Enum):
    """Same values as the serving side's admission statuses."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    DEADLINE_EXCEEDED = "deadline_exceeded"

    @property
    def terminal(self) -> bool:
        return self not in {JobStatus.QUEUED, JobStatus.RUNNING}


WaitOutcome = Union[MediaGenerationResult, ErrorEnvelope]


@runtime_checkable
class MediaJob(Protocol):
    request_id: str

    def status(self) -> JobStatus: ...

    def cancel(self) -> bool:
        """Request cancellation; ``True`` only when this call changed the job."""
        ...

    def wait(self, timeout: float | None = None) -> WaitOutcome:
        """Block until terminal (or ``timeout``) and return a result or an error.

        A non-terminal job at timeout returns an ``ErrorEnvelope`` with code
        ``wait_timeout`` (retryable); ``wait`` may be called again.
        """
        ...


@runtime_checkable
class MediaClient(Protocol):
    def put_asset(self, data: bytes, media_type: str) -> AssetRef:
        """Store bytes; identical bytes always return the same ``sha256:`` ID."""
        ...

    def submit(self, request: MediaGenerationRequest) -> MediaJob:
        """Admit a request or raise ``MediaError`` (for example ``unknown_config``)."""
        ...

    def get(self, request_id: str) -> MediaJob | None: ...

    def fetch_asset(self, asset_id: str) -> bytes:
        """Return stored bytes or raise ``MediaError`` (``asset_not_found``)."""
        ...
