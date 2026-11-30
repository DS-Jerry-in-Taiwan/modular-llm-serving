"""Stable media error codes, the error envelope and the contract exception."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .version import CONTRACT_VERSION, bounded_id

INVALID_REQUEST = "invalid_request"
UNKNOWN_CONFIG = "unknown_config"
UNSUPPORTED_PARAMETERS = "unsupported_parameters"
ASSET_NOT_FOUND = "asset_not_found"
QUEUE_FULL = "queue_full"
IDEMPOTENCY_CONFLICT = "idempotency_conflict"
MODEL_UNAVAILABLE = "model_unavailable"
ENGINE_START_FAILED = "engine_start_failed"
OUT_OF_MEMORY = "out_of_memory"
ENGINE_ERROR = "engine_error"
CANCELLED = "cancelled"
DEADLINE_EXCEEDED = "deadline_exceeded"
#: ``MediaJob.wait`` returned before the job was terminal.  Not a job state:
#: the job keeps running and ``wait`` may be called again.
WAIT_TIMEOUT = "wait_timeout"
#: The serving side refused work because it is shutting down.
ADMISSION_CLOSED = "admission_closed"

#: Default ``retryable`` flag per code (contract draft #42, section 4).
RETRYABLE: dict[str, bool] = {
    INVALID_REQUEST: False, UNKNOWN_CONFIG: False, UNSUPPORTED_PARAMETERS: False,
    ASSET_NOT_FOUND: False, QUEUE_FULL: True, IDEMPOTENCY_CONFLICT: False,
    MODEL_UNAVAILABLE: False, ENGINE_START_FAILED: True, OUT_OF_MEMORY: False,
    ENGINE_ERROR: False, CANCELLED: False, DEADLINE_EXCEEDED: False,
    WAIT_TIMEOUT: True, ADMISSION_CLOSED: True,
}
ERROR_CODES = frozenset(RETRYABLE)

_MAX_MESSAGE = 500


def _bounded_message(message: Any) -> str:
    text = str(message).strip() if message is not None else ""
    return (text or "media request failed")[:_MAX_MESSAGE]


@dataclass(frozen=True)
class ErrorEnvelope:
    """Same JSON shape as the V2 text ``ErrorEnvelope``."""

    code: str
    message: str
    request_id: str | None = None
    retryable: bool = False
    contract_version: int = CONTRACT_VERSION

    def __post_init__(self) -> None:
        bounded_id(self.code, "error code")
        if self.request_id is not None:
            bounded_id(self.request_id, "request_id")
        if (not isinstance(self.message, str) or not self.message or len(self.message) > _MAX_MESSAGE
                or type(self.retryable) is not bool or self.contract_version != CONTRACT_VERSION):
            raise ValueError("invalid error envelope")

    @classmethod
    def for_code(cls, code: str, message: Any = None, request_id: str | None = None) -> "ErrorEnvelope":
        return cls(code=code, message=_bounded_message(message or code.replace("_", " ")),
                   request_id=request_id, retryable=RETRYABLE.get(code, False))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> "ErrorEnvelope":
        if not isinstance(data, dict) or set(data) - {"code", "message", "request_id", "retryable", "contract_version"}:
            raise ValueError("malformed error envelope")
        return cls(**data)


class MediaError(Exception):
    """A media operation failed with a stable contract error code."""

    def __init__(self, code: str, message: Any = None, *, request_id: str | None = None):
        self.envelope = ErrorEnvelope.for_code(code, message, request_id)
        super().__init__(self.envelope.message)

    @property
    def code(self) -> str:
        return self.envelope.code

    @property
    def retryable(self) -> bool:
        return self.envelope.retryable


class InvalidMediaRequest(MediaError, ValueError):
    """Contract-level validation failed (code ``invalid_request``)."""

    def __init__(self, message: Any = None, *, request_id: str | None = None):
        super().__init__(INVALID_REQUEST, message, request_id=request_id)
