"""Versioned media generation contract.

Standalone by design: nothing here imports the rest of ``inference_lab``, so
the package can be installed on its own by applications (``video-studio``)
as the top-level ``media_contract`` distribution; see ``README.md`` here.
"""

from .client import JobStatus, MediaClient, MediaJob, WaitOutcome
from .errors import (
    ADMISSION_CLOSED, ASSET_NOT_FOUND, CANCELLED, DEADLINE_EXCEEDED, ENGINE_ERROR, ENGINE_START_FAILED,
    ERROR_CODES, IDEMPOTENCY_CONFLICT, INVALID_REQUEST, MODEL_UNAVAILABLE, OUT_OF_MEMORY, QUEUE_FULL,
    RETRYABLE, UNKNOWN_CONFIG, UNSUPPORTED_PARAMETERS, WAIT_TIMEOUT, ErrorEnvelope, InvalidMediaRequest,
    MediaError,
)
from .http_client import HttpMediaClient, HttpMediaJob
from .fake import FakeMediaClient, FakeMediaJob, fake_mp4_bytes, fake_result, request_fingerprint
from .schema import (
    ASSET_ID_PATTERN, MEDIA_KINDS, MEDIA_TYPES, RESERVED_MEDIA_KINDS, AssetRef, GuideClip, MediaGenerationRequest,
    MediaGenerationResult, MediaKind, asset_hex, check_asset_upload,
)
from .version import CONTRACT_VERSION, MEDIA_CONTRACT_VERSION, PACKAGE_VERSION

__version__ = PACKAGE_VERSION

__all__ = [
    "CONTRACT_VERSION", "MEDIA_CONTRACT_VERSION", "PACKAGE_VERSION", "__version__",
    "AssetRef", "GuideClip", "MediaGenerationRequest", "MediaGenerationResult", "MediaKind",
    "MEDIA_KINDS", "RESERVED_MEDIA_KINDS", "MEDIA_TYPES", "ASSET_ID_PATTERN", "asset_hex", "check_asset_upload",
    "JobStatus", "MediaClient", "MediaJob", "WaitOutcome",
    "ErrorEnvelope", "MediaError", "InvalidMediaRequest", "ERROR_CODES", "RETRYABLE",
    "INVALID_REQUEST", "UNKNOWN_CONFIG", "UNSUPPORTED_PARAMETERS", "ASSET_NOT_FOUND", "QUEUE_FULL",
    "IDEMPOTENCY_CONFLICT", "MODEL_UNAVAILABLE", "ENGINE_START_FAILED", "OUT_OF_MEMORY", "ENGINE_ERROR",
    "CANCELLED", "DEADLINE_EXCEEDED", "WAIT_TIMEOUT", "ADMISSION_CLOSED",
    "HttpMediaClient", "HttpMediaJob",
    "FakeMediaClient", "FakeMediaJob", "fake_mp4_bytes", "fake_result", "request_fingerprint",
]
