"""Media request, result and asset reference types with contract validation.

Validation here is contract level and model agnostic (bounds, per-kind inputs,
bounded identifiers).  Model-specific limits belong to the serving side's
engine profiles and are reported as ``unsupported_parameters``.
Every failure raises :class:`InvalidMediaRequest` (code ``invalid_request``).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
import re
from typing import Any, Literal

from .errors import InvalidMediaRequest
from .version import CONTRACT_VERSION, bounded_id

MediaKind = Literal["t2v", "extend", "flf"]
#: Kinds served by contract version 1.
MEDIA_KINDS = frozenset({"t2v", "extend", "flf"})
#: Kinds reserved for a later contract version; rejected as ``invalid_request``.
RESERVED_MEDIA_KINDS = frozenset({"i2v", "t2i", "i2i"})
MEDIA_TYPES = frozenset({"video/mp4", "image/png", "image/jpeg", "audio/wav"})
IMAGE_MEDIA_TYPES = frozenset({"image/png", "image/jpeg"})

ASSET_ID_PATTERN = re.compile(r"^sha256:([0-9a-f]{64})$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

MIN_SIDE, MAX_SIDE, SIDE_MULTIPLE = 256, 1280, 32
MIN_FRAMES, MAX_FRAMES = 5, 241
MAX_SEED = 2**63 - 1
MAX_PROMPT_CHARS = 4000
MIN_STEPS, MAX_STEPS = 1, 100
DEFAULT_DEADLINE_SECONDS, MAX_DEADLINE_SECONDS = 900, 3600


def _fail(message: str, request_id: Any = None) -> InvalidMediaRequest:
    rid = request_id if isinstance(request_id, str) and _ok_id(request_id) else None
    return InvalidMediaRequest(message, request_id=rid)


def _ok_id(value: str) -> bool:
    try:
        bounded_id(value, "id")
    except ValueError:
        return False
    return True


def _check_id(value: Any, name: str, request_id: Any = None) -> None:
    if not isinstance(value, str) or not _ok_id(value):
        raise _fail(f"{name} must be a bounded identifier", request_id)


def _int_in(value: Any, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


def asset_hex(asset_id: Any) -> str:
    """Return the hex digest of a ``sha256:<hex>`` asset ID or raise ``invalid_request``."""
    match = ASSET_ID_PATTERN.fullmatch(asset_id) if isinstance(asset_id, str) else None
    if match is None:
        raise _fail("asset_id must be sha256:<64 lowercase hex>")
    return match.group(1)


def check_asset_upload(data: Any, media_type: Any) -> None:
    """Contract checks for ``put_asset`` input; raises ``invalid_request``."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise _fail("asset data must be bytes")
    if media_type not in MEDIA_TYPES:
        raise _fail(f"media_type must be one of {', '.join(sorted(MEDIA_TYPES))}")


def _strict_fields(cls: type, data: Any, nested: dict[str, Any] | None = None) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise _fail(f"{cls.__name__} must be a JSON object")
    names = {f.name for f in fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise _fail(f"unknown {cls.__name__} fields: {', '.join(sorted(map(str, unknown)))}", data.get("request_id"))
    values = dict(data)
    for name, convert in (nested or {}).items():
        if values.get(name) is not None:
            values[name] = convert(values[name])
    try:
        return cls(**values)  # type: ignore[return-value]
    except InvalidMediaRequest:
        raise
    except TypeError as exc:  # missing required fields
        raise _fail(f"malformed {cls.__name__}: missing fields", data.get("request_id")) from exc


@dataclass(frozen=True)
class AssetRef:
    asset_id: str           # "sha256:<64 hex>" — a content address, never a path
    media_type: str

    def __post_init__(self) -> None:
        asset_hex(self.asset_id)
        if self.media_type not in MEDIA_TYPES:
            raise _fail(f"media_type must be one of {', '.join(sorted(MEDIA_TYPES))}")

    @property
    def sha256(self) -> str:
        return asset_hex(self.asset_id)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> "AssetRef":
        return _strict_fields(cls, data)  # type: ignore[return-value]


@dataclass(frozen=True)
class GuideClip:
    asset: AssetRef
    at_frame: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.asset, AssetRef) or self.asset.media_type != "video/mp4":
            raise _fail("guide asset must be a video/mp4 AssetRef")
        if not _int_in(self.at_frame, 0, MAX_FRAMES):
            raise _fail(f"guide at_frame must be an integer 0..{MAX_FRAMES}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> "GuideClip":
        return _strict_fields(cls, data, {"asset": AssetRef.from_dict})  # type: ignore[return-value]


@dataclass(frozen=True)
class MediaGenerationRequest:
    request_id: str
    kind: str
    config_id: str
    prompt: str
    width: int
    height: int
    frames: int
    seed: int
    steps: int | None = None
    first_image: AssetRef | None = None
    last_image: AssetRef | None = None
    guide: GuideClip | None = None
    with_audio: bool = True
    deadline_seconds: int = DEFAULT_DEADLINE_SECONDS
    idempotency_key: str | None = None
    contract_version: int = CONTRACT_VERSION

    def __post_init__(self) -> None:
        rid = self.request_id
        _check_id(rid, "request_id")
        if self.contract_version != CONTRACT_VERSION or type(self.contract_version) is not int:
            raise _fail(f"unsupported contract_version; serving supports {CONTRACT_VERSION}", rid)
        if not isinstance(self.kind, str):
            raise _fail("kind must be a string", rid)
        if self.kind in RESERVED_MEDIA_KINDS:
            raise _fail(f"kind {self.kind!r} is reserved and not supported by contract version {CONTRACT_VERSION}", rid)
        if self.kind not in MEDIA_KINDS:
            raise _fail(f"kind must be one of {', '.join(sorted(MEDIA_KINDS))}", rid)
        _check_id(self.config_id, "config_id", rid)
        if self.idempotency_key is not None:
            _check_id(self.idempotency_key, "idempotency_key", rid)
        if not isinstance(self.prompt, str) or not self.prompt.strip() or len(self.prompt) > MAX_PROMPT_CHARS:
            raise _fail(f"prompt must contain 1..{MAX_PROMPT_CHARS} characters", rid)
        for name in ("width", "height"):
            value = getattr(self, name)
            if not _int_in(value, MIN_SIDE, MAX_SIDE) or value % SIDE_MULTIPLE:
                raise _fail(f"{name} must be a multiple of {SIDE_MULTIPLE} in {MIN_SIDE}..{MAX_SIDE}", rid)
        if not _int_in(self.frames, MIN_FRAMES, MAX_FRAMES):
            raise _fail(f"frames must be an integer {MIN_FRAMES}..{MAX_FRAMES}", rid)
        if not _int_in(self.seed, 0, MAX_SEED):
            raise _fail("seed must be an integer 0..2**63-1", rid)
        if self.steps is not None and not _int_in(self.steps, MIN_STEPS, MAX_STEPS):
            raise _fail(f"steps must be null or an integer {MIN_STEPS}..{MAX_STEPS}", rid)
        if type(self.with_audio) is not bool:
            raise _fail("with_audio must be a boolean", rid)
        if not _int_in(self.deadline_seconds, 1, MAX_DEADLINE_SECONDS):
            raise _fail(f"deadline_seconds must be an integer 1..{MAX_DEADLINE_SECONDS}", rid)
        for name in ("first_image", "last_image"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, AssetRef) or value.media_type not in IMAGE_MEDIA_TYPES):
                raise _fail(f"{name} must be an image AssetRef", rid)
        if self.guide is not None and not isinstance(self.guide, GuideClip):
            raise _fail("guide must be a GuideClip", rid)
        self._check_kind_inputs(rid)

    def _check_kind_inputs(self, rid: str) -> None:
        present = {name for name in ("first_image", "last_image", "guide") if getattr(self, name) is not None}
        required = {"t2v": set(), "extend": {"guide"}, "flf": {"first_image", "last_image"}}[self.kind]
        missing, extra = required - present, present - required
        if missing:
            raise _fail(f"kind {self.kind} requires {', '.join(sorted(missing))}", rid)
        if extra:
            raise _fail(f"kind {self.kind} does not take {', '.join(sorted(extra))}", rid)

    @property
    def input_assets(self) -> tuple[AssetRef, ...]:
        """Every input asset the request references, in a stable order."""
        refs = [self.first_image, self.last_image, self.guide.asset if self.guide else None]
        return tuple(ref for ref in refs if ref is not None)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> "MediaGenerationRequest":
        return _strict_fields(cls, data, {  # type: ignore[return-value]
            "first_image": AssetRef.from_dict, "last_image": AssetRef.from_dict, "guide": GuideClip.from_dict,
        })


@dataclass(frozen=True)
class MediaGenerationResult:
    request_id: str
    run_id: str
    config_id: str
    output: AssetRef
    width: int
    height: int
    frames: int
    fps: int
    duration_seconds: float
    seed: int
    evidence_sha256: str
    contract_version: int = CONTRACT_VERSION

    def __post_init__(self) -> None:
        for name in ("request_id", "run_id", "config_id"):
            _check_id(getattr(self, name), name)
        if not isinstance(self.output, AssetRef):
            raise _fail("output must be an AssetRef", self.request_id)
        for name in ("width", "height", "frames", "fps"):
            if not _int_in(getattr(self, name), 1, 1_000_000):
                raise _fail(f"{name} must be a positive integer", self.request_id)
        duration = self.duration_seconds
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration < 0:
            raise _fail("duration_seconds must be a finite non-negative number", self.request_id)
        if not _int_in(self.seed, 0, MAX_SEED):
            raise _fail("seed must be an integer 0..2**63-1", self.request_id)
        if not isinstance(self.evidence_sha256, str) or not _SHA256.fullmatch(self.evidence_sha256):
            raise _fail("evidence_sha256 must be 64 lowercase hex", self.request_id)
        if self.contract_version != CONTRACT_VERSION:
            raise _fail("unsupported contract_version", self.request_id)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> "MediaGenerationResult":
        return _strict_fields(cls, data, {"output": AssetRef.from_dict})  # type: ignore[return-value]
