"""Engine profiles: pinned, server-side JSON describing how a media config runs.

A profile names everything a ``config_id`` means: the engine kind and its
pinned source revisions (for ComfyUI also its custom nodes), the model files
by repository, revision, size and SHA-256, the engine launch flags, the
internal graph template (optionally overridden per kind by
``graph_templates``), defaults and the limits admission enforces.

Like ``inference_lab.config`` the loader fails closed: a missing or malformed
pin, an unknown key or an out-of-range limit raises :class:`ProfileError`.
Profiles live as ``<config_id>.json`` files in a catalog directory
(:data:`DEFAULT_PROFILE_DIR`, next to the experiment configs).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path, PurePosixPath
import re
from typing import Any

from inference_lab.media_contract.schema import (
    MAX_FRAMES, MAX_SIDE, MAX_STEPS, MEDIA_KINDS, MIN_FRAMES, MIN_SIDE, MIN_STEPS,
)
from inference_lab.media_contract.version import bounded_id

SCHEMA_VERSION = 1
ENGINE_KINDS = frozenset({"comfyui", "fake-media", "llama-server"})
#: Engine kinds that cannot run without model files.
MODEL_ENGINE_KINDS = frozenset({"comfyui", "llama-server"})
DEFAULT_PROFILE_DIR = Path(__file__).resolve().parents[2] / "experiments" / "engine_profiles"

_REVISION = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_REPOSITORY = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_SEGMENT = re.compile(r"^[A-Za-z0-9_.+-]+$")
_MAX_TEXT = 200
_MAX_FLAGS = 64


class ProfileError(ValueError):
    """An engine profile is missing a pin or is malformed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ProfileError(message)


def _object(data: Any, where: str, required: set[str], optional: set[str] = frozenset()) -> dict[str, Any]:
    _require(isinstance(data, dict), f"{where} must be a JSON object")
    missing = required - set(data)
    _require(not missing, f"{where} is missing {', '.join(sorted(missing))}")
    unknown = set(data) - required - set(optional)
    _require(not unknown, f"{where} has unknown fields {', '.join(sorted(map(str, unknown)))}")
    return data


def _ident(value: Any, where: str) -> str:
    try:
        return bounded_id(value, where)
    except (TypeError, ValueError) as exc:
        raise ProfileError(f"{where} must be a bounded identifier") from exc


def _text(value: Any, where: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    _require(isinstance(value, str) and 0 < len(value) <= _MAX_TEXT and value.isprintable(),
             f"{where} must be a printable string of 1..{_MAX_TEXT} characters")
    return value


def _int(value: Any, where: str, low: int, high: int) -> int:
    _require(type(value) is int and low <= value <= high, f"{where} must be an integer {low}..{high}")
    return value


def _relative_path(value: Any, where: str) -> str:
    _require(isinstance(value, str) and 0 < len(value) <= _MAX_TEXT and "\\" not in value,
             f"{where} must be a relative POSIX path")
    parts = value.split("/")
    _require(all(part not in ("", ".", "..") and _SEGMENT.fullmatch(part) for part in parts),
             f"{where} must be a relative path without '..' or empty segments")
    return str(PurePosixPath(value))


@dataclass(frozen=True)
class RevisionPin:
    """A source tree pinned to an immutable 40-hex git commit."""

    name: str
    repository: str
    revision: str

    @classmethod
    def from_dict(cls, data: Any, where: str) -> "RevisionPin":
        data = _object(data, where, {"name", "repository", "revision"})
        _require(isinstance(data["repository"], str) and bool(_REPOSITORY.fullmatch(data["repository"])),
                 f"{where}.repository must be owner/name")
        _require(isinstance(data["revision"], str) and bool(_REVISION.fullmatch(data["revision"])),
                 f"{where}.revision must be an immutable 40-character commit")
        return cls(_ident(data["name"], f"{where}.name"), data["repository"], data["revision"])


@dataclass(frozen=True)
class ModelPin:
    """One model file: where it comes from and where it lives under the models root."""

    role: str               # e.g. "diffusion", "text_encoder", "vae", "lora"
    repository: str
    revision: str
    filename: str           # path inside the source repository
    path: str               # path relative to the configured models root
    size_bytes: int
    sha256: str
    format: str             # "gguf" or "safetensors"
    license: str | None = None

    @classmethod
    def from_dict(cls, data: Any, where: str) -> "ModelPin":
        data = _object(data, where, {"role", "repository", "revision", "filename", "path", "size_bytes",
                                     "sha256", "format"}, {"license"})
        _require(isinstance(data["repository"], str) and bool(_REPOSITORY.fullmatch(data["repository"])),
                 f"{where}.repository must be owner/name")
        _require(isinstance(data["revision"], str) and bool(_REVISION.fullmatch(data["revision"])),
                 f"{where}.revision must be an immutable 40-character commit")
        _require(isinstance(data["sha256"], str) and bool(_SHA256.fullmatch(data["sha256"])),
                 f"{where}.sha256 must be 64 lowercase hexadecimal characters")
        _require(data["format"] in ("gguf", "safetensors"), f"{where}.format must be gguf or safetensors")
        path = _relative_path(data["path"], f"{where}.path")
        _require(path.endswith("." + data["format"]), f"{where}.path must end with .{data['format']}")
        return cls(
            role=_ident(data["role"], f"{where}.role"),
            repository=data["repository"],
            revision=data["revision"],
            filename=_relative_path(data["filename"], f"{where}.filename"),
            path=path,
            size_bytes=_int(data["size_bytes"], f"{where}.size_bytes", 1, 2**50),
            sha256=data["sha256"],
            format=data["format"],
            license=_text(data.get("license"), f"{where}.license", optional=True),
        )


@dataclass(frozen=True)
class ProfileDefaults:
    steps: int
    fps: int
    #: ``extend``: how many frames from the end of the guide clip are anchored (``None`` = the whole clip).
    guide_frames: int | None = None
    #: Negative conditioning text for templates that take one (server-side, never from a request).
    negative_prompt: str | None = None

    @classmethod
    def from_dict(cls, data: Any) -> "ProfileDefaults":
        data = _object(data, "defaults", {"steps", "fps"}, {"guide_frames", "negative_prompt"})
        guide_frames = data.get("guide_frames")
        if guide_frames is not None:
            guide_frames = _int(guide_frames, "defaults.guide_frames", 1, MAX_FRAMES)
        return cls(_int(data["steps"], "defaults.steps", MIN_STEPS, MAX_STEPS),
                   _int(data["fps"], "defaults.fps", 1, 120), guide_frames,
                   _text(data.get("negative_prompt"), "defaults.negative_prompt", optional=True))


@dataclass(frozen=True)
class ProfileLimits:
    """Model-specific limits; every request parameter outside them is ``unsupported_parameters``.

    Sizes are either an explicit ``allowed_sizes`` list of ``[width, height]``
    or a range (``min_side``..``max_side`` in steps of ``side_multiple``),
    optionally capped by ``max_pixels``.  Frame counts must satisfy
    ``frames % frames_modulus == frames_offset`` (e.g. 8k+1 is modulus 8,
    offset 1) within ``min_frames``..``max_frames``.
    """

    min_frames: int
    max_frames: int
    frames_modulus: int
    frames_offset: int
    min_steps: int
    max_steps: int
    supports_audio: bool
    allowed_sizes: tuple[tuple[int, int], ...] | None = None
    min_side: int | None = None
    max_side: int | None = None
    side_multiple: int | None = None
    max_pixels: int | None = None

    @classmethod
    def from_dict(cls, data: Any) -> "ProfileLimits":
        size_keys = {"allowed_sizes", "min_side", "max_side", "side_multiple", "max_pixels"}
        data = _object(data, "limits", {"min_frames", "max_frames", "frames_modulus", "frames_offset",
                                        "min_steps", "max_steps", "supports_audio"}, size_keys)
        min_frames = _int(data["min_frames"], "limits.min_frames", MIN_FRAMES, MAX_FRAMES)
        max_frames = _int(data["max_frames"], "limits.max_frames", min_frames, MAX_FRAMES)
        modulus = _int(data["frames_modulus"], "limits.frames_modulus", 1, MAX_FRAMES)
        offset = _int(data["frames_offset"], "limits.frames_offset", 0, modulus - 1)
        _require(any(f % modulus == offset for f in range(min_frames, max_frames + 1)),
                 "limits allow no frame count")
        min_steps = _int(data["min_steps"], "limits.min_steps", MIN_STEPS, MAX_STEPS)
        max_steps = _int(data["max_steps"], "limits.max_steps", min_steps, MAX_STEPS)
        _require(type(data["supports_audio"]) is bool, "limits.supports_audio must be a boolean")

        sizes = None
        min_side = max_side = multiple = None
        if "allowed_sizes" in data:
            _require(not ({"min_side", "max_side", "side_multiple"} & set(data)),
                     "limits use either allowed_sizes or min_side/max_side/side_multiple")
            raw = data["allowed_sizes"]
            _require(isinstance(raw, list) and 0 < len(raw) <= 64, "limits.allowed_sizes must be a non-empty list")
            parsed = []
            for index, pair in enumerate(raw):
                _require(isinstance(pair, list) and len(pair) == 2, f"limits.allowed_sizes[{index}] must be [w, h]")
                parsed.append((_int(pair[0], f"limits.allowed_sizes[{index}][0]", MIN_SIDE, MAX_SIDE),
                               _int(pair[1], f"limits.allowed_sizes[{index}][1]", MIN_SIDE, MAX_SIDE)))
            sizes = tuple(parsed)
        else:
            missing = {"min_side", "max_side", "side_multiple"} - set(data)
            _require(not missing, f"limits is missing {', '.join(sorted(missing))} (or allowed_sizes)")
            min_side = _int(data["min_side"], "limits.min_side", MIN_SIDE, MAX_SIDE)
            max_side = _int(data["max_side"], "limits.max_side", min_side, MAX_SIDE)
            multiple = _int(data["side_multiple"], "limits.side_multiple", 1, MAX_SIDE)
        max_pixels = None
        if "max_pixels" in data:
            max_pixels = _int(data["max_pixels"], "limits.max_pixels", MIN_SIDE * MIN_SIDE, MAX_SIDE * MAX_SIDE)
        return cls(min_frames, max_frames, modulus, offset, min_steps, max_steps, data["supports_audio"],
                   sizes, min_side, max_side, multiple, max_pixels)

    def size_problem(self, width: int, height: int) -> str | None:
        if self.allowed_sizes is not None and (width, height) not in self.allowed_sizes:
            return f"size {width}x{height} is not one of the profile's allowed sizes"
        if self.allowed_sizes is None:
            for name, value in (("width", width), ("height", height)):
                if not self.min_side <= value <= self.max_side or value % self.side_multiple:
                    return (f"{name} {value} must be a multiple of {self.side_multiple} "
                            f"in {self.min_side}..{self.max_side}")
        if self.max_pixels is not None and width * height > self.max_pixels:
            return f"size {width}x{height} exceeds the profile's {self.max_pixels} pixels"
        return None

    def frames_problem(self, frames: int) -> str | None:
        if not self.min_frames <= frames <= self.max_frames:
            return f"frames must be {self.min_frames}..{self.max_frames}"
        if frames % self.frames_modulus != self.frames_offset:
            return f"frames must be {self.frames_modulus}k+{self.frames_offset}"
        return None

    def steps_problem(self, steps: int) -> str | None:
        if not self.min_steps <= steps <= self.max_steps:
            return f"steps must be {self.min_steps}..{self.max_steps}"
        return None


@dataclass(frozen=True)
class EngineProfile:
    """One immutable engine profile.  ``config_id`` is its identity everywhere."""

    config_id: str
    engine_kind: str
    engine: RevisionPin
    custom_nodes: tuple[RevisionPin, ...]
    models: tuple[ModelPin, ...]
    launch_flags: tuple[str, ...]
    graph_template: str | None
    supported_kinds: frozenset[str]
    defaults: ProfileDefaults
    limits: ProfileLimits
    license: str | None = None
    description: str | None = None
    schema_version: int = SCHEMA_VERSION
    #: Per-kind graph template overrides as sorted ``(kind, template)`` pairs.
    graph_templates: tuple[tuple[str, str], ...] = ()

    def effective_steps(self, steps: int | None) -> int:
        return self.defaults.steps if steps is None else steps

    def template_for(self, kind: str) -> str | None:
        """The graph template serving ``kind``: its per-kind override, else ``graph_template``."""
        return dict(self.graph_templates).get(kind, self.graph_template)


_PROFILE_REQUIRED = {"schema_version", "config_id", "engine_kind", "engine", "custom_nodes", "models",
                     "launch_flags", "graph_template", "supported_kinds", "defaults", "limits"}
_PROFILE_OPTIONAL = {"license", "description", "graph_templates"}


def parse_profile(data: Any) -> EngineProfile:
    """Validate a decoded profile document and return the :class:`EngineProfile`."""
    data = _object(data, "profile", _PROFILE_REQUIRED, _PROFILE_OPTIONAL)
    _require(data["schema_version"] == SCHEMA_VERSION and type(data["schema_version"]) is int,
             "unsupported profile schema_version")
    config_id = _ident(data["config_id"], "config_id")
    kind = data["engine_kind"]
    _require(kind in ENGINE_KINDS, f"engine_kind must be one of {', '.join(sorted(ENGINE_KINDS))}")
    engine = RevisionPin.from_dict(data["engine"], "engine")

    _require(isinstance(data["custom_nodes"], list), "custom_nodes must be a list")
    _require(kind == "comfyui" or not data["custom_nodes"], "only comfyui profiles take custom_nodes")
    nodes = tuple(RevisionPin.from_dict(node, f"custom_nodes[{i}]") for i, node in enumerate(data["custom_nodes"]))
    _require(len({n.name for n in nodes}) == len(nodes), "custom_nodes names must be unique")

    _require(isinstance(data["models"], list), "models must be a list")
    models = tuple(ModelPin.from_dict(model, f"models[{i}]") for i, model in enumerate(data["models"]))
    _require(kind not in MODEL_ENGINE_KINDS or bool(models), f"{kind} profiles must pin at least one model")
    _require(len({m.path for m in models}) == len(models), "model paths must be unique")

    flags = data["launch_flags"]
    _require(isinstance(flags, list) and len(flags) <= _MAX_FLAGS, f"launch_flags must be a list of <= {_MAX_FLAGS}")
    for i, flag in enumerate(flags):
        _require(isinstance(flag, str) and 0 < len(flag) <= _MAX_TEXT and flag.isprintable()
                 and not any(c.isspace() for c in flag), f"launch_flags[{i}] must be one argv item without spaces")

    template = data["graph_template"]
    if template is not None:
        template = _ident(template, "graph_template")
    _require(kind != "comfyui" or template is not None, "comfyui profiles need a graph_template")

    kinds = data["supported_kinds"]
    _require(isinstance(kinds, list) and kinds and all(isinstance(k, str) for k in kinds)
             and set(kinds) <= MEDIA_KINDS and len(set(kinds)) == len(kinds),
             f"supported_kinds must be a non-empty list of distinct {', '.join(sorted(MEDIA_KINDS))}")

    overrides = data.get("graph_templates", {})
    _require(isinstance(overrides, dict), "graph_templates must map a kind to a graph template")
    _require(kind == "comfyui" or not overrides, "only comfyui profiles take graph_templates")
    for k in overrides:
        _require(k in set(kinds), f"graph_templates.{k} is not one of supported_kinds")
    per_kind = tuple(sorted((k, _ident(v, f"graph_templates.{k}")) for k, v in overrides.items()))

    limits = ProfileLimits.from_dict(data["limits"])
    defaults = ProfileDefaults.from_dict(data["defaults"])
    _require(limits.steps_problem(defaults.steps) is None, "defaults.steps is outside limits")
    return EngineProfile(
        config_id=config_id, engine_kind=kind, engine=engine, custom_nodes=nodes, models=models,
        launch_flags=tuple(flags), graph_template=template, supported_kinds=frozenset(kinds),
        defaults=defaults, limits=limits,
        license=_text(data.get("license"), "license", optional=True),
        description=_text(data.get("description"), "description", optional=True),
        graph_templates=per_kind,
    )


def load_profile(path: str | os.PathLike[str]) -> EngineProfile:
    """Load one profile file; the file name must be ``<config_id>.json``."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProfileError(f"{path.name}: cannot read profile JSON") from exc
    try:
        profile = parse_profile(data)
    except ProfileError as exc:
        raise ProfileError(f"{path.name}: {exc}") from exc
    if path.name != f"{profile.config_id}.json":
        raise ProfileError(f"{path.name}: file name must be {profile.config_id}.json")
    return profile


def load_catalog(directory: str | os.PathLike[str] = DEFAULT_PROFILE_DIR) -> dict[str, EngineProfile]:
    """Load every ``*.json`` profile in ``directory``; any bad profile fails the whole catalog."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ProfileError(f"profile directory {directory} does not exist")
    catalog: dict[str, EngineProfile] = {}
    for path in sorted(directory.glob("*.json")):
        profile = load_profile(path)
        catalog[profile.config_id] = profile
    return catalog

