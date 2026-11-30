"""Config-level media validation run by the admission queue before queueing.

``validate_media_request`` is the single hook.  For an :class:`EngineProfile`
it checks, in order and failing closed:

1. ``unknown_config`` — the ``config_id`` is not in the catalog;
2. ``unsupported_parameters`` — kind, size, frame rule, steps or audio
   outside the profile's limits;
3. ``asset_not_found`` — an input asset is not in the asset store (or no
   asset check is configured); with ``asset_ref`` (e.g. ``AssetStore.ref``)
   an input whose stored media type differs from the type the request
   declares is ``invalid_request`` (the contract already requires a
   ``video/mp4`` guide clip and image first/last frames);
4. ``model_unavailable`` — a pinned model file is missing under the models
   root, has the wrong size or the wrong SHA-256 (or no models root is
   configured).

All of these raise :class:`AdmissionRejected`, so nothing is queued and no
engine starts.  Catalog values that are not ``EngineProfile`` (opaque test
profiles) only get the ``unknown_config`` check.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import threading
from typing import Any, Callable, Mapping

from inference_lab.media_contract import (
    ASSET_NOT_FOUND, INVALID_REQUEST, MODEL_UNAVAILABLE, UNKNOWN_CONFIG, UNSUPPORTED_PARAMETERS, AssetRef,
    MediaGenerationRequest,
)

from ..artifacts import sha256_file
from ..serving.admission import AdmissionRejected, MediaValidator
from .profiles import EngineProfile, ModelPin

AssetExists = Callable[[str], bool]
AssetLookup = Callable[[str], "AssetRef | None"]
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ModelVerifier:
    """Checks pinned model files under ``models_root``.

    Size is checked on every call (one ``stat``).  The SHA-256 is computed
    lazily, once per ``(path, size, mtime_ns)``, and the verdict cached, so a
    multi-GB file is hashed only when it first appears or changes.

    With ``cache_path`` the digests also persist across restarts as a small
    local JSON file keyed by the same ``(path, size, mtime_ns)`` triple, so a
    restarted server does not rehash unchanged files.  A missing, unreadable
    or malformed cache file is ignored (everything is hashed again); a file
    whose size or mtime changed is always rehashed.  :meth:`warm` hashes every
    model of a catalog up front (at server start) so no multi-GB hash runs
    inside ``submit``.
    """

    CACHE_SCHEMA = 1

    def __init__(self, models_root: str | os.PathLike[str], *, hasher: Callable[[Path], str] = sha256_file,
                 cache_path: str | os.PathLike[str] | None = None):
        self.models_root = Path(models_root)
        self._hasher = hasher
        self._lock = threading.Lock()
        self._digests: dict[tuple[str, int, int], str] = {}
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self._load_cache()

    def _load_cache(self) -> None:
        if self.cache_path is None:
            return
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            return
        if not isinstance(data, dict) or data.get("schema_version") != self.CACHE_SCHEMA:
            return
        for entry in data.get("entries") or []:
            if not isinstance(entry, dict):
                continue
            path, size, mtime, digest = (entry.get(k) for k in ("path", "size", "mtime_ns", "sha256"))
            if (isinstance(path, str) and type(size) is int and type(mtime) is int and isinstance(digest, str)
                    and _SHA256.fullmatch(digest)):
                self._digests[(path, size, mtime)] = digest

    def _save_cache_locked(self) -> None:
        if self.cache_path is None:
            return
        entries = [{"path": path, "size": size, "mtime_ns": mtime, "sha256": digest}
                   for (path, size, mtime), digest in sorted(self._digests.items())]
        data = json.dumps({"schema_version": self.CACHE_SCHEMA, "entries": entries}, indent=1, sort_keys=True)
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_name(self.cache_path.name + ".tmp")
            tmp.write_text(data + "\n", encoding="utf-8")
            os.replace(tmp, self.cache_path)
        except OSError:
            pass  # the cache is an optimisation; verification itself already succeeded

    def problem(self, model: ModelPin) -> str | None:
        """``None`` if ``model`` is present and matches its pin, else a reason."""
        path = self.models_root / model.path
        try:
            stat = path.stat()
        except OSError:
            return f"model file {model.path} is missing"
        if not path.is_file():
            return f"model file {model.path} is not a regular file"
        if stat.st_size != model.size_bytes:
            return f"model file {model.path} does not match its pinned size"
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        with self._lock:
            digest = self._digests.get(key)
        if digest is None:
            try:
                digest = self._hasher(path)
            except OSError:
                return f"model file {model.path} cannot be read"
            with self._lock:
                self._digests[key] = digest
                self._save_cache_locked()
        if digest != model.sha256:
            return f"model file {model.path} does not match its pinned SHA-256"
        return None

    def check(self, profile: EngineProfile) -> None:
        for model in profile.models:
            reason = self.problem(model)
            if reason is not None:
                raise AdmissionRejected(MODEL_UNAVAILABLE, reason)

    def warm(self, profiles: Mapping[str, Any]) -> dict[str, str | None]:
        """Verify every model of every :class:`EngineProfile` in ``profiles`` now.

        Returns ``{config_id: None}`` for a verified profile, else its first
        problem.  Profiles without model files are reported as verified.
        """
        verdicts: dict[str, str | None] = {}
        for config_id, profile in sorted(profiles.items()):
            if not isinstance(profile, EngineProfile):
                continue
            verdicts[config_id] = next((reason for reason in map(self.problem, profile.models) if reason), None)
        return verdicts


def _check_parameters(request: MediaGenerationRequest, profile: EngineProfile) -> None:
    limits = profile.limits
    problems = []
    if request.kind not in profile.supported_kinds:
        problems.append(f"kind {request.kind} is not supported by {profile.config_id}")
    problems.append(limits.size_problem(request.width, request.height))
    problems.append(limits.frames_problem(request.frames))
    problems.append(limits.steps_problem(profile.effective_steps(request.steps)))
    if request.with_audio and not limits.supports_audio:
        problems.append(f"{profile.config_id} does not generate audio")
    guide = request.guide
    if guide is not None:
        span = profile.defaults.guide_frames or 1
        if guide.at_frame + span > request.frames:
            problems.append(f"a {span} frame guide at frame {guide.at_frame} does not fit in {request.frames} frames")
    problems = [p for p in problems if p]
    if problems:
        raise AdmissionRejected(UNSUPPORTED_PARAMETERS, "; ".join(problems))


def _check_assets(request: MediaGenerationRequest, asset_exists: AssetExists | None,
                  asset_ref: AssetLookup | None = None) -> None:
    refs = request.input_assets
    if not refs:
        return
    if asset_exists is None and asset_ref is None:
        raise AdmissionRejected(ASSET_NOT_FOUND, "no asset store is configured for input assets")
    for ref in refs:
        if asset_ref is not None:
            stored = asset_ref(ref.asset_id)
            if stored is None:
                raise AdmissionRejected(ASSET_NOT_FOUND, f"input asset {ref.asset_id} is not in the store")
            if stored.media_type != ref.media_type:
                raise AdmissionRejected(INVALID_REQUEST, f"input asset {ref.asset_id} is stored as "
                                        f"{stored.media_type}, not {ref.media_type}")
        elif not asset_exists(ref.asset_id):
            raise AdmissionRejected(ASSET_NOT_FOUND, f"input asset {ref.asset_id} is not in the store")


def validate_media_request(
    request: MediaGenerationRequest,
    profiles: Mapping[str, Any],
    *,
    models: ModelVerifier | None = None,
    asset_exists: AssetExists | None = None,
    asset_ref: AssetLookup | None = None,
) -> Any:
    """Return the engine profile for ``request`` or raise :class:`AdmissionRejected`.

    ``profiles`` maps ``config_id`` to the engine profile the supervisor
    receives in ``ensure(profile)``.
    """
    profile = profiles.get(request.config_id)
    if profile is None:
        raise AdmissionRejected(UNKNOWN_CONFIG, "config_id is not in the engine profile catalog")
    if not isinstance(profile, EngineProfile):
        return profile
    _check_parameters(request, profile)
    _check_assets(request, asset_exists, asset_ref)
    if profile.models:
        if models is None:
            raise AdmissionRejected(MODEL_UNAVAILABLE, "no models root is configured")
        models.check(profile)
    return profile


def media_validator(
    profiles: Mapping[str, Any],
    *,
    models_root: str | os.PathLike[str] | None = None,
    models: ModelVerifier | None = None,
    asset_exists: AssetExists | None = None,
    asset_ref: AssetLookup | None = None,
) -> MediaValidator:
    """Bind a profile catalog into the queue's ``media_validator`` hook.

    Pass ``models_root`` (or a shared ``ModelVerifier``) to check pinned model
    files, and ``asset_exists`` (e.g. ``AssetStore.exists``) or, to also check
    each input's stored media type, ``asset_ref`` (e.g. ``AssetStore.ref``).
    """
    if models is not None and models_root is not None:
        raise ValueError("pass models_root or models, not both")
    catalog = dict(profiles)
    verifier = models if models is not None else (ModelVerifier(models_root) if models_root is not None else None)

    def validate(request: MediaGenerationRequest) -> Any:
        return validate_media_request(request, catalog, models=verifier, asset_exists=asset_exists,
                                      asset_ref=asset_ref)

    return validate
