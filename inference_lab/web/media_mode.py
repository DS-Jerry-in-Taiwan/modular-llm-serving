"""Media mode: one supervisor and one FIFO serving text and media together.

:func:`build_media_mode` wires the resident text service
(:class:`~inference_lab.web.jobs.ResidentDemoManager`, owned llama-server)
and the media engines into **one** :class:`AdmissionQueue` over **one**
:class:`ResidentSupervisor`.  The supervisor's factory returns the text
engine for :data:`TEXT_PROFILE` and, for a media engine profile from the
catalog, a :class:`ComfyUIEngine` (``comfyui``) or a
:class:`FakeMediaEngine` (``fake-media``).  An engine switch therefore only
ever happens between jobs, and at most one engine owns the GPU.

Everything that names a place on this host -- the ComfyUI install and its
Python, the models root, the asset store, the digest cache -- comes from
:class:`MediaModeConfig` (local configuration / CLI flags), never from a
request.  Media model files are hashed once at start-up
(``ModelVerifier.warm`` inside the manager's verification step), with the
digests persisted in ``digest_cache`` so a restart does not rehash unchanged
multi-GB files.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Callable, Mapping

from ..media.assets import AssetStore, default_asset_root
from ..media.comfyui_engine import ComfyUIEngine
from ..media.fake_engine import FakeMediaEngine
from ..media.local_client import LocalMediaClient
from ..media.profiles import DEFAULT_PROFILE_DIR, EngineProfile, load_catalog
from ..media.validation import ModelVerifier, media_validator
from ..serving.supervisor import SupervisorError
from .jobs import ResidentDemoManager

DEFAULT_COMFYUI_PORT = 8190
DIGEST_CACHE_NAME = "model-digests.json"


@dataclass(frozen=True)
class MediaModeConfig:
    """Local configuration for media mode; nothing here may come from a request."""

    comfyui_dir: Path
    comfyui_python: Path | None = None       # default: <comfyui_dir>/venv/bin/python
    comfyui_port: int = DEFAULT_COMFYUI_PORT
    models_root: Path | None = None          # default: <comfyui_dir>/models
    profile_dir: Path = DEFAULT_PROFILE_DIR
    asset_root: Path | None = None           # default: default_asset_root()
    asset_max_total_bytes: int | None = None  # asset store size cap; None = no cap (LRU eviction off)
    evidence_dir: Path | None = None         # default: next to the asset store
    digest_cache: Path | None = None         # default: <asset_root parent>/model-digests.json
    start_timeout_seconds: float = 300.0
    idle_seconds: float | None = 600.0
    engine_options: Mapping[str, Any] = field(default_factory=dict)

    def resolved(self) -> "MediaModeConfig":
        comfyui_dir = Path(self.comfyui_dir).expanduser()
        asset_root = Path(self.asset_root).expanduser() if self.asset_root is not None else default_asset_root()
        return MediaModeConfig(
            comfyui_dir=comfyui_dir,
            comfyui_python=(Path(self.comfyui_python).expanduser() if self.comfyui_python is not None
                            else comfyui_dir / "venv" / "bin" / "python"),
            comfyui_port=self.comfyui_port,
            models_root=(Path(self.models_root).expanduser() if self.models_root is not None
                         else comfyui_dir / "models"),
            profile_dir=Path(self.profile_dir),
            asset_root=asset_root,
            asset_max_total_bytes=self.asset_max_total_bytes,
            evidence_dir=Path(self.evidence_dir).expanduser() if self.evidence_dir is not None else None,
            digest_cache=(Path(self.digest_cache).expanduser() if self.digest_cache is not None
                          else asset_root.parent / DIGEST_CACHE_NAME),
            start_timeout_seconds=self.start_timeout_seconds,
            idle_seconds=self.idle_seconds,
            engine_options=dict(self.engine_options),
        )


def media_engine_factory(config: MediaModeConfig, assets: AssetStore, *,
                         comfyui_factory: Callable[..., Any] = ComfyUIEngine) -> Callable[[Any], Any]:
    """``factory(profile) -> Engine`` for media engine profiles.

    ``comfyui_factory`` has :class:`ComfyUIEngine`'s signature; tests pass a
    fake.  ComfyUI is given the models root only when it differs from the
    install's own ``models`` folder (which it already searches).
    """
    config = config.resolved()
    own_models = (config.comfyui_dir / "models").resolve()
    extra_root = None if Path(config.models_root).resolve() == own_models else config.models_root

    def factory(profile: Any) -> Any:
        kind = getattr(profile, "engine_kind", None)
        if kind == "comfyui":
            return comfyui_factory(
                profile, assets, install_dir=config.comfyui_dir, port=config.comfyui_port,
                models_root=extra_root, python=str(config.comfyui_python), evidence_dir=config.evidence_dir,
                start_timeout_seconds=config.start_timeout_seconds, **dict(config.engine_options))
        if kind == "fake-media":
            return FakeMediaEngine(profile, assets)
        raise SupervisorError("unsupported engine profile")

    return factory


@dataclass
class MediaMode:
    """The wired service: the manager (text routes) and the media client (media routes)."""

    manager: ResidentDemoManager
    client: LocalMediaClient
    assets: AssetStore
    catalog: dict[str, EngineProfile]
    verifier: ModelVerifier
    config: MediaModeConfig

    @property
    def supervisor(self):
        return self.manager.supervisor

    @property
    def queue(self):
        return self.manager.queue


def build_media_mode(binary: str | os.PathLike[str], model: str | os.PathLike[str],
                     output_root: str | os.PathLike[str], text_config: Mapping[str, Any],
                     config: MediaModeConfig, *, engine_factory: Callable[[], Any] | None = None,
                     comfyui_factory: Callable[..., Any] = ComfyUIEngine, verifier: ModelVerifier | None = None,
                     state_path: str | os.PathLike[str] | None = None, verify_async: bool = True,
                     **manager_options: Any) -> MediaMode:
    """Build one resident manager whose queue and supervisor also serve media.

    ``engine_factory`` overrides the text engine (tests); ``comfyui_factory``
    overrides the ComfyUI adapter (tests); ``verifier`` overrides the model
    verifier (tests).  With ``verify_async=False`` the caller must call
    ``manager.verify()`` itself (that is where media models are warmed).
    """
    config = config.resolved()
    catalog = load_catalog(config.profile_dir)
    assets = AssetStore(config.asset_root, max_total_bytes=config.asset_max_total_bytes)
    if verifier is None:
        verifier = ModelVerifier(config.models_root, cache_path=config.digest_cache)
    validator = media_validator(catalog, models=verifier, asset_ref=assets.ref)
    manager = ResidentDemoManager(
        binary, model, output_root, text_config, engine_factory=engine_factory, state_path=state_path,
        verify_async=False, media_engine_factory=media_engine_factory(config, assets,
                                                                      comfyui_factory=comfyui_factory),
        media_validator=validator, media_warmup=lambda: verifier.warm(catalog),
        idle_seconds=config.idle_seconds, **manager_options)
    if verify_async:
        manager.start_verification()
    client = LocalMediaClient(manager.queue, assets)
    return MediaMode(manager=manager, client=client, assets=assets, catalog=catalog, verifier=verifier,
                     config=config)
