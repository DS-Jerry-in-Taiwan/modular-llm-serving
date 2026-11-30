"""Fake media engine: no GPU, writes deterministic MP4-shaped bytes."""
from __future__ import annotations

import threading
from typing import Any

from inference_lab.media_contract import (
    CANCELLED, MediaError, MediaGenerationRequest, MediaGenerationResult, fake_mp4_bytes, fake_result,
)

from .assets import AssetStore


class FakeMediaEngine:
    """Implements the ``Engine`` protocol plus ``run(request, cancel_event)``."""

    engine_kind = "fake-media"

    def __init__(self, profile: Any, assets: AssetStore):
        self.profile = profile
        self.assets = assets
        self.started = False
        self.stopped = False
        self.runs: list[str] = []

    def start(self) -> None:
        self.started = True

    def ready(self) -> bool:
        return self.started and not self.stopped

    def stop(self) -> None:
        self.stopped = True

    def run(self, request: MediaGenerationRequest, cancel_event: threading.Event) -> MediaGenerationResult:
        if cancel_event.is_set():
            raise MediaError(CANCELLED, "media job was cancelled", request_id=request.request_id)
        self.runs.append(request.request_id)
        output = self.assets.put(fake_mp4_bytes(request), "video/mp4")
        return fake_result(request, output)
