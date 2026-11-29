"""``MediaClient`` over the loopback HTTP media routes (stdlib only).

Wire format (all under ``/api/v2/media``):

* ``POST /assets`` raw bytes, ``Content-Type`` = media type -> ``AssetRef`` JSON
* ``GET /assets/<asset_id>`` -> raw bytes
* ``POST /jobs`` ``MediaGenerationRequest.to_dict()`` -> ``{"request_id", "status"}``
* ``GET /jobs/<request_id>`` -> ``{"request_id", "status", "result", "error"}``
* ``POST /jobs/<request_id>/cancel`` ``{}`` -> ``{"request_id", "status", "cancelled"}``

Every error response body is an ``ErrorEnvelope`` and is raised as ``MediaError``.
"""
from __future__ import annotations

import json
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from .client import JobStatus, WaitOutcome
from .errors import ENGINE_ERROR, WAIT_TIMEOUT, ErrorEnvelope, InvalidMediaRequest, MediaError
from .schema import AssetRef, MediaGenerationRequest, MediaGenerationResult, asset_hex, check_asset_upload
from .version import bounded_id

MEDIA_PREFIX = "/api/v2/media"
#: HTTP-layer code (404) for an unknown request_id; ``get`` maps it to ``None``.
JOB_NOT_FOUND = "job_not_found"
#: Poll interval bounds for ``HttpMediaJob.wait``.
MIN_POLL_SECONDS, MAX_POLL_SECONDS = 0.02, 0.5


class HttpMediaClient:
    def __init__(self, base_url: str, *, request_timeout: float = 30.0):
        if not isinstance(base_url, str) or not base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must be an http(s) URL")
        self.base_url = base_url.rstrip("/")
        self.request_timeout = request_timeout

    # -- transport ---------------------------------------------------------
    def _call(self, method: str, path: str, body: bytes | None = None, content_type: str | None = None,
              *, raw: bool = False) -> tuple[int, Any]:
        headers = {"Accept": "application/json"}
        if content_type is not None:
            headers["Content-Type"] = content_type
        request = Request(self.base_url + MEDIA_PREFIX + path, data=body, method=method, headers=headers)
        try:
            with urlopen(request, timeout=self.request_timeout) as response:
                data = response.read()
                return response.status, data if raw else json.loads(data)
        except HTTPError as exc:
            with exc:
                data = exc.read()
            try:
                envelope = ErrorEnvelope.from_dict(json.loads(data))
            except (ValueError, TypeError):
                raise MediaError(ENGINE_ERROR, f"media server returned HTTP {exc.code}") from None
            raise MediaError(envelope.code, envelope.message, request_id=envelope.request_id) from None
        except (URLError, OSError, ValueError) as exc:
            raise MediaError(ENGINE_ERROR, f"media server request failed ({type(exc).__name__})") from None

    def _json(self, method: str, path: str, payload: Any) -> Any:
        return self._call(method, path, json.dumps(payload).encode(), "application/json")[1]

    # -- MediaClient -------------------------------------------------------
    def put_asset(self, data: bytes, media_type: str) -> AssetRef:
        check_asset_upload(data, media_type)
        _, body = self._call("POST", "/assets", bytes(data), media_type)
        return AssetRef.from_dict(body)

    def fetch_asset(self, asset_id: str) -> bytes:
        asset_hex(asset_id)
        return self._call("GET", "/assets/" + quote(asset_id, safe=""), raw=True)[1]

    def submit(self, request: MediaGenerationRequest) -> "HttpMediaJob":
        if not isinstance(request, MediaGenerationRequest):
            raise InvalidMediaRequest("request must be a MediaGenerationRequest")
        body = self._json("POST", "/jobs", request.to_dict())
        return HttpMediaJob(self, _checked_id(body.get("request_id") if isinstance(body, dict) else None))

    def get(self, request_id: str) -> "HttpMediaJob | None":
        try:
            bounded_id(request_id, "request_id")
        except ValueError:
            return None
        try:
            snapshot = self._job_snapshot(request_id)
        except MediaError as exc:
            if exc.code == JOB_NOT_FOUND:
                return None
            raise
        return HttpMediaJob(self, snapshot["request_id"])

    # -- helpers used by HttpMediaJob --------------------------------------
    def _job_snapshot(self, request_id: str) -> dict[str, Any]:
        _, body = self._call("GET", "/jobs/" + quote(request_id, safe=""))
        if not isinstance(body, dict) or not isinstance(body.get("status"), str):
            raise MediaError(ENGINE_ERROR, "media server returned a malformed job", request_id=request_id)
        return body


def _checked_id(value: Any) -> str:
    try:
        return bounded_id(value, "request_id")
    except ValueError:
        raise MediaError(ENGINE_ERROR, "media server returned a malformed request_id") from None


def _outcome(snapshot: dict[str, Any]) -> WaitOutcome | None:
    try:
        if snapshot.get("result") is not None:
            return MediaGenerationResult.from_dict(snapshot["result"])
        if snapshot.get("error") is not None:
            return ErrorEnvelope.from_dict(snapshot["error"])
    except (ValueError, TypeError):
        return ErrorEnvelope.for_code(ENGINE_ERROR, "media server returned a malformed outcome",
                                      snapshot.get("request_id"))
    return None


class HttpMediaJob:
    def __init__(self, client: HttpMediaClient, request_id: str):
        self._client = client
        self.request_id = request_id

    def _snapshot(self) -> dict[str, Any]:
        return self._client._job_snapshot(self.request_id)

    def status(self) -> JobStatus:
        try:
            return JobStatus(self._snapshot()["status"])
        except ValueError:
            raise MediaError(ENGINE_ERROR, "media server returned an unknown status",
                             request_id=self.request_id) from None

    def cancel(self) -> bool:
        body = self._client._json("POST", "/jobs/" + quote(self.request_id, safe="") + "/cancel", {})
        return isinstance(body, dict) and body.get("cancelled") is True

    def wait(self, timeout: float | None = None) -> WaitOutcome:
        """Poll ``GET /jobs/<id>`` with a bounded, growing interval until terminal or ``timeout``."""
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        interval = MIN_POLL_SECONDS
        while True:
            snapshot = self._snapshot()
            try:
                terminal = JobStatus(snapshot["status"]).terminal
            except ValueError:
                return ErrorEnvelope.for_code(ENGINE_ERROR, "media server returned an unknown status",
                                              self.request_id)
            if terminal:
                return _outcome(snapshot) or ErrorEnvelope.for_code(
                    ENGINE_ERROR, "terminal media job has no outcome", self.request_id)
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return ErrorEnvelope.for_code(WAIT_TIMEOUT, "media job is not terminal yet", self.request_id)
                time.sleep(min(interval, remaining))
            else:
                time.sleep(interval)
            interval = min(interval * 2, MAX_POLL_SECONDS)
