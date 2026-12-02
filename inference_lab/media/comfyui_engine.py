"""ComfyUI engine adapter: owns one loopback ComfyUI process for one engine profile.

``ComfyUIEngine`` implements the supervisor's ``Engine`` protocol
(``start``/``ready``/``stop``) plus ``run(request, cancel_event)`` and
``interrupt()``.

* **start** checks that the install (and each custom node) is checked out at
  the profile's pinned revision, refuses a port that already answers, launches
  ``python main.py --listen <host> --port <port> --disable-auto-launch`` plus
  the profile's launch flags from ``install_dir`` in its own process group, and
  polls ``GET /system_stats`` until ready or the start deadline passes.  Any
  failure kills the process and raises ``MediaError(engine_start_failed)``.
* **run** picks the graph template serving the request's kind (the
  profile's per-kind ``graph_templates`` override, else ``graph_template``),
  uploads the request's input assets (first/last image, guide clip) from the
  asset store into ComfyUI's input folder (``POST /upload/image``, multipart,
  ``type=input``, ``overwrite=true``) under deterministic names derived from
  each asset's SHA-256, builds the node graph referencing those names,
  submits it (``POST /prompt``), polls ``GET /history/<id>`` at a bounded
  interval until a deadline, downloads the output with ``GET /view`` and
  stores it in the asset store as ``video/mp4``.  Cancellation calls
  ``interrupt()`` (``POST /interrupt``); an interrupt that does not answer
  marks the engine unhealthy, like an out-of-memory error.  A CUDA
  out-of-memory error maps to ``out_of_memory`` and marks the engine
  unhealthy: ``needs_restart`` becomes ``True`` and ``ready()`` returns
  ``False``.  The supervisor then restarts the engine between jobs; if a
  ``run`` still finds the engine unhealthy, it restarts ComfyUI before
  submitting.  Other engine failures map to ``engine_error`` with a bounded
  message; raw tracebacks stay in the local evidence record and the process
  log.
* **evidence** -- every run (success or failure) writes one canonical JSON
  ``EvidenceManifest`` to ``evidence_dir/<sha256>.json``; the result's
  ``evidence_sha256`` is the SHA-256 of exactly those bytes.

Every wait is bounded by a deadline on the injected ``clock``; nothing retries
without bound.  The launcher, HTTP transport and revision reader are
injectable so tests can drive a fake ComfyUI server without a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping, Protocol
import urllib.error
import urllib.parse
import urllib.request
import uuid

from inference_lab.media_contract import (
    ASSET_NOT_FOUND, CANCELLED, DEADLINE_EXCEEDED, ENGINE_ERROR, ENGINE_START_FAILED, INVALID_REQUEST,
    OUT_OF_MEMORY, UNSUPPORTED_PARAMETERS, AssetRef, MediaError, MediaGenerationRequest, MediaGenerationResult,
)
from inference_lab.v2_contracts.schema import EvidenceManifest, RunIdentity

from .assets import AssetStore
from .graphs import GraphParams, GraphTemplate, build_graph, get_template

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
#: Consecutive failed history polls tolerated before the engine is declared broken.
MAX_POLL_FAILURES = 5
MAX_ERROR_DETAIL = 2000
_OOM_TYPES = ("OutOfMemoryError", "OutOfMemory")
_OOM_TEXT = ("out of memory", "outofmemory", "cuda error: out of memory", "allocation on device")
#: File extension of an uploaded input asset, by media type.
UPLOAD_EXTENSIONS = {"image/png": "png", "image/jpeg": "jpg", "video/mp4": "mp4"}
UPLOAD_PREFIX = "inference-lab-"


def upload_name(ref: AssetRef) -> str:
    """Deterministic ComfyUI input file name for an asset: ``inference-lab-<sha256>.<ext>``."""
    return f"{UPLOAD_PREFIX}{ref.sha256}.{UPLOAD_EXTENSIONS[ref.media_type]}"


def multipart_body(fields: Mapping[str, str], file_field: str, filename: str, data: bytes,
                   content_type: str) -> tuple[bytes, str]:
    """Encode a ``multipart/form-data`` body; returns ``(body, content_type_header)``."""
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; '
                 f'filename="{filename}"\r\nContent-Type: {content_type}\r\n\r\n'.encode() + data + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class Process(Protocol):
    pid: int

    def poll(self) -> int | None: ...
    def terminate(self) -> None: ...
    def kill(self) -> None: ...
    def wait(self, timeout: float | None = None) -> int | None: ...


Launcher = Callable[..., Process]  # launcher(argv, *, cwd, log_path) -> Process
RevisionReader = Callable[[Path], "str | None"]


class _ProcessGroup:
    """A ``Popen`` in its own session; terminate/kill signal the whole group."""

    def __init__(self, popen: subprocess.Popen, log_file: Any):
        self._popen = popen
        self._log = log_file
        self.pid = popen.pid

    def poll(self) -> int | None:
        return self._popen.poll()

    def _signal(self, sig: int) -> None:
        try:
            os.killpg(self._popen.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def terminate(self) -> None:
        self._signal(signal.SIGTERM)

    def kill(self) -> None:
        self._signal(signal.SIGKILL)

    def wait(self, timeout: float | None = None) -> int | None:
        try:
            return self._popen.wait(timeout)
        finally:
            if self._popen.poll() is not None and not self._log.closed:
                self._log.close()


def popen_launcher(argv: list[str], *, cwd: Path, log_path: Path) -> Process:
    """Default launcher: own process group, stdout/stderr to a local log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "ab")
    try:
        popen = subprocess.Popen(argv, cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=log_file,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    except BaseException:
        log_file.close()
        raise
    return _ProcessGroup(popen, log_file)


def git_revision(path: Path) -> str | None:
    """``git rev-parse HEAD`` of ``path`` (bounded), or ``None`` when unknown."""
    if not Path(path).is_dir():
        return None
    try:
        completed = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                                   text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    value = completed.stdout.strip()
    return value if completed.returncode == 0 and value else None


class UrllibHttp:
    """Minimal JSON/bytes HTTP transport; ``request`` returns ``(status, body)``."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def request(self, method: str, path: str, body: bytes | None = None, *, timeout: float,
                max_bytes: int | None = None, headers: Mapping[str, str] | None = None) -> tuple[int, bytes]:
        if headers is None:
            headers = {"Content-Type": "application/json"} if body is not None else {}
        headers = dict(headers)
        req = urllib.request.Request(self.base_url + path, data=body, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return response.status, _read_capped(response, max_bytes)
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, _read_capped(exc, 65536)


def _read_capped(stream: Any, max_bytes: int | None) -> bytes:
    if max_bytes is None:
        return stream.read()
    data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise MediaError(ENGINE_ERROR, f"engine output exceeds {max_bytes} bytes")
    return data


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def comfy_model_name(path: str) -> str:
    """The name ComfyUI lists a model under: its path below the model-type folder."""
    parts = PurePosixPath(path).parts
    return "/".join(parts[1:]) if len(parts) > 1 else path


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0 or value == float("inf"):
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


@dataclass
class _RunState:
    started_at: float
    restarted: bool = False
    restart_seconds: float | None = None
    prompt_id: str | None = None
    graph_sha256: str | None = None
    submitted_at: float | None = None
    finished_at: float | None = None
    output_file: dict[str, str] | None = None
    output_asset_id: str | None = None
    template_name: str | None = None
    uploads: list[dict[str, str]] | None = None
    error_detail: str | None = None
    vram_total: int | None = None
    vram_min_free: int | None = None


class ComfyUIEngine:
    """One ComfyUI process for one engine profile (see the module docstring)."""

    engine_kind = "comfyui"

    def __init__(
        self,
        profile: Any,
        assets: AssetStore,
        *,
        install_dir: str | os.PathLike[str],
        port: int,
        models_root: str | os.PathLike[str] | None = None,
        host: str = "127.0.0.1",
        python: str | None = None,
        launcher: Launcher | None = None,
        http: Any = None,
        revision_reader: RevisionReader | None = git_revision,
        evidence_dir: str | os.PathLike[str] | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        start_timeout_seconds: float = 180.0,
        stop_timeout_seconds: float = 15.0,
        poll_interval_seconds: float = 1.0,
        run_timeout_seconds: float | None = None,
        http_timeout_seconds: float = 10.0,
        check_port_free: bool = True,
    ):
        if host not in LOOPBACK_HOSTS:
            raise ValueError("ComfyUI must listen on loopback only")
        if type(port) is not int or not 0 < port < 65536:
            raise ValueError("port must be an integer 1..65535")
        if getattr(profile, "engine_kind", None) != "comfyui":
            raise ValueError("ComfyUIEngine needs a comfyui engine profile")
        self.profile = profile
        self.assets = assets
        self.install_dir = Path(install_dir)
        self.models_root = Path(models_root) if models_root is not None else None
        self.host, self.port = host, port
        self.python = python or sys.executable
        self.launcher = launcher or popen_launcher
        self.http = http or UrllibHttp(f"http://{'[::1]' if host == '::1' else host}:{port}")
        self.revision_reader = revision_reader
        self.evidence_dir = (Path(evidence_dir) if evidence_dir is not None
                             else Path(assets.root).with_name(Path(assets.root).name + "-evidence"))
        self.clock, self.wall_clock = clock, wall_clock
        self.start_timeout = _positive("start_timeout_seconds", start_timeout_seconds)
        self.stop_timeout = _positive("stop_timeout_seconds", stop_timeout_seconds)
        self.poll_interval = min(_positive("poll_interval_seconds", poll_interval_seconds), 10.0)
        self.run_timeout = (None if run_timeout_seconds is None
                            else _positive("run_timeout_seconds", run_timeout_seconds))
        self.http_timeout = _positive("http_timeout_seconds", http_timeout_seconds)
        self.check_port_free = check_port_free
        #: The profile's default template; ``templates`` maps each served kind to its template.
        self.template = get_template(profile.graph_template)
        self.templates: dict[str, GraphTemplate] = {}
        for kind in sorted(profile.supported_kinds):
            template = get_template(profile.template_for(kind))
            if kind in template.kinds:
                self.templates[kind] = template
        self.client_id = uuid.uuid4().hex
        self._lock = threading.RLock()
        self._process: Process | None = None
        self._healthy = False
        self._observed: dict[str, str | None] = {}
        self.start_seconds: float | None = None
        self.restarts = 0
        #: Path of the most recent evidence record (for operators and tests).
        self.last_evidence_path: Path | None = None

    # -- Engine protocol ---------------------------------------------------

    def start(self) -> None:
        with self._lock:
            if self._process is not None and self._process.poll() is None and self._healthy:
                return
            if self._process is not None:
                self.stop()
            began = self.clock()
            self._check_profile()
            self._check_revisions()
            if self.check_port_free and self._port_answers():
                raise MediaError(ENGINE_START_FAILED, f"port {self.port} is already in use")
            argv = self.launch_argv()
            try:
                self._process = self.launcher(argv, cwd=self.install_dir, log_path=self.log_path)
            except Exception as exc:
                self._process = None
                raise MediaError(ENGINE_START_FAILED, "ComfyUI could not be launched") from exc
            try:
                self._wait_ready(began + self.start_timeout)
            except BaseException:
                self._kill()
                raise
            self._healthy = True
            self.start_seconds = self.clock() - began

    def ready(self) -> bool:
        with self._lock:
            if not self._healthy or self._process is None or self._process.poll() is not None:
                return False
            return self._system_stats(self.http_timeout) is not None

    @property
    def needs_restart(self) -> bool:
        """``True`` after an error left ComfyUI in a state it must restart from."""
        with self._lock:
            process = self._process
            return process is not None and (not self._healthy or process.poll() is not None)

    def stop(self) -> None:
        with self._lock:
            self._healthy = False
            if self._process is None:
                return
            process = self._process
            try:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(self.stop_timeout)
                    except subprocess.TimeoutExpired:
                        pass
                if process.poll() is None:
                    process.kill()
                    try:
                        process.wait(self.stop_timeout)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                self._process = None

    def interrupt(self) -> bool:
        """Ask ComfyUI to stop the running prompt; never raises, returns whether it answered."""
        process = self._process
        if process is None or process.poll() is not None:
            return False
        try:
            status, _ = self.http.request("POST", "/interrupt", b"{}", timeout=self.http_timeout)
        except Exception:
            return False
        return 200 <= status < 300

    # -- launch helpers ----------------------------------------------------

    @property
    def log_path(self) -> Path:
        return self.evidence_dir / "logs" / f"comfyui-{self.profile.config_id}-{self.port}.log"

    @property
    def extra_model_paths_path(self) -> Path:
        return self.evidence_dir / "config" / f"extra_model_paths-{self.profile.config_id}.yaml"

    def launch_argv(self) -> list[str]:
        argv = [self.python, "main.py", "--listen", self.host, "--port", str(self.port), "--disable-auto-launch"]
        if self.models_root is not None:
            argv += ["--extra-model-paths-config", str(self._write_extra_model_paths())]
        return argv + list(self.profile.launch_flags)

    def _write_extra_model_paths(self) -> Path:
        folders = sorted({PurePosixPath(m.path).parts[0] for m in self.profile.models
                          if len(PurePosixPath(m.path).parts) > 1})
        lines = ["inference_lab:", f"    base_path: {json.dumps(str(self.models_root))}"]
        lines += [f"    {folder}: {folder}" for folder in folders]
        path = self.extra_model_paths_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def _check_profile(self) -> None:
        try:
            for template in {t.name: t for t in (self.template, *self.templates.values())}.values():
                template.check_roles({m.role for m in self.profile.models})
        except ValueError as exc:
            raise MediaError(ENGINE_START_FAILED, f"profile does not fit its graph template: {exc}") from exc
        if not (self.install_dir / "main.py").is_file() and self.launcher is popen_launcher:
            raise MediaError(ENGINE_START_FAILED, "ComfyUI install has no main.py")

    def _check_revisions(self) -> None:
        if self.revision_reader is None:
            self._observed = {}
            return
        observed = {self.profile.engine.name: self.revision_reader(self.install_dir)}
        for node in self.profile.custom_nodes:
            observed[node.name] = self.revision_reader(self.install_dir / "custom_nodes" / node.name)
        self._observed = observed
        pins = [self.profile.engine, *self.profile.custom_nodes]
        wrong = [pin.name for pin in pins if observed.get(pin.name) != pin.revision]
        if wrong:
            raise MediaError(ENGINE_START_FAILED, f"source revision does not match the profile pin: {', '.join(wrong)}")

    def _port_answers(self) -> bool:
        try:
            with socket.create_connection((self.host, self.port), timeout=0.5):
                return True
        except OSError:
            return False

    def _wait_ready(self, deadline: float) -> None:
        pause = threading.Event()
        while True:
            process = self._process
            if process is None or process.poll() is not None:
                raise MediaError(ENGINE_START_FAILED, "ComfyUI exited during start")
            remaining = deadline - self.clock()
            if remaining <= 0:
                raise MediaError(ENGINE_START_FAILED, f"ComfyUI was not ready within {self.start_timeout:g} s")
            if self._system_stats(min(self.http_timeout, max(remaining, 0.05))) is not None:
                return
            pause.wait(min(self.poll_interval, max(deadline - self.clock(), 0.0)))

    def _system_stats(self, timeout: float) -> dict[str, Any] | None:
        try:
            status, body = self.http.request("GET", "/system_stats", timeout=timeout)
            if status != 200:
                return None
            data = json.loads(body)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _kill(self) -> None:
        process, self._process = self._process, None
        self._healthy = False
        if process is None:
            return
        try:
            process.kill()
            process.wait(self.stop_timeout)
        except Exception:
            pass

    # -- run ---------------------------------------------------------------

    def run(self, request: MediaGenerationRequest, cancel_event: threading.Event) -> MediaGenerationResult:
        state = _RunState(started_at=self.wall_clock())
        began = self.clock()
        try:
            result = self._run(request, cancel_event, state, began)
        except Exception as exc:
            if isinstance(exc, MediaError):
                error = exc
            else:  # anything unexpected is an engine error with a bounded message
                state.error_detail = state.error_detail or _bounded(f"{type(exc).__name__}: {exc}")
                error = MediaError(ENGINE_ERROR, "media engine failed", request_id=request.request_id)
            state.finished_at = self.wall_clock()
            try:
                self._write_evidence(request, state, self.clock() - began, error)
            except OSError:
                pass  # the job already failed; do not mask its error
            if error is exc:
                raise
            raise error from exc
        state.finished_at = self.wall_clock()
        digest = self._write_evidence(request, state, self.clock() - began, None)
        return _with_evidence(result, digest)

    def _run(self, request: MediaGenerationRequest, cancel_event: threading.Event, state: _RunState,
             began: float) -> MediaGenerationResult:
        rid = request.request_id
        template = self.templates.get(request.kind)
        if template is None:
            raise MediaError(UNSUPPORTED_PARAMETERS, f"profile {self.profile.config_id} has no graph template "
                             f"serving kind {request.kind}", request_id=rid)
        state.template_name = template.name
        if cancel_event.is_set():
            raise MediaError(CANCELLED, "media job was cancelled", request_id=rid)
        with self._lock:
            if not self.ready():
                restart_began = self.clock()
                self.stop()
                self.start()
                self.restarts += 1
                state.restarted = True
                state.restart_seconds = self.clock() - restart_began
        limit = float(request.deadline_seconds)
        if self.run_timeout is not None:
            limit = min(limit, self.run_timeout)
        deadline = began + limit

        names = self._upload_inputs(request, cancel_event, deadline, state)
        fps = self.profile.defaults.fps
        guide = request.guide
        params = GraphParams(
            prompt=request.prompt, width=request.width, height=request.height, frames=request.frames,
            seed=request.seed, steps=self.profile.effective_steps(request.steps), fps=fps,
            with_audio=request.with_audio and self.profile.limits.supports_audio,
            filename_prefix=f"inference-lab/{self.profile.config_id}/{rid}",
            first_image=names.get("first_image"), last_image=names.get("last_image"),
            guide_video=names.get("guide"), guide_at_frame=guide.at_frame if guide is not None else 0,
            guide_frames=self.profile.defaults.guide_frames if guide is not None else None,
            negative_prompt=self.profile.defaults.negative_prompt,
        )
        graph = build_graph(template.name, self.model_names(), params)
        state.graph_sha256 = hashlib.sha256(canonical_json(graph)).hexdigest()

        state.prompt_id = self._submit(graph, rid, state)
        state.submitted_at = self.wall_clock()
        entry = self._poll(state.prompt_id, rid, cancel_event, deadline, state)
        state.output_file = self._output_file(entry, rid, template)
        data = self._download(state.output_file, rid, deadline)
        try:
            output = self.assets.put(data, "video/mp4")
        except MediaError as exc:
            state.error_detail = _bounded(f"asset store refused output: {exc}")
            raise MediaError(ENGINE_ERROR, "engine output could not be stored", request_id=rid) from exc
        state.output_asset_id = output.asset_id
        return MediaGenerationResult(
            request_id=rid, run_id=rid, config_id=self.profile.config_id, output=output,
            width=request.width, height=request.height, frames=request.frames, fps=fps,
            duration_seconds=round(request.frames / fps, 6), seed=request.seed, evidence_sha256="0" * 64,
        )

    def _upload_inputs(self, request: MediaGenerationRequest, cancel_event: threading.Event, deadline: float,
                       state: _RunState) -> dict[str, str]:
        """Upload each input asset into ComfyUI's input folder; returns ``{role: uploaded name}``."""
        rid = request.request_id
        inputs = [("first_image", request.first_image), ("last_image", request.last_image),
                  ("guide", request.guide.asset if request.guide is not None else None)]
        names: dict[str, str] = {}
        state.uploads = []
        for role, ref in inputs:
            if ref is None:
                continue
            if cancel_event.is_set():
                raise MediaError(CANCELLED, "media job was cancelled", request_id=rid)
            if self.clock() >= deadline:
                raise MediaError(DEADLINE_EXCEEDED, "media job deadline exceeded", request_id=rid)
            stored = self.assets.ref(ref.asset_id)
            if stored is None:
                raise MediaError(ASSET_NOT_FOUND, f"input asset {ref.asset_id} is not in the store", request_id=rid)
            if stored.media_type != ref.media_type:
                raise MediaError(INVALID_REQUEST, f"input asset {ref.asset_id} is stored as {stored.media_type}, "
                                 f"not {ref.media_type}", request_id=rid)
            try:
                data = self.assets.fetch(ref.asset_id)
            except MediaError as exc:
                raise MediaError(exc.code, exc.envelope.message, request_id=rid) from exc
            name = self._upload(upload_name(ref), data, ref.media_type, rid, deadline, state)
            names[role] = name
            state.uploads.append({"role": role, "asset_id": ref.asset_id, "media_type": ref.media_type,
                                  "uploaded_name": name})
        return names

    def _upload(self, name: str, data: bytes, media_type: str, rid: str, deadline: float,
                state: _RunState) -> str:
        body, content_type = multipart_body({"type": "input", "overwrite": "true"}, "image", name, data, media_type)
        timeout = max(0.05, min(self.http_timeout * 6, deadline - self.clock()))
        try:
            status, raw = self.http.request("POST", "/upload/image", body, timeout=timeout,
                                            headers={"Content-Type": content_type})
        except Exception as exc:
            state.error_detail = _bounded(f"upload failed: {type(exc).__name__}: {exc}")
            raise MediaError(ENGINE_ERROR, "input asset could not be uploaded to the engine", request_id=rid) from exc
        try:
            reply = json.loads(raw)
        except ValueError:
            reply = None
        uploaded = reply.get("name") if isinstance(reply, dict) else None
        subfolder = reply.get("subfolder", "") if isinstance(reply, dict) else None
        if status != 200 or uploaded != name or subfolder:
            # ComfyUI keeps the name with overwrite=true; anything else means the graph would load another file.
            state.error_detail = _bounded(f"upload HTTP {status}: {raw[:MAX_ERROR_DETAIL].decode('utf-8', 'replace')}")
            raise MediaError(ENGINE_ERROR, "input asset could not be uploaded to the engine", request_id=rid)
        return name

    def model_names(self) -> dict[str, str]:
        return {m.role: comfy_model_name(m.path) for m in self.profile.models}

    def _submit(self, graph: dict[str, Any], rid: str, state: _RunState) -> str:
        body = canonical_json({"prompt": graph, "client_id": self.client_id})
        try:
            status, raw = self.http.request("POST", "/prompt", body, timeout=self.http_timeout)
        except Exception as exc:
            self._healthy = False
            state.error_detail = _bounded(f"submit failed: {type(exc).__name__}: {exc}")
            raise MediaError(ENGINE_ERROR, "media engine did not accept the job", request_id=rid) from exc
        try:
            data = json.loads(raw)
        except ValueError:
            data = None
        prompt_id = data.get("prompt_id") if isinstance(data, dict) else None
        if status != 200 or not isinstance(prompt_id, str) or not prompt_id:
            state.error_detail = _bounded(f"submit HTTP {status}: {raw[:MAX_ERROR_DETAIL].decode('utf-8', 'replace')}")
            raise MediaError(ENGINE_ERROR, "media engine rejected the job graph", request_id=rid)
        return prompt_id

    def _poll(self, prompt_id: str, rid: str, cancel_event: threading.Event, deadline: float,
              state: _RunState) -> dict[str, Any]:
        failures = 0
        path = "/history/" + urllib.parse.quote(prompt_id, safe="")
        while True:
            if cancel_event.is_set():
                self._interrupt_or_mark_unhealthy()
                raise MediaError(CANCELLED, "media job was cancelled", request_id=rid)
            if self.clock() >= deadline:
                self._interrupt_or_mark_unhealthy()
                raise MediaError(DEADLINE_EXCEEDED, "media job deadline exceeded", request_id=rid)
            process = self._process
            if process is None or process.poll() is not None:
                self._healthy = False
                state.error_detail = "ComfyUI process exited during the job"
                raise MediaError(ENGINE_ERROR, "media engine stopped during the job", request_id=rid)
            entry = None
            try:
                status, raw = self.http.request("GET", path, timeout=self.http_timeout)
                if status != 200:
                    raise ValueError(f"history HTTP {status}")
                history = json.loads(raw)
                entry = history.get(prompt_id) if isinstance(history, dict) else None
                failures = 0
            except Exception as exc:
                failures += 1
                if failures >= MAX_POLL_FAILURES:
                    self._healthy = False
                    state.error_detail = _bounded(f"history polling failed: {type(exc).__name__}: {exc}")
                    raise MediaError(ENGINE_ERROR, "media engine stopped answering", request_id=rid) from exc
            self._sample_vram(state)
            if isinstance(entry, dict):
                status_info = entry.get("status") or {}
                if status_info.get("status_str") == "error":
                    self._raise_execution_error(status_info, rid, state)
                if status_info.get("completed"):
                    return entry
            cancel_event.wait(max(0.0, min(self.poll_interval, deadline - self.clock())))

    def _interrupt_or_mark_unhealthy(self) -> None:
        # A lost interrupt can leave the prompt running on the GPU after the job
        # ended; restart before the next job instead of queueing behind it.
        if not self.interrupt():
            self._healthy = False

    def _raise_execution_error(self, status_info: Mapping[str, Any], rid: str, state: _RunState) -> None:
        detail: dict[str, Any] = {}
        for message in status_info.get("messages") or []:
            if isinstance(message, (list, tuple)) and len(message) == 2 and message[0] == "execution_error":
                detail = message[1] if isinstance(message[1], dict) else {}
        exc_type = str(detail.get("exception_type", ""))
        exc_message = str(detail.get("exception_message", ""))
        node = str(detail.get("node_type", "") or detail.get("node_id", ""))
        traceback = detail.get("traceback") or []
        tb_text = "".join(traceback) if isinstance(traceback, list) else str(traceback)
        state.error_detail = _bounded(f"{node}: {exc_type}: {exc_message}\n{tb_text}")
        lowered = f"{exc_type} {exc_message}".lower()
        if any(t.lower() in exc_type.lower() for t in _OOM_TYPES) or any(t in lowered for t in _OOM_TEXT):
            self._healthy = False  # restart before the next job: VRAM state is not trustworthy
            raise MediaError(OUT_OF_MEMORY, "media engine ran out of GPU memory", request_id=rid)
        short_type = exc_type.rsplit(".", 1)[-1][:80] or "error"
        where = f" in {node[:80]}" if node else ""
        raise MediaError(ENGINE_ERROR, f"media engine failed{where} ({short_type})", request_id=rid)

    def _output_file(self, entry: Mapping[str, Any], rid: str, template: GraphTemplate) -> dict[str, str]:
        outputs = entry.get("outputs") or {}
        nodes = [template.output_node] + sorted(k for k in outputs if k != template.output_node)
        for node in nodes:
            node_out = outputs.get(node) or {}
            for key in ("videos", "images", "gifs"):
                for item in node_out.get(key) or []:
                    if isinstance(item, dict) and isinstance(item.get("filename"), str):
                        return {"filename": item["filename"], "subfolder": str(item.get("subfolder", "")),
                                "type": str(item.get("type", "output"))}
        raise MediaError(ENGINE_ERROR, "media engine produced no output video", request_id=rid)

    def _download(self, file: Mapping[str, str], rid: str, deadline: float) -> bytes:
        query = urllib.parse.urlencode({"filename": file["filename"], "subfolder": file["subfolder"],
                                        "type": file["type"]})
        timeout = max(0.05, min(self.http_timeout * 6, deadline - self.clock()))
        try:
            status, data = self.http.request("GET", "/view?" + query, timeout=timeout,
                                             max_bytes=self.assets.max_asset_bytes)
        except MediaError as exc:
            raise MediaError(exc.code, exc.envelope.message, request_id=rid) from exc
        except Exception as exc:
            raise MediaError(ENGINE_ERROR, "engine output could not be downloaded", request_id=rid) from exc
        if status != 200 or not data:
            raise MediaError(ENGINE_ERROR, "engine output could not be downloaded", request_id=rid)
        return data

    def _sample_vram(self, state: _RunState) -> None:
        stats = self._system_stats(self.http_timeout)
        devices = (stats or {}).get("devices") or []
        if not devices or not isinstance(devices[0], dict):
            return
        total, free = devices[0].get("vram_total"), devices[0].get("vram_free")
        if type(total) is int and type(free) is int:
            state.vram_total = total
            state.vram_min_free = free if state.vram_min_free is None else min(state.vram_min_free, free)

    # -- evidence ----------------------------------------------------------

    def _peak_rss_bytes(self) -> int | None:
        process = self._process
        pid = getattr(process, "pid", None)
        if not isinstance(pid, int):
            return None
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            return None
        return None

    def _write_evidence(self, request: MediaGenerationRequest, state: _RunState, run_seconds: float,
                        error: MediaError | None) -> str:
        profile = self.profile
        diffusion = next((m for m in profile.models if m.role == "diffusion"), None)
        model_id = PurePosixPath(diffusion.path).name if diffusion is not None else profile.config_id
        try:
            run = RunIdentity(run_id=request.request_id, request_id=request.request_id, model_id=model_id,
                              config_id=profile.config_id, source_commit=profile.engine.revision)
        except ValueError:
            run = RunIdentity(run_id=request.request_id, request_id=request.request_id,
                              model_id=profile.config_id, config_id=profile.config_id,
                              source_commit=profile.engine.revision)
        peak_vram = (state.vram_total - state.vram_min_free
                     if state.vram_total is not None and state.vram_min_free is not None else None)
        fields = {
            "engine": {"kind": self.engine_kind, "name": profile.engine.name, "repository": profile.engine.repository,
                       "revision": profile.engine.revision,
                       "observed_revision": self._observed.get(profile.engine.name)},
            "custom_nodes": [{"name": n.name, "repository": n.repository, "revision": n.revision,
                              "observed_revision": self._observed.get(n.name)} for n in profile.custom_nodes],
            "models": [{"role": m.role, "path": m.path, "repository": m.repository, "revision": m.revision,
                        "size_bytes": m.size_bytes, "sha256": m.sha256} for m in profile.models],
            "launch_flags": list(profile.launch_flags),
            "graph_template": state.template_name or self.template.name,
            "graph_sha256": state.graph_sha256,
            "request": request.to_dict(),
            "effective_steps": profile.effective_steps(request.steps),
            "input_asset_ids": [ref.asset_id for ref in request.input_assets],
            "input_uploads": list(state.uploads or []),
            "prompt_id": state.prompt_id,
            "engine_restarted": state.restarted,
            "timings": {"started_at": state.started_at, "submitted_at": state.submitted_at,
                        "finished_at": state.finished_at, "run_seconds": round(run_seconds, 6),
                        "restart_seconds": state.restart_seconds, "engine_start_seconds": self.start_seconds},
            "peak_vram_bytes_sampled": peak_vram,
            "peak_host_rss_bytes": self._peak_rss_bytes(),
            "output": {"asset_id": state.output_asset_id, "file": state.output_file,
                       "fps": profile.defaults.fps},
            "outcome": {"status": "completed" if error is None else "failed",
                        "code": None if error is None else error.code,
                        "error_detail": state.error_detail},
        }
        manifest = EvidenceManifest(run=run, fields=fields).to_dict()
        data = canonical_json(manifest)
        digest = hashlib.sha256(data).hexdigest()
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        path = self.evidence_dir / f"{digest}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
        self.last_evidence_path = path
        return digest


def _bounded(text: str) -> str:
    return text[:MAX_ERROR_DETAIL]


def _with_evidence(result: MediaGenerationResult, digest: str) -> MediaGenerationResult:
    data = result.to_dict()
    data["evidence_sha256"] = digest
    return MediaGenerationResult.from_dict(data)
