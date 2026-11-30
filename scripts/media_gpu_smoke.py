#!/usr/bin/env python3
"""Manual GPU smoke for media mode (NOT part of the unit suite; needs the real GPU).

Starts the combined server (``python -m inference_lab.demo --execution-mode
resident --media``), then drives it only through HTTP: the text v2 routes and
:class:`HttpMediaClient`:

    text  ->  H3 t2v  ->  H3 extend (guided by the t2v output's tail)  ->  text

It passes only when all four jobs complete, the supervisor reports exactly two
engine switches (text -> H3, H3 -> text; t2v -> extend reuses H3), and no job
or engine log reports out-of-memory.  With ``--ltx-flf`` it then runs one
manual LTX-2.5 ``flf`` check (first/last frames taken from the t2v output) on
the same server; that check is reported separately and does not change the
smoke verdict.

Every wait has a deadline.  Evidence (timings, switch events, asset IDs, peak
VRAM, ffprobe of each output, the copied MP4s) goes to ``--output-dir``
(default ``~/.cache/inference-lab/media-smoke/<UTC timestamp>``), outside the
repository.  The server and every engine it started are stopped at the end.

    venv/bin/python scripts/media_gpu_smoke.py [--ltx-flf]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inference_lab.media_contract import (  # noqa: E402
    ErrorEnvelope, GuideClip, HttpMediaClient, MediaGenerationRequest, MediaGenerationResult,
)

H3 = "h3-sulphur3-q3km-turbo8"
LTX = "ltx25-distilled-q3kxl-flf"
#: Neutral, public prompts only.
TEXT_PROMPTS = ("In one short sentence, describe fresh snow on a quiet morning.",
                "In one short sentence, describe a fox's winter coat.")
T2V_PROMPT = "a red fox trotting through fresh snow, cinematic"
EXTEND_PROMPT = "the red fox keeps trotting through fresh snow toward a pine forest, cinematic"
FLF_PROMPT = "a red fox moving through fresh snow, smooth camera motion, cinematic"
TERMINAL = {"completed", "failed", "cancelled", "deadline_exceeded"}
OOM_MARKERS = ("outofmemoryerror", "cuda out of memory", "out of memory")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def port_answers(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


class GpuSampler(threading.Thread):
    """Samples GPU memory.used (MiB) and host used memory (MiB) every ``interval`` seconds."""

    def __init__(self, interval: float = 2.0):
        super().__init__(daemon=True)
        self.interval = interval
        self.halt = threading.Event()
        self.peak_vram_mib = None
        self.peak_host_used_mib = None
        self.samples = 0
        self.marks: list[dict] = []
        self._window_peak = None

    def mark(self, label: str) -> None:
        """Record the peak VRAM seen since the previous mark under ``label``."""
        self.marks.append({"label": label, "peak_vram_mib": self._window_peak})
        self._window_peak = None

    def run(self) -> None:
        while not self.halt.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout.split()
                vram = int(out[0]) if out else None
                if vram is not None:
                    self.peak_vram_mib = max(self.peak_vram_mib or 0, vram)
                    self._window_peak = max(self._window_peak or 0, vram)
                mem = {}
                for line in Path("/proc/meminfo").read_text().splitlines():
                    key, value = line.split(":", 1)
                    mem[key] = int(value.split()[0])
                used = (mem["MemTotal"] - mem["MemAvailable"]) // 1024
                self.peak_host_used_mib = max(self.peak_host_used_mib or 0, used)
                self.samples += 1
            except Exception:
                pass
            self.halt.wait(self.interval)


class Smoke:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.out = Path(args.output_dir).expanduser()
        self.out.mkdir(parents=True, exist_ok=True)
        self.base = f"http://127.0.0.1:{args.port}"
        self.media = HttpMediaClient(self.base, request_timeout=60)
        self.server: subprocess.Popen | None = None
        self.sampler = GpuSampler()
        self.started = time.monotonic()
        self.deadline = self.started + args.total_timeout
        self.summary: dict = {"started_at": datetime.now(timezone.utc).isoformat(), "output_dir": str(self.out),
                              "server": {"port": args.port, "comfyui_port": args.comfyui_port}, "jobs": [],
                              "checks": {}}

    # -- helpers -----------------------------------------------------------

    def remaining(self, cap: float) -> float:
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("smoke total deadline exceeded")
        return min(cap, left)

    def http_json(self, method: str, path: str, payload=None, timeout: float = 30.0):
        body = None if payload is None else json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"} if body is not None else {}
        request = urllib.request.Request(self.base + path, data=body, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, json.loads(exc.read() or b"{}")

    def info(self) -> dict:
        status, body = self.http_json("GET", "/api/v2/info", timeout=10)
        if status != 200:
            raise RuntimeError(f"/api/v2/info HTTP {status}")
        return body

    # -- server lifecycle --------------------------------------------------

    def start_server(self) -> None:
        for port in (self.args.port, self.args.comfyui_port):
            if port_answers(port):
                raise RuntimeError(f"port {port} is already in use; stop whatever owns it first")
        argv = [sys.executable, "-m", "inference_lab.demo", "--execution-mode", "resident", "--media",
                "--port", str(self.args.port), "--comfyui-port", str(self.args.comfyui_port),
                "--resident-config", str(self.args.text_config),
                "--comfyui-dir", str(Path(self.args.comfyui_dir).expanduser()),
                "--output-root", str(self.out / "demo-runs"), "--state-path", str(self.out / "v2-jobs.sqlite3"),
                "--idle-seconds", str(self.args.idle_seconds)]
        self.server_log = open(self.out / "server.log", "ab")
        log("starting combined server: " + " ".join(argv[1:]))
        self.server = subprocess.Popen(argv, cwd=str(ROOT), stdout=self.server_log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True,
                                       env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.summary["server"]["argv"] = argv[1:]
        began = time.monotonic()
        limit = began + self.remaining(self.args.ready_timeout)
        while time.monotonic() < limit:
            if self.server.poll() is not None:
                raise RuntimeError(f"server exited during start (code {self.server.returncode})")
            try:
                info = self.info()
            except Exception:
                info = None
            if info and info.get("status") == "blocked":
                raise RuntimeError("server verification blocked: " + str(info.get("error")))
            if info and info.get("ready"):
                self.summary["server"]["ready_seconds"] = round(time.monotonic() - began, 1)
                self.summary["server"]["media_models"] = info.get("media_models")
                log(f"server ready after {self.summary['server']['ready_seconds']} s; media models "
                    f"{info.get('media_models')}")
                needed = [H3] + ([LTX] if self.args.ltx_flf else [])
                bad = [c for c in needed if (info.get("media_models") or {}).get(c) != "verified"]
                if bad:
                    raise RuntimeError(f"media models not verified: {bad}")
                return
            time.sleep(2)
        raise TimeoutError("server did not become ready in time")

    def stop_server(self) -> None:
        if self.server is None:
            return
        if self.server.poll() is None:
            log("stopping server (SIGTERM)")
            try:
                os.killpg(self.server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.server.wait(120)
            except subprocess.TimeoutExpired:
                log("server did not stop in 120 s; SIGKILL")
                try:
                    os.killpg(self.server.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.server.wait(30)
        self.summary["server"]["exit_code"] = self.server.returncode
        self.server_log.close()
        # ComfyUI and llama-server run in their own process groups; the server
        # stops them on shutdown.  Make sure nothing on the engine port survived.
        leftovers = subprocess.run(["pgrep", "-af", f"main.py --listen 127.0.0.1 --port {self.args.comfyui_port}"],
                                   capture_output=True, text=True).stdout.strip()
        self.summary["server"]["leftover_comfyui"] = leftovers or None
        if leftovers:
            for line in leftovers.splitlines():
                try:
                    os.killpg(int(line.split()[0]), signal.SIGKILL)
                except (ProcessLookupError, ValueError, PermissionError):
                    pass

    # -- jobs --------------------------------------------------------------

    def text_job(self, request_id: str, prompt: str) -> dict:
        began = time.monotonic()
        status, body = self.http_json("POST", "/api/v2/runs", {"request_id": request_id, "prompt": prompt,
                                                               "max_new_tokens": 64})
        if status != 202:
            raise RuntimeError(f"text submit HTTP {status}: {body}")
        limit = began + self.remaining(self.args.text_timeout)
        record = None
        while time.monotonic() < limit:
            _, record = self.http_json("GET", f"/api/v2/runs/{request_id}")
            if record.get("status") in TERMINAL:
                break
            time.sleep(1)
        entry = {"request_id": request_id, "kind": "text", "status": record.get("status") if record else None,
                 "seconds": round(time.monotonic() - began, 1),
                 "reply_chars": len(((record or {}).get("response") or {}).get("text", "") or ""),
                 "error": (record or {}).get("error")}
        self.sampler.mark(request_id)
        entry["peak_vram_mib_window"] = self.sampler.marks[-1]["peak_vram_mib"]
        self.summary["jobs"].append(entry)
        log(f"text {request_id}: {entry['status']} in {entry['seconds']} s")
        return entry

    def media_job(self, request: MediaGenerationRequest) -> tuple[dict, MediaGenerationResult | None]:
        began = time.monotonic()
        job = self.media.submit(request)
        outcome = job.wait(self.remaining(request.deadline_seconds + 60))
        entry = {"request_id": request.request_id, "kind": request.kind, "config_id": request.config_id,
                 "seconds": round(time.monotonic() - began, 1),
                 "params": {"width": request.width, "height": request.height, "frames": request.frames,
                            "steps": request.steps, "seed": request.seed},
                 "input_asset_ids": [ref.asset_id for ref in request.input_assets]}
        result = None
        if isinstance(outcome, MediaGenerationResult):
            result = outcome
            entry.update(status="completed", output_asset_id=outcome.output.asset_id,
                         evidence_sha256=outcome.evidence_sha256, duration_seconds=outcome.duration_seconds)
            data = self.media.fetch_asset(outcome.output.asset_id)
            path = self.out / f"{request.request_id}.mp4"
            path.write_bytes(data)
            entry["output_file"] = str(path)
            entry["output_bytes"] = len(data)
            entry["ffprobe"] = ffprobe(path)
            entry["engine_evidence"] = self.engine_evidence(outcome.evidence_sha256)
        else:
            assert isinstance(outcome, ErrorEnvelope)
            entry.update(status="failed", error=outcome.to_dict())
            if outcome.code == "wait_timeout":
                job.cancel()
        self.sampler.mark(request.request_id)
        entry["peak_vram_mib_window"] = self.sampler.marks[-1]["peak_vram_mib"]
        self.summary["jobs"].append(entry)
        log(f"{request.kind} {request.request_id}: {entry['status']} in {entry['seconds']} s"
            + (f" error={entry['error']}" if "error" in entry else ""))
        return entry, result

    def engine_evidence(self, digest: str) -> dict | None:
        """Selected fields of the ComfyUI engine's evidence record (local file next to the asset store)."""
        root = Path(os.environ.get("INFERENCE_LAB_ASSET_ROOT", Path.home() / ".cache/inference-lab/assets"))
        path = root.with_name(root.name + "-evidence") / f"{digest}.json"
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        fields = data.get("fields", data)
        return {"path": str(path), "timings": fields.get("timings"), "engine_restarted": fields.get("engine_restarted"),
                "peak_vram_bytes_sampled": fields.get("peak_vram_bytes_sampled"),
                "peak_host_rss_bytes": fields.get("peak_host_rss_bytes"), "graph_template": fields.get("graph_template"),
                "input_uploads": fields.get("input_uploads"), "outcome": fields.get("outcome")}

    def tail_clip(self, source: Path, frames: int) -> bytes:
        """The last ``frames`` frames of ``source`` (with matching audio) as an H.264/AAC MP4."""
        total = count_frames(source)
        start = max(0, total - frames)
        target = self.out / f"{source.stem}-tail{frames}.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(source),
                        "-vf", f"select=gte(n\\,{start}),setpts=PTS-STARTPTS",
                        "-af", f"atrim=start={start / 24:.6f},asetpts=PTS-STARTPTS",
                        "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", "-r", "24",
                        "-c:a", "aac", "-b:a", "256k", str(target)], check=True, timeout=300)
        return target.read_bytes()

    def frame_png(self, source: Path, which: str) -> bytes:
        """The first or last frame of ``source`` as a PNG."""
        index = 0
        if which == "last":
            index = count_frames(source) - 1
        target = self.out / f"{source.stem}-{which}.png"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(source), "-vf", f"select=eq(n\\,{index})",
                        "-frames:v", "1", "-update", "1", str(target)], check=True, timeout=120)
        return target.read_bytes()

    # -- scenario ----------------------------------------------------------

    def run(self) -> int:
        stamp = utc_stamp().lower()
        self.sampler.start()
        verdict = 1
        try:
            self.start_server()
            self.sampler.mark("startup")
            text1 = self.text_job(f"smoke-{stamp}-text-1", TEXT_PROMPTS[0])
            t2v_req = MediaGenerationRequest(
                request_id=f"smoke-{stamp}-h3-t2v", kind="t2v", config_id=H3, prompt=T2V_PROMPT,
                width=608, height=352, frames=56, seed=42, steps=6, deadline_seconds=self.args.media_deadline)
            t2v, t2v_result = self.media_job(t2v_req)
            extend = None
            if t2v_result is not None:
                guide_bytes = self.tail_clip(Path(t2v["output_file"]), 22)
                guide_ref = self.media.put_asset(guide_bytes, "video/mp4")
                ext_req = MediaGenerationRequest(
                    request_id=f"smoke-{stamp}-h3-extend", kind="extend", config_id=H3, prompt=EXTEND_PROMPT,
                    width=608, height=352, frames=56, seed=43, steps=6, guide=GuideClip(guide_ref, at_frame=0),
                    deadline_seconds=self.args.media_deadline)
                extend, _ = self.media_job(ext_req)
            text2 = self.text_job(f"smoke-{stamp}-text-2", TEXT_PROMPTS[1])
            engine = self.info().get("engine") or {}
            self.summary["engine_after_smoke"] = engine
            statuses = [j["status"] for j in (text1, t2v, extend or {"status": "skipped"}, text2)]
            ooms = self.oom_findings()
            checks = {
                "four_jobs_completed": statuses == ["completed"] * 4,
                "statuses": statuses,
                "switch_count": engine.get("switch_count"),
                "exactly_two_switches": engine.get("switch_count") == 2,
                "switches": [(e["from_profile"], e["profile"]) for e in engine.get("events", [])
                             if e["kind"] == "switch"],
                "no_out_of_memory": not ooms,
                "oom_findings": ooms,
                "outputs_valid_video": all(valid_video(j.get("ffprobe")) for j in (t2v, extend or {})),
            }
            self.summary["checks"] = checks
            passed = (checks["four_jobs_completed"] and checks["exactly_two_switches"] and checks["no_out_of_memory"]
                      and checks["outputs_valid_video"])
            self.summary["smoke_passed"] = passed
            log(f"SMOKE {'PASSED' if passed else 'FAILED'}: statuses={statuses} switches={checks['switch_count']} "
                f"oom={bool(ooms)}")
            verdict = 0 if passed else 1
            if self.args.ltx_flf and t2v_result is not None:
                self.ltx_flf(stamp, Path(t2v["output_file"]))
        except Exception as exc:
            self.summary["fatal"] = f"{type(exc).__name__}: {exc}"
            log(f"FATAL {self.summary['fatal']}")
        finally:
            try:
                self.summary["engine_final"] = self.info().get("engine")
            except Exception:
                pass
            self.stop_server()
            self.sampler.halt.set()
            self.sampler.join(10)
            self.summary["peak_vram_mib"] = self.sampler.peak_vram_mib
            self.summary["peak_host_used_mib"] = self.sampler.peak_host_used_mib
            self.summary["vram_windows"] = self.sampler.marks
            self.summary["total_seconds"] = round(time.monotonic() - self.started, 1)
            (self.out / "summary.json").write_text(json.dumps(self.summary, indent=2, default=str) + "\n")
            log(f"summary: {self.out / 'summary.json'}")
        return verdict

    def ltx_flf(self, stamp: str, source: Path) -> None:
        log("manual LTX-2.5 flf check")
        first = self.media.put_asset(self.frame_png(source, "first"), "image/png")
        last = self.media.put_asset(self.frame_png(source, "last"), "image/png")
        request = MediaGenerationRequest(
            request_id=f"smoke-{stamp}-ltx-flf", kind="flf", config_id=LTX, prompt=FLF_PROMPT, width=832, height=480,
            frames=105, seed=42, first_image=first, last_image=last, deadline_seconds=self.args.media_deadline)
        entry, _ = self.media_job(request)
        engine = self.info().get("engine") or {}
        self.summary["ltx_flf"] = {"status": entry["status"], "request_id": entry["request_id"],
                                   "switch_count_after": engine.get("switch_count"),
                                   "valid_video": valid_video(entry.get("ffprobe")), "oom_findings": self.oom_findings()}

    def oom_findings(self) -> list[str]:
        found = []
        for job in self.summary["jobs"]:
            if (job.get("error") or {}).get("code") == "out_of_memory":
                found.append(f"job {job['request_id']} failed with out_of_memory")
        root = Path(os.environ.get("INFERENCE_LAB_ASSET_ROOT", Path.home() / ".cache/inference-lab/assets"))
        logs = root.with_name(root.name + "-evidence") / "logs"
        for path in [self.out / "server.log", *sorted(logs.glob(f"comfyui-*-{self.args.comfyui_port}.log"))]:
            try:
                text = path.read_text(errors="replace")[self.log_offsets.get(str(path), 0):].lower()
            except OSError:
                continue
            if any(marker in text for marker in OOM_MARKERS):
                found.append(f"{path.name} mentions out of memory")
        return found

    def remember_log_offsets(self) -> None:
        """Only log lines written by this run count for the OOM check."""
        root = Path(os.environ.get("INFERENCE_LAB_ASSET_ROOT", Path.home() / ".cache/inference-lab/assets"))
        logs = root.with_name(root.name + "-evidence") / "logs"
        self.log_offsets = {str(p): len(p.read_text(errors="replace")) for p in logs.glob("comfyui-*.log")}


def count_frames(path: Path) -> int:
    return int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                               "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
                              capture_output=True, text=True, check=True, timeout=120).stdout.strip().split(",")[0])


def ffprobe(path: Path) -> dict:
    completed = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                                "stream=index,codec_type,codec_name,width,height,nb_read_frames,r_frame_rate,"
                                "sample_rate,channels:format=duration,format_name",
                                "-of", "json", str(path)], capture_output=True, text=True, timeout=120)
    try:
        return json.loads(completed.stdout)
    except ValueError:
        return {"error": completed.stderr[-500:]}


def valid_video(probe: dict | None) -> bool:
    if not probe or "streams" not in probe:
        return False
    video = [s for s in probe["streams"] if s.get("codec_type") == "video"]
    audio = [s for s in probe["streams"] if s.get("codec_type") == "audio"]
    try:
        duration = float(probe["format"]["duration"])
        frames = int(video[0]["nb_read_frames"])
    except (KeyError, IndexError, TypeError, ValueError):
        return False
    return bool(video) and bool(audio) and duration > 0 and frames > 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=7871)
    parser.add_argument("--comfyui-port", type=int, default=8190)
    parser.add_argument("--comfyui-dir", default=str(Path.home() / "apps/ComfyUI"))
    parser.add_argument("--text-config", default=str(ROOT / "experiments/qwen38-27b-q4-gpu40.json"))
    parser.add_argument("--output-dir", default=str(Path.home() / ".cache/inference-lab/media-smoke" / utc_stamp()))
    parser.add_argument("--ready-timeout", type=float, default=1800.0,
                        help="server start incl. first-time model hashing")
    parser.add_argument("--text-timeout", type=float, default=900.0)
    parser.add_argument("--media-deadline", type=int, default=1800, help="per media job deadline_seconds")
    parser.add_argument("--idle-seconds", type=float, default=1800.0)
    parser.add_argument("--total-timeout", type=float, default=7200.0)
    parser.add_argument("--ltx-flf", action="store_true", help="also run one manual LTX-2.5 flf check")
    args = parser.parse_args(argv)
    smoke = Smoke(args)
    smoke.remember_log_offsets()
    return smoke.run()


if __name__ == "__main__":
    raise SystemExit(main())
