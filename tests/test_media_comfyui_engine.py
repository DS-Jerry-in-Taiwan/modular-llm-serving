"""ComfyUIEngine against a fake ComfyUI HTTP server on an ephemeral loopback port (no GPU)."""
import hashlib
import json
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest

from fake_comfyui import FakeComfyUI, FakeProcess, free_port, video_bytes

from inference_lab.media import AssetStore, ComfyUIEngine, LocalMediaClient, media_validator, parse_profile
from inference_lab.media_contract import (
    CANCELLED, DEADLINE_EXCEEDED, ENGINE_ERROR, ENGINE_START_FAILED, OUT_OF_MEMORY, JobStatus, MediaError,
    MediaGenerationRequest, MediaGenerationResult,
)
from inference_lab.serving import EngineState, ResidentSupervisor
from inference_lab.serving.admission import AdmissionQueue

CONFIG_ID = "comfy-h3-t2v-test"
COMFY_REV = "0123456789abcdef0123456789abcdef01234567"
GGUF_REV = "f" * 40
FLAGS = ("--cache-none", "--reserve-vram", "2")


def model(role, path, sha, fmt="safetensors", models_root=None):
    size = 1000
    if models_root is not None:  # write a real (tiny) model file so admission can verify the pin
        data = f"fake {role} weights".encode()
        target = Path(models_root) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        size, sha = len(data), hashlib.sha256(data).hexdigest()
    return {"role": role, "repository": "owner/models", "revision": COMFY_REV, "filename": path.split("/")[-1],
            "path": path, "size_bytes": size, "sha256": sha, "format": fmt}


def h3_profile(models_root=None):
    model_ = lambda *args: model(*args, models_root=models_root)  # noqa: E731
    return parse_profile({
        "schema_version": 1, "config_id": CONFIG_ID, "engine_kind": "comfyui",
        "engine": {"name": "ComfyUI", "repository": "comfyanonymous/ComfyUI", "revision": COMFY_REV},
        "custom_nodes": [{"name": "ComfyUI-GGUF", "repository": "city96/ComfyUI-GGUF", "revision": GGUF_REV}],
        "models": [
            model_("diffusion", "diffusion_models/Sulphur-3-Q3_K_M.gguf", "a1" * 32, "gguf"),
            model_("text_encoder", "text_encoders/qwen3vl_h3.safetensors", "b2" * 32),
            model_("vae", "vae/h3_video_vae.safetensors", "c3" * 32),
            model_("audio_vae", "vae/h3_audio_vae.safetensors", "d4" * 32),
            model_("lora", "loras/h3_turbo_8step.safetensors", "e5" * 32),
        ],
        "launch_flags": list(FLAGS), "graph_template": "h3_t2v", "supported_kinds": ["t2v"],
        "defaults": {"steps": 8, "fps": 24},
        "limits": {"min_side": 256, "max_side": 1280, "side_multiple": 32, "max_pixels": 921600,
                   "min_frames": 5, "max_frames": 241, "frames_modulus": 4, "frames_offset": 1,
                   "min_steps": 1, "max_steps": 20, "supports_audio": True},
    })


PINNED = {"ComfyUI": COMFY_REV, "ComfyUI-GGUF": GGUF_REV}


def pinned_reader(revisions=PINNED):
    def read(path):
        name = "ComfyUI" if Path(path).parent.name != "custom_nodes" else Path(path).name
        return revisions.get(name)
    return read


def t2v(request_id="h3-1", **overrides):
    fields = dict(request_id=request_id, kind="t2v", config_id=CONFIG_ID, prompt="a red fox in snow",
                  width=832, height=480, frames=21, seed=7, steps=6)
    fields.update(overrides)
    return MediaGenerationRequest(**fields)


def expected_graph(request_id="h3-1", *, prompt="a red fox in snow", width=832, height=480, frames=21, seed=7,
                   steps=6, with_audio=True):
    graph = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "Sulphur-3-Q3_K_M.gguf"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_h3.safetensors", "type": "minimax",
                                                      "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "h3_video_vae.safetensors"}},
        "5": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0],
                                                               "lora_name": "h3_turbo_8step.safetensors",
                                                               "strength_model": 1.0}},
        "6": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt,
                                                                 "width": width, "height": height,
                                                                 "length": frames}},
        "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "9": {"class_type": "BasicScheduler", "inputs": {"model": ["5", 0], "scheduler": "simple", "steps": steps,
                                                          "denoise": 1.0}},
        "10": {"class_type": "BasicGuider", "inputs": {"model": ["5", 0], "conditioning": ["6", 0]}},
        "11": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["7", 0], "guider": ["10", 0],
                                                                  "sampler": ["8", 0], "sigmas": ["9", 0],
                                                                  "latent_image": ["6", 1]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "14": {"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "fps": 24}},
        "15": {"class_type": "SaveVideo", "inputs": {"video": ["14", 0],
                                                      "filename_prefix": f"inference-lab/{CONFIG_ID}/{request_id}",
                                                      "format": "auto", "codec": "auto"}},
    }
    if with_audio:
        graph["4"] = {"class_type": "VAELoader", "inputs": {"vae_name": "h3_audio_vae.safetensors"}}
        graph["13"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}}
        graph["14"]["inputs"]["audio"] = ["13", 0]
    return graph


class EngineFixture:
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.assets = AssetStore(self.tmp / "assets")
        self.evidence_dir = self.tmp / "evidence"
        self.profile = h3_profile()

    def make_engine(self, fake=None, **kwargs):
        fake = fake or FakeComfyUI()
        kwargs.setdefault("launcher", fake.launcher)
        kwargs.setdefault("revision_reader", pinned_reader())
        kwargs.setdefault("start_timeout_seconds", 5)
        kwargs.setdefault("poll_interval_seconds", 0.02)
        kwargs.setdefault("stop_timeout_seconds", 2)
        engine = ComfyUIEngine(self.profile, self.assets, install_dir=self.tmp / "ComfyUI", port=fake.port,
                               evidence_dir=self.evidence_dir, **kwargs)
        self.addCleanup(engine.stop)
        self.addCleanup(fake.shutdown)
        return engine, fake

    def evidence(self, digest):
        data = (self.evidence_dir / f"{digest}.json").read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
        return json.loads(data)


class LifecycleTests(EngineFixture, unittest.TestCase):
    def test_start_launches_loopback_comfyui_with_profile_flags_and_becomes_ready(self):
        engine, fake = self.make_engine(FakeComfyUI(ready_after=3))
        engine.start()
        self.assertTrue(engine.ready())
        self.assertEqual(fake.launches, [[sys.executable, "main.py", "--listen", "127.0.0.1", "--port",
                                          str(fake.port), "--disable-auto-launch", *FLAGS]])
        engine.stop()
        self.assertFalse(engine.ready())
        self.assertFalse(fake.running)

    def test_process_that_exits_during_start_is_engine_start_failed(self):
        fake = FakeComfyUI()
        engine, _ = self.make_engine(fake, launcher=lambda argv, **kw: FakeProcess(fake, exit_code=1))
        with self.assertRaises(MediaError) as caught:
            engine.start()
        self.assertEqual(caught.exception.code, ENGINE_START_FAILED)
        self.assertFalse(engine.ready())

    def test_never_ready_times_out_and_kills_the_process(self):
        engine, fake = self.make_engine(FakeComfyUI(ready_after=None), start_timeout_seconds=0.3)
        with self.assertRaises(MediaError) as caught:
            engine.start()
        self.assertEqual(caught.exception.code, ENGINE_START_FAILED)
        self.assertFalse(fake.running)  # killed, not left behind
        self.assertFalse(engine.ready())

    def test_revision_mismatch_refuses_to_launch(self):
        for wrong in ({**PINNED, "ComfyUI": "1" * 40}, {**PINNED, "ComfyUI-GGUF": None}):
            engine, fake = self.make_engine(revision_reader=pinned_reader(wrong))
            with self.assertRaises(MediaError) as caught:
                engine.start()
            self.assertEqual(caught.exception.code, ENGINE_START_FAILED)
            self.assertEqual(fake.launches, [])

    def test_port_already_answering_is_not_mistaken_for_our_engine(self):
        listener = socket.socket()
        self.addCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        engine, fake = self.make_engine(FakeComfyUI(port=listener.getsockname()[1]))
        with self.assertRaises(MediaError) as caught:
            engine.start()
        self.assertEqual(caught.exception.code, ENGINE_START_FAILED)
        self.assertEqual(fake.launches, [])

    def test_non_loopback_host_is_rejected(self):
        with self.assertRaises(ValueError):
            ComfyUIEngine(self.profile, self.assets, install_dir=self.tmp, port=free_port(), host="0.0.0.0")

    def test_default_launcher_runs_main_py_in_its_own_process_group_and_stop_terminates_it(self):
        install = self.tmp / "ComfyUI"
        install.mkdir()
        shutil.copy(Path(__file__).with_name("fake_comfyui.py"), install / "main.py")
        port = free_port()
        engine = ComfyUIEngine(self.profile, self.assets, install_dir=install, port=port,
                               models_root=self.tmp / "models", revision_reader=pinned_reader(),
                               evidence_dir=self.evidence_dir, start_timeout_seconds=20,
                               poll_interval_seconds=0.05, stop_timeout_seconds=5)
        self.addCleanup(engine.stop)
        engine.start()
        self.assertTrue(engine.ready())
        argv = json.loads((install / "argv.json").read_text())
        config = self.evidence_dir / "config" / f"extra_model_paths-{CONFIG_ID}.yaml"
        self.assertEqual(argv, ["--listen", "127.0.0.1", "--port", str(port), "--disable-auto-launch",
                                "--extra-model-paths-config", str(config), *FLAGS])
        text = config.read_text()
        for folder in ("diffusion_models", "text_encoders", "vae", "loras"):
            self.assertIn(f"    {folder}: {folder}\n", text)
        engine.stop()
        self.assertFalse(engine.ready())
        with self.assertRaises(OSError):  # the process group is gone: nothing listens any more
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()


class RunTests(EngineFixture, unittest.TestCase):
    def started(self, fake=None, **kwargs):
        engine, fake = self.make_engine(fake, **kwargs)
        engine.start()
        return engine, fake

    def test_submitted_graph_is_the_h3_t2v_template_with_request_parameters(self):
        engine, fake = self.started()
        engine.run(t2v(), threading.Event())
        engine.run(t2v("h3-2", prompt="waves", width=480, height=832, frames=33, seed=99, steps=None,
                       with_audio=False), threading.Event())
        self.assertEqual(fake.prompts[0]["prompt"], expected_graph())
        self.assertEqual(fake.prompts[1]["prompt"], expected_graph(
            "h3-2", prompt="waves", width=480, height=832, frames=33, seed=99, steps=8, with_audio=False))
        self.assertEqual(fake.prompts[0]["client_id"], engine.client_id)

    def test_success_stores_output_video_and_returns_result(self):
        engine, fake = self.started()
        result = engine.run(t2v(), threading.Event())
        self.assertIsInstance(result, MediaGenerationResult)
        self.assertEqual((result.request_id, result.config_id, result.width, result.height, result.frames,
                          result.seed, result.fps), ("h3-1", CONFIG_ID, 832, 480, 21, 7, 24))
        self.assertAlmostEqual(result.duration_seconds, 21 / 24, places=5)
        self.assertEqual(result.output.media_type, "video/mp4")
        prompt_id = next(iter(fake.jobs))
        self.assertEqual(self.assets.fetch(result.output.asset_id), video_bytes(prompt_id))
        self.assertEqual(fake.views, [{"filename": f"{prompt_id}_00001_.mp4",
                                       "subfolder": f"inference-lab/{CONFIG_ID}", "type": "output"}])

    def test_cancel_calls_interrupt_and_ends_cancelled(self):
        engine, fake = self.started(FakeComfyUI(behaviours=["hang"]))
        cancel = threading.Event()
        outcome = {}

        def run():
            try:
                engine.run(t2v(), cancel)
            except MediaError as exc:
                outcome["error"] = exc

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(fake.first_poll.wait(5))
        cancel.set()
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(outcome["error"].code, CANCELLED)
        self.assertEqual(fake.interrupts, 1)
        self.assertTrue(engine.ready())  # a cancel does not need a restart

    def test_interrupt_hook_posts_interrupt(self):
        engine, fake = self.started()
        self.assertTrue(engine.interrupt())
        self.assertEqual(fake.interrupts, 1)
        engine.stop()
        self.assertFalse(engine.interrupt())  # harmless when stopped

    def test_polling_is_bounded_by_the_run_deadline(self):
        engine, fake = self.started(FakeComfyUI(behaviours=["hang"]), run_timeout_seconds=0.3)
        with self.assertRaises(MediaError) as caught:
            engine.run(t2v(), threading.Event())
        self.assertEqual(caught.exception.code, DEADLINE_EXCEEDED)
        self.assertEqual(fake.interrupts, 1)

    def test_out_of_memory_marks_engine_unhealthy_and_next_run_restarts_it(self):
        engine, fake = self.started(FakeComfyUI(behaviours=["oom", "complete"]))
        with self.assertRaises(MediaError) as caught:
            engine.run(t2v(), threading.Event())
        self.assertEqual(caught.exception.code, OUT_OF_MEMORY)
        self.assertNotIn("Traceback", str(caught.exception))
        self.assertFalse(engine.ready())
        failed = json.loads(engine.last_evidence_path.read_bytes())
        self.assertEqual(failed["fields"]["outcome"]["code"], OUT_OF_MEMORY)
        self.assertIn("CUDA out of memory", failed["fields"]["outcome"]["error_detail"])

        result = engine.run(t2v("h3-2"), threading.Event())
        self.assertEqual(len(fake.launches), 2)  # restarted before the next job
        self.assertTrue(self.evidence(result.evidence_sha256)["fields"]["engine_restarted"])

    def test_other_execution_error_is_bounded_engine_error(self):
        engine, _ = self.started(FakeComfyUI(behaviours=["error"]))
        with self.assertRaises(MediaError) as caught:
            engine.run(t2v(), threading.Event())
        self.assertEqual(caught.exception.code, ENGINE_ERROR)
        message = caught.exception.envelope.message
        self.assertNotIn("/secret", message)
        self.assertNotIn("Traceback", message)
        self.assertIn("/secret/path", json.loads(engine.last_evidence_path.read_bytes())
                      ["fields"]["outcome"]["error_detail"])  # raw detail stays in local evidence
        self.assertTrue(engine.ready())

    def test_evidence_records_profile_revisions_models_parameters_and_output(self):
        engine, fake = self.started()
        result = engine.run(t2v(), threading.Event())
        record = self.evidence(result.evidence_sha256)
        self.assertEqual(record["run"]["config_id"], CONFIG_ID)
        self.assertEqual(record["run"]["source_commit"], COMFY_REV)
        fields = record["fields"]
        self.assertEqual((fields["engine"]["revision"], fields["engine"]["observed_revision"]), (COMFY_REV, COMFY_REV))
        self.assertEqual([(n["name"], n["revision"]) for n in fields["custom_nodes"]], [("ComfyUI-GGUF", GGUF_REV)])
        self.assertEqual({m["role"]: m["sha256"] for m in fields["models"]},
                         {m.role: m.sha256 for m in self.profile.models})
        self.assertEqual(fields["launch_flags"], list(FLAGS))
        self.assertEqual(fields["graph_template"], "h3_t2v")
        submitted = fake.prompts[0]["prompt"]
        self.assertEqual(fields["graph_sha256"], hashlib.sha256(
            json.dumps(submitted, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
        self.assertEqual(fields["request"], t2v().to_dict())
        self.assertEqual(fields["prompt_id"], next(iter(fake.jobs)))
        self.assertEqual(fields["output"]["asset_id"], result.output.asset_id)
        self.assertEqual(fields["outcome"], {"status": "completed", "code": None, "error_detail": None})
        self.assertEqual(fields["peak_vram_bytes_sampled"], 8 * 2**30)
        self.assertGreaterEqual(fields["timings"]["run_seconds"], 0)
        self.assertFalse(fields["engine_restarted"])


class AdmissionEndToEndTests(EngineFixture, unittest.TestCase):
    def make_client(self, fake):
        engines = []
        models_root = self.tmp / "models"
        self.profile = h3_profile(models_root)

        def factory(profile):
            engine, _ = self.make_engine(fake)
            engines.append(engine)
            return engine

        supervisor = ResidentSupervisor(factory, default_profile=self.profile)
        queue = AdmissionQueue(supervisor, context_size=64, max_queue=4,
                               media_validator=media_validator({CONFIG_ID: self.profile},
                                                               models_root=models_root,
                                                               asset_exists=self.assets.exists))
        self.addCleanup(queue.shutdown, stop_engine=True)
        return LocalMediaClient(queue, self.assets), engines

    def test_t2v_through_queue_and_local_client(self):
        fake = FakeComfyUI(behaviours=["complete", "oom", "complete"])
        client, engines = self.make_client(fake)
        first = client.submit(t2v("e2e-1")).wait(10)
        self.assertIsInstance(first, MediaGenerationResult, first)
        self.assertEqual(client.fetch_asset(first.output.asset_id), video_bytes(list(fake.jobs)[0]))
        self.assertEqual(fake.prompts[0]["prompt"], expected_graph("e2e-1"))

        oom = client.submit(t2v("e2e-2")).wait(10)
        self.assertEqual(oom.code, OUT_OF_MEMORY)
        third = client.submit(t2v("e2e-3")).wait(10)
        self.assertIsInstance(third, MediaGenerationResult, third)
        self.assertEqual(len(fake.launches), 2)  # restarted between the OOM job and the next one
        self.assertEqual(len(engines), 1)

    def test_cancel_through_client_interrupts_comfyui(self):
        fake = FakeComfyUI(behaviours=["hang"])
        client, _ = self.make_client(fake)
        job = client.submit(t2v("e2e-cancel"))
        self.assertTrue(fake.first_poll.wait(10))
        job.cancel()
        outcome = job.wait(10)
        self.assertEqual(outcome.code, CANCELLED)
        self.assertEqual(job.status(), JobStatus.CANCELLED)
        self.assertGreaterEqual(fake.interrupts, 1)


class UnhealthyEngineRestartTests(EngineFixture, unittest.TestCase):
    """An engine left unhealthy by a job restarts between jobs, not inside the next job's run."""

    def make_queue(self, fake, *, launcher=None, interrupt=None):
        models_root = self.tmp / "models"
        self.profile = h3_profile(models_root)
        engines = []

        def factory(profile):
            kwargs = {} if launcher is None else {"launcher": launcher}
            engine, _ = self.make_engine(fake, **kwargs)
            if interrupt is not None:
                engine.interrupt = interrupt
            engines.append(engine)
            return engine

        supervisor = ResidentSupervisor(factory, default_profile=self.profile)
        queue = AdmissionQueue(supervisor, context_size=64, max_queue=4,
                               media_validator=media_validator({CONFIG_ID: self.profile}, models_root=models_root,
                                                               asset_exists=self.assets.exists))
        self.addCleanup(queue.shutdown, stop_engine=True)
        return LocalMediaClient(queue, self.assets), supervisor, engines

    def wait_for_events(self, supervisor, *expected, timeout=5.0):
        """Wait until the supervisor's events end with ``expected`` (kind, reason) pairs."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            tail = [(e.kind, e.reason) for e in supervisor.events][-len(expected):]
            if tail == list(expected):
                return
            time.sleep(0.01)
        self.fail(f"events do not end with {expected}: {supervisor.events}")

    def test_oom_restart_happens_between_jobs(self):
        fake = FakeComfyUI(behaviours=["oom", "complete"])
        client, supervisor, engines = self.make_queue(fake)
        self.assertEqual(client.submit(t2v("r-1")).wait(10).code, OUT_OF_MEMORY)
        self.wait_for_events(supervisor, ("stop", "restart"), ("start", None))
        self.assertEqual(len(fake.launches), 2)  # restarted before the next job was submitted
        self.assertFalse(engines[0].needs_restart)
        self.assertEqual(supervisor.state, EngineState.READY)

        result = client.submit(t2v("r-2")).wait(10)
        self.assertIsInstance(result, MediaGenerationResult, result)
        self.assertEqual(engines[0].restarts, 0)  # the next run did not restart ComfyUI itself
        self.assertFalse(self.evidence(result.evidence_sha256)["fields"]["engine_restarted"])
        self.assertEqual(len(fake.launches), 2)
        self.assertEqual(len(engines), 1)

    def test_lost_interrupt_restart_happens_between_jobs(self):
        fake = FakeComfyUI(behaviours=["hang", "complete"])
        client, supervisor, engines = self.make_queue(fake, interrupt=lambda: False)
        job = client.submit(t2v("r-cancel"))
        self.assertTrue(fake.first_poll.wait(10))
        job.cancel()
        self.assertEqual(job.wait(10).code, CANCELLED)
        self.wait_for_events(supervisor, ("stop", "restart"), ("start", None))
        self.assertEqual(len(fake.launches), 2)
        self.assertEqual(supervisor.state, EngineState.READY)

    def test_failed_restart_fails_the_supervisor_and_the_next_job_gets_a_fresh_engine(self):
        fake = FakeComfyUI(behaviours=["oom", "complete"])
        launches = []

        def launcher(argv, *, cwd, log_path):
            launches.append(argv)
            if len(launches) == 2:  # the restart after the OOM cannot launch ComfyUI
                raise OSError("launch failed")
            return fake.launcher(argv, cwd=cwd, log_path=log_path)

        client, supervisor, engines = self.make_queue(fake, launcher=launcher)
        self.assertEqual(client.submit(t2v("f-1")).wait(10).code, OUT_OF_MEMORY)
        self.wait_for_events(supervisor, ("stop", "failed"))
        self.assertEqual(supervisor.state, EngineState.FAILED)
        self.assertIsNone(supervisor.current_profile)

        result = client.submit(t2v("f-2")).wait(10)  # the failed restart does not fail this job
        self.assertIsInstance(result, MediaGenerationResult, result)
        self.assertEqual(supervisor.state, EngineState.READY)
        self.assertEqual(len(engines), 2)  # a fresh engine replaced the broken one


class LostInterruptTests(EngineFixture, unittest.TestCase):
    """An interrupt that does not answer must not leave the engine looking healthy."""

    def hanging_engine(self, **kwargs):
        engine, fake = self.make_engine(FakeComfyUI(behaviours=["hang"]), **kwargs)
        engine.start()
        engine.interrupt = lambda: False  # the interrupt is lost: the prompt may still use the GPU
        return engine, fake

    def test_cancel_with_lost_interrupt_marks_engine_unhealthy(self):
        engine, fake = self.hanging_engine()
        cancel = threading.Event()
        outcome = {}
        worker = threading.Thread(target=lambda: outcome.setdefault("error", self._run(engine, cancel)))
        worker.start()
        self.assertTrue(fake.first_poll.wait(5))
        cancel.set()
        worker.join(5)
        self.assertEqual(outcome["error"].code, CANCELLED)
        self.assertFalse(engine.ready())

    def test_deadline_with_lost_interrupt_marks_engine_unhealthy(self):
        engine, _ = self.hanging_engine(run_timeout_seconds=0.3)
        self.assertEqual(self._run(engine, threading.Event()).code, DEADLINE_EXCEEDED)
        self.assertFalse(engine.ready())

    @staticmethod
    def _run(engine, cancel):
        try:
            engine.run(t2v(), cancel)
        except MediaError as exc:
            return exc
        return None


if __name__ == "__main__":
    unittest.main()
