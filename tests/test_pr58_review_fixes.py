"""Regression tests for the PR #58 review (no GPU)."""
import tempfile
import threading
import time
import unittest
from pathlib import Path

from fake_comfyui import FakeComfyUI
from media_client_behaviour import t2v_request
from test_media_comfyui_engine import CONFIG_ID, EngineFixture, h3_profile, t2v

from inference_lab.media import LocalMediaClient, media_validator
from inference_lab.media_contract import (
    CANCELLED, DEADLINE_EXCEEDED, ENGINE_START_FAILED, OUT_OF_MEMORY, MediaError, MediaGenerationResult,
)

from inference_lab.serving import EngineState, ResidentSupervisor
from inference_lab.serving.admission import AdmissionQueue
from inference_lab.web.jobs import ResidentDemoManager
from inference_lab.web.media_mode import MediaModeConfig

TEXT_CONFIG = {"model": {"filename": "q.gguf"},
               "runtime": {"revision": "a" * 40, "context_size": 128, "gpu_layers": 0, "threads": 1, "parallel": 1}}


def returns_within(test, fn, seconds=1.0):
    out = {}
    worker = threading.Thread(target=lambda: out.setdefault("value", fn()), daemon=True)
    worker.start()
    worker.join(seconds)
    test.assertFalse(worker.is_alive(), f"call still blocked after {seconds} s")
    return out.get("value")


class SlowStartEngine:
    started = None
    release = None

    def start(self):
        type(self).started.set()
        type(self).release.wait(10)

    def ready(self):
        return True

    def stop(self):
        pass

    def generate(self, request, cancellation):
        return {"content": "x"}


class EngineStartDoesNotBlockReadersTests(unittest.TestCase):
    def setUp(self):
        SlowStartEngine.started, SlowStartEngine.release = threading.Event(), threading.Event()
        self.addCleanup(SlowStartEngine.release.set)

    def test_supervisor_state_readable_while_engine_starts(self):
        supervisor = ResidentSupervisor(lambda profile: SlowStartEngine())
        threading.Thread(target=supervisor.ensure, args=("p1",), daemon=True).start()
        self.assertTrue(SlowStartEngine.started.wait(5))
        self.assertEqual(returns_within(self, lambda: supervisor.state), EngineState.STARTING)
        returns_within(self, lambda: (supervisor.events, supervisor.switch_count, supervisor.current_profile))

    def test_info_and_cancel_do_not_wait_for_engine_start(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        manager = ResidentDemoManager("u", "u", temp.name, TEXT_CONFIG, engine_factory=SlowStartEngine,
                                      verify_async=False, source_commit="b" * 40)
        self.addCleanup(manager.shutdown)
        self.addCleanup(SlowStartEngine.release.set)
        manager.submit({"request_id": "r1", "prompt": "hi", "max_new_tokens": 4})
        self.assertTrue(SlowStartEngine.started.wait(5))
        info = returns_within(self, manager.info)
        self.assertEqual(info["engine"]["state"], "starting")
        returns_within(self, lambda: manager.cancel("r1"))


class TextOnlyIdleTests(unittest.TestCase):
    def test_text_only_manager_keeps_its_engine_resident(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        manager = ResidentDemoManager("u", "u", temp.name, TEXT_CONFIG, engine_factory=SlowStartEngine,
                                      verify_async=False, source_commit="b" * 40)
        self.addCleanup(manager.shutdown)
        self.assertIsNone(manager.queue.idle_seconds)


class MediaValidationOutsideQueueLockTests(unittest.TestCase):
    def test_slow_media_validation_does_not_block_the_queue(self):
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def slow_validator(request):  # stands in for a multi-GB model hash
            entered.set()
            release.wait(10)
            return request.config_id

        queue = AdmissionQueue(ResidentSupervisor(lambda profile: None), context_size=64,
                               media_validator=slow_validator, idle_seconds=None)
        self.addCleanup(queue.shutdown)
        submitter = threading.Thread(target=self._submit_quietly, args=(queue, t2v_request("m1")), daemon=True)
        submitter.start()
        self.addCleanup(lambda: (release.set(), submitter.join(5)))
        self.assertTrue(entered.wait(5))
        returns_within(self, lambda: (queue.queued, queue.get("other"), queue.cancel("other")))

    @staticmethod
    def _submit_quietly(queue, request):
        try:
            queue.submit(request)
        except Exception:
            pass  # the queue may close first during cleanup; this test only checks that readers do not wait

    def test_idempotent_retry_is_still_one_job(self):
        calls = []

        def validator(request):
            calls.append(request.request_id)
            return request.config_id

        queue = AdmissionQueue(ResidentSupervisor(lambda profile: None), context_size=64, max_queue=4,
                               media_validator=validator, idle_seconds=None)
        self.addCleanup(queue.shutdown)
        first = queue.submit(t2v_request("m1", idempotency_key="k1"))
        again = queue.submit(t2v_request("m1", idempotency_key="k1"))
        self.assertEqual(first.request_id, again.request_id)
        self.assertEqual(calls, ["m1"])


class AssetCapConfigTests(unittest.TestCase):
    def test_media_mode_config_carries_an_asset_cap(self):
        config = MediaModeConfig(comfyui_dir=Path("/nonexistent"), asset_root=Path("/tmp/x"),
                                 asset_max_total_bytes=1024).resolved()
        self.assertEqual(config.asset_max_total_bytes, 1024)

    def test_cli_default_caps_the_asset_store(self):
        from inference_lab.web import server
        self.assertGreater(server.DEFAULT_ASSET_MAX_GB, 0)



class LostInterruptTests(EngineFixture, unittest.TestCase):
    """N2: an interrupt that does not answer must not leave the engine looking healthy."""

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


class FailedRestartTests(EngineFixture, unittest.TestCase):
    """N3: a failed restart after an out-of-memory error puts the supervisor in FAILED (spec story 34)."""

    def test_failed_oom_restart_fails_the_supervisor_and_the_next_job_recovers(self):
        fake = FakeComfyUI(behaviours=["oom", "complete"])
        launches = []

        def launcher(argv, *, cwd, log_path):
            launches.append(argv)
            if len(launches) == 2:  # the restart after the OOM cannot launch ComfyUI
                raise OSError("launch failed")
            return fake.launcher(argv, cwd=cwd, log_path=log_path)

        models_root = self.tmp / "models"
        self.profile = h3_profile(models_root)
        engines = []

        def factory(profile):
            engine, _ = self.make_engine(fake, launcher=launcher)
            engines.append(engine)
            return engine

        supervisor = ResidentSupervisor(factory, default_profile=self.profile)
        queue = AdmissionQueue(supervisor, context_size=64, max_queue=4,
                               media_validator=media_validator({CONFIG_ID: self.profile}, models_root=models_root,
                                                               asset_exists=self.assets.exists))
        self.addCleanup(queue.shutdown, stop_engine=True)
        client = LocalMediaClient(queue, self.assets)

        self.assertEqual(client.submit(t2v("n3-1")).wait(10).code, OUT_OF_MEMORY)
        self.assertEqual(client.submit(t2v("n3-2")).wait(10).code, ENGINE_START_FAILED)
        self.assertEqual(supervisor.state, EngineState.FAILED)

        third = client.submit(t2v("n3-3")).wait(10)
        self.assertIsInstance(third, MediaGenerationResult, third)
        self.assertEqual(supervisor.state, EngineState.READY)
        self.assertEqual(len(engines), 2)  # a fresh engine replaced the broken one


if __name__ == "__main__":
    unittest.main()
