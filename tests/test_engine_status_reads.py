"""Supervisor status reads: never blocked by an engine start, state and profile read together (no GPU)."""
import tempfile
import threading
import unittest

from inference_lab.serving import EngineState, ResidentSupervisor
from inference_lab.web.jobs import ResidentDemoManager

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


class StatusReadTests(unittest.TestCase):
    """``status`` gives state and profile from one read: a starting engine's profile is never reported ready."""

    def setUp(self):
        SlowStartEngine.started, SlowStartEngine.release = threading.Event(), threading.Event()
        self.addCleanup(SlowStartEngine.release.set)

    def test_status_during_a_switch_reports_no_ready_profile(self):
        supervisor = ResidentSupervisor(lambda profile: SlowStartEngine())
        SlowStartEngine.release.set()
        supervisor.ensure("p1")
        self.assertEqual(supervisor.status, (EngineState.READY, "p1"))
        SlowStartEngine.started.clear(); SlowStartEngine.release.clear()
        switch = threading.Thread(target=supervisor.ensure, args=("p2",), daemon=True)
        switch.start()
        self.assertTrue(SlowStartEngine.started.wait(5))
        self.assertEqual(returns_within(self, lambda: supervisor.status), (EngineState.STARTING, None))
        self.assertIsNone(supervisor.current_profile)
        SlowStartEngine.release.set()
        switch.join(5)
        self.assertEqual(supervisor.status, (EngineState.READY, "p2"))

    def test_info_engine_state_and_profile_come_from_one_status_read(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        manager = ResidentDemoManager("u", "u", temp.name, TEXT_CONFIG, engine_factory=SlowStartEngine,
                                      verify_async=False, source_commit="b" * 40)
        self.addCleanup(manager.shutdown)

        class Snapshot:  # status says READY/text; the separate views disagree on purpose
            status = (EngineState.READY, "text")
            state = EngineState.STARTING
            current_profile = None
            switch_count = 0
            events = ()

        manager.supervisor = Snapshot()
        engine = manager.engine_info()
        self.assertEqual((engine["state"], engine["profile"]), ("ready", "text"))


if __name__ == "__main__":
    unittest.main()
