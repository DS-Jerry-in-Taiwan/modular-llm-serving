"""Engine switch between text and media jobs in one FIFO, plus idle release (#48).

Fake engines only.  Time is an injected fake clock; the worker's idle check is
driven either synchronously through ``release_if_idle`` or by the worker
re-reading the fake clock every few milliseconds (``idle_poll_seconds``).
"""
import tempfile
import threading
import unittest

from inference_lab.serving import TEXT_PROFILE, EngineState, ResidentSupervisor
from inference_lab.serving.admission import AdmissionQueue, AdmissionStatus
from inference_lab.serving.supervisor import EngineEvent
from inference_lab.media_contract import MediaGenerationRequest
from inference_lab.v2_contracts import InferenceRequest
from inference_lab.web.jobs import ResidentDemoManager

H3 = "h3"
LTX = "ltx"
WAIT = 5  # generous upper bound for a signal that should arrive at once


TEXT_MANAGER_CONFIG = {"model": {"filename": "q.gguf"},
                       "runtime": {"revision": "a" * 40, "context_size": 128, "gpu_layers": 0, "threads": 1, "parallel": 1}}


class FakeClock:
    def __init__(self, now=1000.0):
        self._now = now
        self._lock = threading.Lock()

    def __call__(self):
        with self._lock:
            return self._now

    def advance(self, seconds):
        with self._lock:
            self._now += seconds


class LoggedEngine:
    """Fake engine for any profile; every lifecycle step and run is logged."""

    def __init__(self, profile, log, gates):
        self.profile, self.log, self.gates = profile, log, gates
        self.running = False
        self.stopped = threading.Event()

    def start(self):
        self.log.append(("start", self.profile))

    def ready(self):
        return True

    def stop(self):
        if self.running:
            self.log.append(("STOP-WHILE-RUNNING", self.profile))
        self.log.append(("stop", self.profile))
        self.stopped.set()

    def _run(self, request_id):
        self.running = True
        self.log.append(("run", request_id))
        gate = self.gates.get(request_id)
        if gate is not None:
            entered, release = gate
            entered.set()
            release.wait(WAIT)
        self.log.append(("done", request_id))
        self.running = False
        return f"{self.profile}:{request_id}"

    def generate(self, request, cancel_event):
        return self._run(request.request_id)

    def run(self, request, cancel_event):
        return self._run(request.request_id)


def text(request_id):
    return InferenceRequest(request_id, "hello", "qwen", "resident", max_new_tokens=4)


def media(request_id, config_id=H3):
    return MediaGenerationRequest(
        request_id=request_id, kind="t2v", config_id=config_id, prompt="a calm lake",
        width=832, height=480, frames=21, seed=1,
    )


class EngineSwitchAndIdleTests(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.gates = {}
        self.engines = []
        self.clock = FakeClock()

    def factory(self, profile):
        engine = LoggedEngine(profile, self.log, self.gates)
        self.engines.append(engine)
        return engine

    def gate(self, request_id):
        entered, release = threading.Event(), threading.Event()
        self.gates[request_id] = (entered, release)
        self.addCleanup(release.set)
        return entered, release

    def make(self, **kwargs):
        supervisor = ResidentSupervisor(self.factory, clock=self.clock)
        queue = AdmissionQueue(
            supervisor, context_size=64, max_queue=8, clock=self.clock,
            media_validator=lambda request: request.config_id, **kwargs,
        )
        self.addCleanup(queue.shutdown, stop_engine=True)
        return queue, supervisor

    def assert_completed(self, *handles):
        for handle in handles:
            self.assertEqual(handle.result(WAIT).status, AdmissionStatus.COMPLETED, handle.request_id)

    def assert_never_stopped_while_running(self):
        self.assertNotIn("STOP-WHILE-RUNNING", [event for event, _ in self.log])

    def test_text_media_text_is_exactly_two_switches(self):
        queue, supervisor = self.make()
        self.assert_completed(queue.submit(text("t1")), queue.submit(media("m1")), queue.submit(text("t2")))

        self.assertEqual(supervisor.switch_count, 2)
        switches = [(e.from_profile, e.profile) for e in supervisor.events if e.kind == "switch"]
        self.assertEqual(switches, [(TEXT_PROFILE, H3), (H3, TEXT_PROFILE)])
        self.assertEqual(supervisor.current_profile, TEXT_PROFILE)
        self.assertEqual(self.log, [
            ("start", TEXT_PROFILE), ("run", "t1"), ("done", "t1"), ("stop", TEXT_PROFILE),
            ("start", H3), ("run", "m1"), ("done", "m1"), ("stop", H3),
            ("start", TEXT_PROFILE), ("run", "t2"), ("done", "t2"),
        ])

    def test_switch_event_records_duration_on_the_supervisor_clock(self):
        queue, supervisor = self.make()
        self.assert_completed(queue.submit(text("t1")), queue.submit(media("m1")))
        switch = [e for e in supervisor.events if e.kind == "switch"][0]
        self.assertIsInstance(switch, EngineEvent)
        self.assertEqual(switch.at - switch.started_at, 0.0)  # fake clock did not move
        stops = [e for e in supervisor.events if e.kind == "stop"]
        self.assertEqual([(e.profile, e.reason) for e in stops], [(TEXT_PROFILE, "switch")])

    def test_consecutive_same_profile_media_jobs_do_not_restart(self):
        queue, supervisor = self.make()
        self.assert_completed(*[queue.submit(media(f"m{i}")) for i in range(3)])

        self.assertEqual(supervisor.switch_count, 0)
        self.assertEqual(len(self.engines), 1)
        self.assertEqual([e for e in self.log if e[0] in {"start", "stop"}], [("start", H3)])

    def test_different_media_profile_is_a_switch(self):
        queue, supervisor = self.make()
        self.assert_completed(queue.submit(media("a", H3)), queue.submit(media("b", LTX)))
        self.assertEqual(supervisor.switch_count, 1)

    def test_switch_never_happens_while_a_job_is_running(self):
        queue, supervisor = self.make()
        entered, release = self.gate("t1")
        first = queue.submit(text("t1"))
        self.assertTrue(entered.wait(WAIT))  # t1 is running on the text engine

        second = queue.submit(media("m1"))  # needs another profile, submitted mid-run
        self.assertEqual(first.status, AdmissionStatus.RUNNING)
        self.assertEqual(second.status, AdmissionStatus.QUEUED)
        self.assertEqual(supervisor.switch_count, 0)
        self.assertEqual(supervisor.current_profile, TEXT_PROFILE)
        self.assertFalse(self.engines[0].stopped.is_set())

        release.set()
        self.assert_completed(first, second)
        self.assertEqual(supervisor.switch_count, 1)
        self.assert_never_stopped_while_running()
        # The text engine stopped only after t1 finished; h3 started after that.
        self.assertLess(self.log.index(("done", "t1")), self.log.index(("stop", TEXT_PROFILE)))
        self.assertLess(self.log.index(("stop", TEXT_PROFILE)), self.log.index(("start", H3)))

    def test_idle_release_after_600_seconds_and_restart_on_next_job(self):
        queue, supervisor = self.make()
        self.assertEqual(queue.idle_seconds, 600)
        self.assert_completed(queue.submit(media("m1")))
        self.assertEqual(supervisor.state, EngineState.READY)

        self.clock.advance(599.9)
        self.assertFalse(queue.release_if_idle())
        self.assertEqual(supervisor.state, EngineState.READY)

        self.clock.advance(0.1)
        self.assertTrue(queue.release_if_idle())
        self.assertEqual(supervisor.state, EngineState.STOPPED)
        self.assertIsNone(supervisor.current_profile)
        self.assertFalse(queue.release_if_idle())  # nothing left to release
        stops = [(e.profile, e.reason) for e in supervisor.events if e.kind == "stop"]
        self.assertEqual(stops, [(H3, "idle")])

        self.assert_completed(queue.submit(media("m2")))
        self.assertEqual(supervisor.state, EngineState.READY)
        self.assertEqual(supervisor.current_profile, H3)
        self.assertEqual(supervisor.switch_count, 0)  # a start after idle is not a switch
        self.assertEqual([e for e in self.log if e[0] in {"start", "stop"}],
                         [("start", H3), ("stop", H3), ("start", H3)])

    def test_idle_timer_counts_from_the_last_job_end(self):
        queue, supervisor = self.make()
        self.assert_completed(queue.submit(text("t1")))
        self.clock.advance(500)
        self.assert_completed(queue.submit(text("t2")))
        self.clock.advance(500)  # 1000 s since t1, but only 500 s since t2 ended
        self.assertFalse(queue.release_if_idle())
        self.clock.advance(100)
        self.assertTrue(queue.release_if_idle())

    def test_no_idle_release_while_a_job_runs_or_waits(self):
        queue, supervisor = self.make()
        entered, release = self.gate("t1")
        first = queue.submit(text("t1"))
        self.assertTrue(entered.wait(WAIT))
        waiting = queue.submit(text("t2"))
        self.clock.advance(10_000)
        self.assertFalse(queue.release_if_idle())
        self.assertEqual(supervisor.state, EngineState.READY)
        release.set()
        self.assert_completed(first, waiting)
        self.assert_never_stopped_while_running()

    def test_worker_releases_idle_engine_from_the_injected_clock(self):
        queue, supervisor = self.make(idle_seconds=600, idle_poll_seconds=0.005)
        self.assert_completed(queue.submit(media("m1")))
        engine = self.engines[0]
        self.clock.advance(599)
        self.assertFalse(engine.stopped.wait(0.05))  # worker polled several times, not due yet
        self.clock.advance(1)
        self.assertTrue(engine.stopped.wait(WAIT))  # the worker itself released it
        self.assertEqual([(e.profile, e.reason) for e in supervisor.events if e.kind == "stop"], [(H3, "idle")])

        self.assert_completed(queue.submit(text("t1")))
        self.assertEqual(supervisor.current_profile, TEXT_PROFILE)
        self.assertEqual(supervisor.switch_count, 0)

    def test_idle_release_can_be_disabled(self):
        queue, supervisor = self.make(idle_seconds=None)
        self.assert_completed(queue.submit(text("t1")))
        self.clock.advance(1_000_000)
        self.assertFalse(queue.release_if_idle())
        self.assertEqual(supervisor.state, EngineState.READY)

    def test_invalid_idle_settings_are_rejected(self):
        supervisor = ResidentSupervisor(self.factory)
        for kwargs in ({"idle_seconds": 0}, {"idle_seconds": -1}, {"idle_seconds": True},
                       {"idle_seconds": float("inf")}, {"idle_poll_seconds": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AdmissionQueue(supervisor, context_size=64, **kwargs)


class SupervisorSwitchCounterTests(unittest.TestCase):
    def test_counts_only_replacements_of_a_resident_engine(self):
        clock = FakeClock(0.0)
        log = []
        supervisor = ResidentSupervisor(lambda p: LoggedEngine(p, log, {}), clock=clock)
        supervisor.ensure("text"); supervisor.ensure("text")
        self.assertEqual(supervisor.switch_count, 0)
        supervisor.ensure("h3")
        self.assertEqual(supervisor.switch_count, 1)
        supervisor.stop()
        supervisor.ensure("text")  # nothing resident: a start, not a switch
        self.assertEqual(supervisor.switch_count, 1)
        self.assertEqual([(e.kind, e.profile) for e in supervisor.events], [
            ("start", "text"), ("stop", "text"), ("start", "h3"), ("switch", "h3"),
            ("stop", "h3"), ("start", "text"),
        ])


class TextOnlyIdleTests(unittest.TestCase):
    def test_text_only_manager_keeps_its_engine_resident(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        manager = ResidentDemoManager("u", "u", temp.name, TEXT_MANAGER_CONFIG, engine_factory=LoggedEngine,
                                      verify_async=False, source_commit="b" * 40)
        self.addCleanup(manager.shutdown)
        self.assertIsNone(manager.queue.idle_seconds)


if __name__ == "__main__":
    unittest.main()
