"""Media cancel, deadlines, idempotency, shared request IDs and asset pins (#51).

Every test drives the real ``AdmissionQueue`` (directly or through
``LocalMediaClient``) with fake engines and an injected clock.  Waits are
bounded event waits, never sleeps that a slow machine could lose.
"""
import tempfile
import threading
import unittest

from media_client_behaviour import t2v_request
from test_media_http import StubResidentManager, start_server

from inference_lab.media import AssetStore, FakeMediaEngine, LocalMediaClient, media_validator
from inference_lab.media_contract import (
    CANCELLED, AssetRef, HttpMediaClient, JobStatus, MediaError, MediaGenerationRequest, MediaGenerationResult,
)
from inference_lab.serving import TEXT_PROFILE, ResidentSupervisor
from inference_lab.serving.admission import (
    INTERRUPT_HOOK, AdmissionQueue, AdmissionRejected, AdmissionStatus, DuplicateRequestId,
)
from inference_lab.v2_contracts import InferenceRequest

MEDIA = "fake-t2v"
WAIT = 5


class FakeClock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class InterruptibleEngine(FakeMediaEngine):
    """A non-cooperative engine: only ``interrupt()`` (or ``release``) ends a run.

    It deliberately ignores the cancel event while running, the way a ComfyUI
    prompt keeps the GPU busy until ``POST /interrupt``.
    """

    def __init__(self, profile, assets, harness):
        super().__init__(profile, assets)
        self.harness = harness

    def interrupt(self):
        self.harness.interrupts.append(self.harness.running_id)
        self.harness.interrupted.set()

    def run(self, request, cancel_event):
        harness = self.harness
        harness.running_id = request.request_id
        harness.entered.set()
        while not harness.release.is_set():
            if harness.interrupted.wait(0.01):
                harness.interrupted.clear()
                raise MediaError(CANCELLED, "interrupted", request_id=request.request_id)
        return super().run(request, cancel_event)


class TextEngine:
    def start(self): pass
    def ready(self): return True
    def stop(self): pass

    def generate(self, request, cancel_event):
        return f"answer:{request.request_id}"


def text(request_id, key=None, prompt="hello"):
    return InferenceRequest(request_id, prompt, "qwen", "resident", max_new_tokens=4, idempotency_key=key)


class LifecycleBase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.assets = AssetStore(tmp.name)
        self.clock = FakeClock()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.interrupted = threading.Event()
        self.interrupts = []
        self.running_id = None
        self.addCleanup(self.release.set)

    def factory(self, profile):
        if profile == TEXT_PROFILE:
            return TextEngine()
        return InterruptibleEngine(profile, self.assets, self)

    def make(self, **kwargs):
        kwargs.setdefault("media_validator", media_validator({MEDIA: MEDIA}))
        kwargs.setdefault("clock", self.clock)
        supervisor = ResidentSupervisor(self.factory)
        queue = AdmissionQueue(supervisor, context_size=64, max_queue=4, **kwargs)
        self.addCleanup(queue.shutdown, stop_engine=True, timeout=WAIT)
        return queue, LocalMediaClient(queue, self.assets)

    def start_running(self, client, request_id="running", **overrides):
        job = client.submit(t2v_request(request_id, **overrides))
        self.assertTrue(self.entered.wait(WAIT), "media job never started")
        self.assertEqual(job.status(), JobStatus.RUNNING)
        return job


class CancelTests(LifecycleBase):
    def test_cancel_queued_media_job_removes_it_without_running(self):
        queue, client = self.make()
        running = self.start_running(client)
        queued = client.submit(t2v_request("queued"))
        self.assertEqual(queue.queued, 1)

        self.assertTrue(queued.cancel())

        self.assertEqual(queued.status(), JobStatus.CANCELLED)
        self.assertEqual(queued.wait(0).code, "cancelled")
        self.assertEqual(queue.queued, 0)
        self.assertFalse(queued.cancel())
        self.assertEqual(self.interrupts, [])  # the running job was not disturbed
        self.release.set()
        self.assertIsInstance(running.wait(WAIT), MediaGenerationResult)

    def test_cancel_running_media_job_interrupts_engine_once(self):
        _, client = self.make()
        job = self.start_running(client)

        self.assertTrue(job.cancel())
        outcome = job.wait(WAIT)

        self.assertEqual(outcome.code, "cancelled")
        self.assertEqual(job.status(), JobStatus.CANCELLED)
        self.assertEqual(self.interrupts, ["running"])
        self.assertFalse(job.cancel())
        self.assertEqual(self.interrupts, ["running"])

    def test_engine_without_interrupt_hook_still_cancels_cooperatively(self):
        class Cooperative(FakeMediaEngine):
            def run(self, request, cancel_event):
                entered.set()
                if not cancel_event.wait(WAIT):
                    raise AssertionError("cancel event never set")
                raise MediaError(CANCELLED, "stopped", request_id=request.request_id)

        entered = threading.Event()
        self.assertFalse(hasattr(Cooperative, INTERRUPT_HOOK))
        supervisor = ResidentSupervisor(lambda profile: Cooperative(profile, self.assets))
        queue = AdmissionQueue(supervisor, context_size=64, media_validator=lambda r: r.config_id)
        self.addCleanup(queue.shutdown, stop_engine=True, timeout=WAIT)
        job = LocalMediaClient(queue, self.assets).submit(t2v_request("coop"))
        self.assertTrue(entered.wait(WAIT))
        self.assertTrue(job.cancel())
        self.assertEqual(job.wait(WAIT).code, "cancelled")

    def test_failing_interrupt_hook_does_not_block_cancel(self):
        class Broken(InterruptibleEngine):
            def interrupt(self):
                super().interrupt()
                raise OSError("connection refused")

        supervisor = ResidentSupervisor(lambda profile: Broken(profile, self.assets, self))
        queue = AdmissionQueue(supervisor, context_size=64, media_validator=lambda r: r.config_id)
        self.addCleanup(queue.shutdown, stop_engine=True, timeout=WAIT)
        job = self.start_running(LocalMediaClient(queue, self.assets))
        self.assertTrue(job.cancel())
        self.assertEqual(job.wait(WAIT).code, "cancelled")

    def test_text_cancel_never_calls_interrupt(self):
        interrupts = []

        class TextWithInterrupt(TextEngine):
            def interrupt(self):
                interrupts.append("text")

            def generate(self, request, cancel_event):
                entered.set()
                cancel_event.wait(WAIT)
                return "stopped"

        entered = threading.Event()
        queue = AdmissionQueue(ResidentSupervisor(lambda: TextWithInterrupt()), context_size=64)
        self.addCleanup(queue.shutdown, timeout=WAIT)
        handle = queue.submit(text("t"))
        self.assertTrue(entered.wait(WAIT))
        self.assertTrue(handle.cancel())
        self.assertEqual(handle.result(WAIT).status, AdmissionStatus.CANCELLED)
        self.assertEqual(interrupts, [])


class DeadlineTests(LifecycleBase):
    def test_running_media_deadline_interrupts_and_ends_deadline_exceeded(self):
        queue, client = self.make()
        job = self.start_running(client, deadline_seconds=10)
        self.clock.advance(9)
        self.assertEqual(queue.check_deadlines(), 0)
        self.assertEqual(job.status(), JobStatus.RUNNING)

        self.clock.advance(2)
        self.assertEqual(queue.check_deadlines(), 1)
        outcome = job.wait(WAIT)

        self.assertEqual(outcome.code, "deadline_exceeded")
        self.assertEqual(job.status(), JobStatus.DEADLINE_EXCEEDED)
        self.assertEqual(self.interrupts, ["running"])
        self.assertEqual(queue.check_deadlines(), 0)

    def test_queued_media_deadline_ends_job_and_leaves_running_job_alone(self):
        queue, client = self.make()
        running = self.start_running(client, deadline_seconds=3600)
        queued = client.submit(t2v_request("queued", deadline_seconds=10))
        self.clock.advance(11)

        self.assertEqual(queue.check_deadlines(), 1)

        self.assertEqual(queued.status(), JobStatus.DEADLINE_EXCEEDED)
        self.assertEqual(queued.wait(0).code, "deadline_exceeded")
        self.assertEqual(queue.queued, 0)
        self.assertEqual(running.status(), JobStatus.RUNNING)
        self.assertEqual(self.interrupts, [])
        self.release.set()
        self.assertIsInstance(running.wait(WAIT), MediaGenerationResult)

    def test_watcher_expires_running_job_without_manual_check(self):
        _, client = self.make(deadline_poll_seconds=0.01)
        job = self.start_running(client, deadline_seconds=5)
        self.clock.advance(6)
        self.assertEqual(job.wait(WAIT).code, "deadline_exceeded")
        self.assertEqual(self.interrupts, ["running"])

    def test_media_default_deadline_comes_from_request(self):
        queue, client = self.make()
        self.start_running(client, deadline_seconds=3600)
        # Submitted on the queue directly, without deadline/timeout arguments.
        handle = queue.submit(t2v_request("default", deadline_seconds=30))
        self.clock.advance(29)
        self.assertEqual(queue.check_deadlines(), 0)
        self.assertEqual(handle.status, AdmissionStatus.QUEUED)
        self.clock.advance(2)
        self.assertEqual(queue.check_deadlines(), 1)
        self.assertEqual(handle.result(0).status, AdmissionStatus.DEADLINE_EXCEEDED)

    def test_explicit_timeout_overrides_request_deadline(self):
        queue, client = self.make()
        self.start_running(client, deadline_seconds=3600)
        handle = queue.submit(t2v_request("override", deadline_seconds=3600), timeout=5)
        self.clock.advance(6)
        self.assertEqual(queue.check_deadlines(), 1)
        self.assertEqual(handle.result(0).status, AdmissionStatus.DEADLINE_EXCEEDED)


class IdempotencyTests(LifecycleBase):
    def test_same_key_same_payload_returns_same_job_before_and_after_terminal(self):
        queue, client = self.make()
        first = self.start_running(client, "idem", idempotency_key="k1")
        again = client.submit(t2v_request("idem", idempotency_key="k1"))
        self.assertEqual(again.request_id, first.request_id)
        self.assertEqual(again.status(), JobStatus.RUNNING)
        self.assertEqual(queue.queued, 0)

        self.release.set()
        outcome = first.wait(WAIT)
        self.assertIsInstance(outcome, MediaGenerationResult)
        after = client.submit(t2v_request("idem", idempotency_key="k1"))
        self.assertEqual(after.status(), JobStatus.COMPLETED)
        self.assertEqual(after.wait(0), outcome)

    def test_same_key_different_payload_is_conflict_even_after_terminal(self):
        _, client = self.make()
        self.release.set()
        client.submit(t2v_request("idem", idempotency_key="k1")).wait(WAIT)
        for changed in (t2v_request("idem", idempotency_key="k1", seed=8),
                        t2v_request("other-id", idempotency_key="k1")):
            with self.assertRaises(MediaError) as raised:
                client.submit(changed)
            self.assertEqual((raised.exception.code, raised.exception.retryable), ("idempotency_conflict", False))

    def test_text_and_media_share_key_namespace_both_ways(self):
        queue, client = self.make()
        self.release.set()
        queue.submit(text("t1", key="shared-a")).result(WAIT)
        with self.assertRaises(MediaError) as raised:
            client.submit(t2v_request("m1", idempotency_key="shared-a"))
        self.assertEqual(raised.exception.code, "idempotency_conflict")

        client.submit(t2v_request("m2", idempotency_key="shared-b")).wait(WAIT)
        with self.assertRaises(AdmissionRejected) as raised:
            queue.submit(text("t2", key="shared-b"))
        self.assertEqual(raised.exception.code, "idempotency_conflict")
        self.assertIsNone(queue.get("m1"))
        self.assertIsNone(queue.get("t2"))


class SharedRequestIdTests(LifecycleBase):
    def test_duplicate_media_request_id_without_key_is_rejected(self):
        queue, client = self.make()
        original = self.start_running(client, "dup")
        with self.assertRaises(MediaError) as raised:
            client.submit(t2v_request("dup", seed=99))
        self.assertEqual((raised.exception.code, raised.exception.envelope.request_id),
                         ("idempotency_conflict", "dup"))
        self.assertEqual(queue.queued, 0)
        self.assertEqual(queue.get("dup").request.seed, 7)  # the original job is not overwritten
        self.assertEqual(original.status(), JobStatus.RUNNING)

    def test_duplicate_request_id_rejected_after_terminal(self):
        _, client = self.make()
        self.release.set()
        client.submit(t2v_request("done")).wait(WAIT)
        with self.assertRaises(MediaError) as raised:
            client.submit(t2v_request("done"))
        self.assertEqual(raised.exception.code, "idempotency_conflict")

    def test_text_and_media_request_ids_never_collide(self):
        queue, client = self.make()
        self.release.set()
        queue.submit(text("shared-id")).result(WAIT)
        with self.assertRaises(MediaError) as raised:
            client.submit(t2v_request("shared-id"))
        self.assertEqual(raised.exception.code, "idempotency_conflict")

        client.submit(t2v_request("media-id")).wait(WAIT)
        with self.assertRaises(DuplicateRequestId) as raised:
            queue.submit(text("media-id"))
        self.assertEqual(raised.exception.code, "idempotency_conflict")

        self.assertIsInstance(queue.get("shared-id").request, InferenceRequest)
        self.assertIsInstance(queue.get("media-id").request, MediaGenerationRequest)
        self.assertIsNone(client.get("shared-id"))
        self.assertEqual(client.get("media-id").status(), JobStatus.COMPLETED)

    def test_duplicate_text_request_id_without_key_is_rejected(self):
        queue, _ = self.make()
        first = queue.submit(text("t"))
        self.assertEqual(first.result(WAIT).value, "answer:t")
        with self.assertRaises(DuplicateRequestId):
            queue.submit(text("t", prompt="different"))
        self.assertEqual(queue.get("t").result(0).value, "answer:t")

    def test_idempotent_retry_with_same_request_id_is_not_a_duplicate(self):
        queue, _ = self.make()
        first = queue.submit(text("t", key="k"))
        self.assertEqual(queue.submit(text("t", key="k")).run_id, first.run_id)

    def test_http_route_maps_duplicate_request_id_to_conflict(self):
        _, local = self.make()
        server = start_server(self, local, StubResidentManager())
        client = HttpMediaClient(f"http://127.0.0.1:{server.server_port}")
        self.release.set()
        client.submit(t2v_request("http-dup")).wait(WAIT)
        with self.assertRaises(MediaError) as raised:
            client.submit(t2v_request("http-dup"))
        self.assertEqual((raised.exception.code, raised.exception.retryable), ("idempotency_conflict", False))


class AssetPinTests(LifecycleBase):
    def flf(self, request_id, first, last, **overrides):
        return t2v_request(request_id, kind="flf", first_image=first, last_image=last, **overrides)

    def images(self):
        first = self.assets.put(b"\x89PNG\r\n\x1a\nfirst", "image/png")
        last = self.assets.put(b"\x89PNG\r\n\x1a\nlast", "image/png")
        return first, last

    def assert_pinned(self, refs, pinned):
        for ref in refs:
            self.assertEqual(self.assets.is_pinned(ref.asset_id), pinned, ref)

    def test_inputs_pinned_while_running_and_released_on_completion(self):
        _, client = self.make()
        refs = self.images()
        job = self.start_running(client, kind="flf", first_image=refs[0], last_image=refs[1])
        self.assert_pinned(refs, True)
        self.release.set()
        self.assertIsInstance(job.wait(WAIT), MediaGenerationResult)
        self.assert_pinned(refs, False)

    def test_queued_inputs_pinned_and_released_on_cancel(self):
        _, client = self.make()
        self.start_running(client)
        refs = self.images()
        queued = client.submit(self.flf("queued", *refs))
        self.assert_pinned(refs, True)
        queued.cancel()
        self.assert_pinned(refs, False)

    def test_released_on_running_cancel_deadline_and_failure(self):
        queue, client = self.make()
        refs = self.images()
        running = self.start_running(client, "a", kind="flf", first_image=refs[0], last_image=refs[1])
        running.cancel()
        self.assertEqual(running.wait(WAIT).code, "cancelled")
        self.assert_pinned(refs, False)

        self.entered.clear()
        blocker = self.start_running(client, "b", deadline_seconds=3600)
        queued = client.submit(self.flf("c", *refs, deadline_seconds=10))
        self.assert_pinned(refs, True)
        self.clock.advance(11)
        queue.check_deadlines()
        self.assertEqual(queued.status(), JobStatus.DEADLINE_EXCEEDED)
        self.assert_pinned(refs, False)
        blocker.cancel()
        blocker.wait(WAIT)

    def test_released_on_engine_failure(self):
        def broken(engine, request, cancel_event):
            raise RuntimeError("boom")

        _, client = self.make(media_runner=broken)
        refs = self.images()
        self.assertEqual(client.submit(self.flf("f", *refs)).wait(WAIT).code, "engine_error")
        self.assert_pinned(refs, False)

    def test_shared_input_stays_pinned_until_last_job_is_terminal(self):
        _, client = self.make()
        refs = self.images()
        first = self.start_running(client, "one", kind="flf", first_image=refs[0], last_image=refs[1])
        second = client.submit(self.flf("two", *refs))
        second.cancel()
        self.assert_pinned(refs, True)  # still referenced by the running job
        first.cancel()
        first.wait(WAIT)
        self.assert_pinned(refs, False)

    def test_rejected_submissions_do_not_leak_pins(self):
        _, client = self.make()
        refs = self.images()
        job = self.start_running(client, "one", kind="flf", first_image=refs[0], last_image=refs[1])
        with self.assertRaises(MediaError):
            client.submit(self.flf("one", *refs, seed=1))  # duplicate request_id
        job.cancel()
        job.wait(WAIT)
        self.assert_pinned(refs, False)

    def test_missing_input_asset_is_rejected_by_pin(self):
        queue, client = self.make()
        missing = AssetRef("sha256:" + "0" * 64, "image/png")
        present = self.images()[0]
        with self.assertRaises(MediaError) as raised:
            client.submit(self.flf("missing", present, missing))
        self.assertEqual(raised.exception.code, "asset_not_found")
        self.assertIsNone(queue.get("missing"))
        self.assert_pinned([present], False)

    def test_queue_bound_to_one_asset_store(self):
        queue, _ = self.make()
        with tempfile.TemporaryDirectory() as other:
            with self.assertRaises(ValueError):
                LocalMediaClient(queue, AssetStore(other))
        LocalMediaClient(queue, self.assets)  # the same store again is fine


if __name__ == "__main__":
    unittest.main()
