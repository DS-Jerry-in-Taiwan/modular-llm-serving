"""Media requests through the real AdmissionQueue; text stays as before."""
import tempfile
import threading
import unittest

from media_client_behaviour import t2v_request

from inference_lab.media import AssetStore, FakeMediaEngine, LocalMediaClient, media_validator
from inference_lab.media_contract import JobStatus, MediaError, MediaGenerationResult
from inference_lab.serving import TEXT_PROFILE, ResidentSupervisor
from inference_lab.serving.admission import AdmissionQueue, AdmissionRejected, AdmissionStatus
from inference_lab.v2_contracts import InferenceRequest

MEDIA = "fake-t2v"


def returns_within(test, fn, seconds=1.0):
    out = {}
    worker = threading.Thread(target=lambda: out.setdefault("value", fn()), daemon=True)
    worker.start()
    worker.join(seconds)
    test.assertFalse(worker.is_alive(), f"call still blocked after {seconds} s")
    return out.get("value")


class TextEngine:
    def __init__(self, log, gate=None):
        self.log, self.gate = log, gate

    def start(self): self.log.append(("start", TEXT_PROFILE))
    def ready(self): return True
    def stop(self): self.log.append(("stop", TEXT_PROFILE))

    def generate(self, request, cancel_event):
        if self.gate is not None:
            self.gate.wait(5)
        return f"answer:{request.request_id}"


def text(request_id, key=None, prompt="hello"):
    return InferenceRequest(request_id, prompt, "qwen", "resident", max_new_tokens=4, idempotency_key=key)


class MediaAdmissionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.assets = AssetStore(tmp.name)
        self.log = []
        self.gate = threading.Event()
        self.gate.set()

    def factory(self, profile):
        self.log.append(("create", profile))
        if profile == TEXT_PROFILE:
            return TextEngine(self.log, self.gate)
        log = self.log

        class LoggedMediaEngine(FakeMediaEngine):
            def stop(self):
                log.append(("stop", profile)); super().stop()

        return LoggedMediaEngine(profile, self.assets)

    def make(self, **kwargs):
        kwargs.setdefault("media_validator", media_validator({MEDIA: MEDIA}))
        supervisor = ResidentSupervisor(self.factory)
        queue = AdmissionQueue(supervisor, context_size=64, max_queue=4, **kwargs)
        self.addCleanup(queue.shutdown, stop_engine=True)
        return queue, supervisor, LocalMediaClient(queue, self.assets)

    def test_text_media_text_share_one_queue_and_switch_engines_between_jobs(self):
        queue, supervisor, client = self.make()
        self.gate.clear()
        first = queue.submit(text("text-1"))
        media = client.submit(t2v_request("media-1"))
        last = queue.submit(text("text-2"))
        self.assertEqual(media.status(), JobStatus.QUEUED)  # FIFO behind the running text job
        self.assertIs(queue.get("media-1").request.__class__.__name__, "MediaGenerationRequest")
        self.assertEqual(queue.get("media-1").profile, MEDIA)
        self.gate.set()

        self.assertEqual(first.result(5).value, "answer:text-1")
        outcome = media.wait(5)
        self.assertIsInstance(outcome, MediaGenerationResult)
        self.assertTrue(self.assets.exists(outcome.output.asset_id))
        self.assertEqual(last.result(5).value, "answer:text-2")
        self.assertEqual(self.log, [
            ("create", TEXT_PROFILE), ("start", TEXT_PROFILE), ("stop", TEXT_PROFILE),
            ("create", MEDIA), ("stop", MEDIA), ("create", TEXT_PROFILE), ("start", TEXT_PROFILE),
        ])
        self.assertEqual(supervisor.current_profile, TEXT_PROFILE)

    def test_same_profile_reuses_resident_engine(self):
        _, _, client = self.make()
        for index in range(3):
            self.assertIsInstance(client.submit(t2v_request(f"m{index}")).wait(5), MediaGenerationResult)
        self.assertEqual(self.log, [("create", MEDIA)])

    def test_media_without_validator_is_unknown_config(self):
        queue, supervisor, client = self.make(media_validator=None)
        with self.assertRaises(AdmissionRejected) as raised:
            queue.submit(t2v_request("m"))
        self.assertEqual(raised.exception.code, "unknown_config")
        with self.assertRaises(MediaError) as raised:
            client.submit(t2v_request("m"))
        self.assertEqual(raised.exception.code, "unknown_config")
        self.assertIsNone(queue.get("m"))
        self.assertEqual(supervisor.state.value, "stopped")

    def test_media_skips_token_budget_and_rejects_prompt_tokens(self):
        queue, _, _ = self.make()
        long_prompt = t2v_request("long", prompt="x" * 4000)  # far beyond context_size=64 tokens
        self.assertEqual(queue.submit(long_prompt).result(5).status, AdmissionStatus.COMPLETED)
        with self.assertRaises(ValueError):
            queue.submit(t2v_request("tokens"), prompt_tokens=1)

    def test_text_and_media_share_idempotency_namespace(self):
        queue, _, client = self.make()
        queue.submit(text("t", key="shared")).result(5)
        with self.assertRaises(MediaError) as raised:
            client.submit(t2v_request("m", idempotency_key="shared"))
        self.assertEqual(raised.exception.code, "idempotency_conflict")

    def test_media_queue_full(self):
        queue, _, client = self.make()
        self.gate.clear()
        self.addCleanup(self.gate.set)
        busy = queue.submit(text("busy"))
        while busy.status is AdmissionStatus.QUEUED:
            threading.Event().wait(0.001)
        for index in range(4):
            client.submit(t2v_request(f"wait-{index}"))
        with self.assertRaises(MediaError) as raised:
            client.submit(t2v_request("overflow"))
        self.assertEqual((raised.exception.code, raised.exception.retryable), ("queue_full", True))

    def test_engine_failure_is_bounded_engine_error(self):
        def broken(engine, request, cancel_event):
            raise RuntimeError("CUDA error at /home/secret/path.cu:42")

        _, _, client = self.make(media_runner=broken)
        outcome = client.submit(t2v_request("broken")).wait(5)
        self.assertEqual(outcome.code, "engine_error")
        self.assertNotIn("secret", outcome.message)

    def test_cancel_queued_media_job(self):
        queue, _, client = self.make()
        self.gate.clear()
        self.addCleanup(self.gate.set)
        queue.submit(text("busy"))
        job = client.submit(t2v_request("doomed"))
        self.assertTrue(job.cancel())
        self.assertEqual(job.status(), JobStatus.CANCELLED)
        self.assertEqual(job.wait(1).code, "cancelled")

    def test_wait_timeout_returns_envelope(self):
        queue, _, client = self.make()
        self.gate.clear()
        self.addCleanup(self.gate.set)
        queue.submit(text("busy"))
        outcome = client.submit(t2v_request("slow")).wait(0.01)
        self.assertEqual((outcome.code, outcome.retryable), ("wait_timeout", True))

    def test_get_ignores_text_jobs(self):
        queue, _, client = self.make()
        queue.submit(text("text-only")).result(5)
        self.assertIsNone(client.get("text-only"))


class TextUnchangedTests(unittest.TestCase):
    """Text admission with a legacy zero-argument factory behaves as before."""

    def test_text_round_trip_budget_and_idempotency(self):
        log = []
        engine = TextEngine(log)
        supervisor = ResidentSupervisor(lambda: engine)
        queue = AdmissionQueue(supervisor, context_size=16, max_queue=2)
        self.addCleanup(queue.shutdown, stop_engine=True)

        with self.assertRaises(AdmissionRejected) as raised:
            queue.submit(text("too-big"), prompt_tokens=13)
        self.assertEqual(raised.exception.code, "context_budget_exceeded")
        handle = queue.submit(text("ok", key="k"))
        self.assertEqual(handle.result(5).value, "answer:ok")
        again = queue.submit(text("ok", key="k"))
        self.assertEqual((again.run_id, again.result(5).value), (handle.run_id, "answer:ok"))
        with self.assertRaises(AdmissionRejected) as raised:
            queue.submit(text("ok", key="k", prompt="different"))
        self.assertEqual(raised.exception.code, "idempotency_conflict")
        self.assertEqual(handle.profile, TEXT_PROFILE)
        self.assertEqual(log, [("start", TEXT_PROFILE)])


class SubmitDuringMediaValidationTests(unittest.TestCase):
    """Media validation runs outside the queue lock; identity is checked again before queueing."""

    def make(self, expected_validations):
        self.entered = threading.Semaphore(0)
        self.release = threading.Event()
        self.addCleanup(self.release.set)

        def gated_validator(request):  # stands in for a model hash
            self.entered.release()
            self.release.wait(10)
            return request.config_id

        engine = TextEngine([])
        queue = AdmissionQueue(ResidentSupervisor(lambda profile: engine), context_size=64, max_queue=8,
                               media_validator=gated_validator, idle_seconds=None)
        self.addCleanup(queue.shutdown)
        self.expected_validations = expected_validations
        return queue

    def submit_in_thread(self, queue, request):
        outcome = {}

        def run():
            try:
                outcome["handle"] = queue.submit(request)
            except Exception as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread, outcome

    def wait_until_validating(self):
        for _ in range(self.expected_validations):
            self.assertTrue(self.entered.acquire(timeout=5), "submit never reached media validation")

    def test_request_id_taken_during_validation_rejects_the_validated_request(self):
        queue = self.make(expected_validations=1)
        thread, outcome = self.submit_in_thread(queue, t2v_request("shared-id"))
        self.wait_until_validating()
        queue.submit(text("shared-id"))  # text admission has no slow validation and takes the ID first
        self.release.set()
        thread.join(5)
        self.assertIsInstance(outcome.get("error"), AdmissionRejected, outcome)
        self.assertEqual(outcome["error"].code, "idempotency_conflict")
        self.assertIsInstance(queue.get("shared-id").request, InferenceRequest)

    def test_concurrent_idempotent_retries_during_validation_make_one_job(self):
        queue = self.make(expected_validations=2)
        first = self.submit_in_thread(queue, t2v_request("m1", idempotency_key="k1"))
        again = self.submit_in_thread(queue, t2v_request("m1", idempotency_key="k1"))
        self.wait_until_validating()  # both submits are past the first identity check
        self.release.set()
        for thread, _ in (first, again):
            thread.join(5)
        outcomes = [first[1], again[1]]
        self.assertTrue(all("handle" in o for o in outcomes), outcomes)
        self.assertEqual({o["handle"].request_id for o in outcomes}, {"m1"})
        self.assertIs(outcomes[0]["handle"]._job, outcomes[1]["handle"]._job)

    def test_queue_closed_during_validation_rejects_the_request(self):
        queue = self.make(expected_validations=1)
        thread, outcome = self.submit_in_thread(queue, t2v_request("late"))
        self.wait_until_validating()
        queue.shutdown(timeout=5)
        self.release.set()
        thread.join(5)
        self.assertEqual(getattr(outcome.get("error"), "code", None), "admission_closed", outcome)
        self.assertIsNone(queue.get("late"))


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


if __name__ == "__main__":
    unittest.main()
