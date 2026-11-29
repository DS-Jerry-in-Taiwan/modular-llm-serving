"""Runs the shared MediaClient behaviour suite against each client adapter."""
import tempfile
import unittest

from media_client_behaviour import MediaClientBehaviour, t2v_request

from inference_lab.media import AssetStore, FakeMediaEngine, LocalMediaClient, media_validator
from inference_lab.media_contract import FakeMediaClient
from inference_lab.serving import ResidentSupervisor
from inference_lab.serving.admission import AdmissionQueue


class FakeMediaClientBehaviourTests(MediaClientBehaviour, unittest.TestCase):
    def make_client(self):
        return FakeMediaClient(config_ids=[self.CONFIG_ID])


def make_local_media_client(test, config_id):
    """Real AdmissionQueue + supervisor + fake media engine + temp asset store."""
    root = tempfile.TemporaryDirectory()
    test.addCleanup(root.cleanup)
    assets = AssetStore(root.name)
    supervisor = ResidentSupervisor(lambda profile: FakeMediaEngine(profile, assets))
    queue = AdmissionQueue(supervisor, context_size=64, max_queue=4,
                           media_validator=media_validator({config_id: config_id}))
    test.addCleanup(queue.shutdown, stop_engine=True)
    return LocalMediaClient(queue, assets)


class LocalMediaClientBehaviourTests(MediaClientBehaviour, unittest.TestCase):
    def make_client(self):
        return make_local_media_client(self, self.CONFIG_ID)


class FakeMediaClientInjectionTests(unittest.TestCase):
    def test_fail_next_injects_error_code(self):
        client = FakeMediaClient()
        client.fail_next("out_of_memory")
        outcome = client.submit(t2v_request("oom")).wait()
        self.assertEqual((outcome.code, outcome.retryable, outcome.request_id), ("out_of_memory", False, "oom"))
        self.assertEqual(client.get("oom").status().value, "failed")
        self.assertEqual(client.submit(t2v_request("ok")).status().value,
                         "completed")


if __name__ == "__main__":
    unittest.main()
