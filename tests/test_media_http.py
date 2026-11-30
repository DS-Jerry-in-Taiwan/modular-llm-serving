"""HTTP media routes and HttpMediaClient against a real loopback server (no GPU)."""
import http.client
import json
import tempfile
import threading
import unittest

from media_client_behaviour import MediaClientBehaviour, t2v_request

from inference_lab.media import AssetStore, FakeMediaEngine, LocalMediaClient, media_validator
from inference_lab.media_contract import (
    CANCELLED, CONTRACT_VERSION, ErrorEnvelope, HttpMediaClient, JobStatus, MediaClient, MediaError,
)
from inference_lab.serving import ResidentSupervisor
from inference_lab.serving.admission import AdmissionQueue
from inference_lab.web import server as web_server

CONFIG_ID = MediaClientBehaviour.CONFIG_ID


class StubResidentManager:
    """Just enough of ResidentDemoManager for the text v2 routes."""

    mode = "resident"

    def __init__(self):
        self.submitted = []

    def info(self):
        return {"mode": "resident", "contract_version": 1, "model": "stub.gguf", "ready": True}

    def submit(self, payload):
        self.submitted.append(payload)
        return payload.get("request_id", "text-1")

    def get(self, request_id):
        return {"id": request_id, "status": "completed"} if request_id in {"text-1"} else None

    def cancel(self, request_id):
        return False

    def history(self):
        return {"runs": []}


class BlockingMediaEngine(FakeMediaEngine):
    """Runs until released or cancelled, so tests can observe non-terminal jobs."""

    release = None
    entered = None

    def run(self, request, cancel_event):
        type(self).entered.set()
        while not type(self).release.wait(0.01):
            if cancel_event.is_set():
                raise MediaError(CANCELLED, "media job was cancelled", request_id=request.request_id)
        return super().run(request, cancel_event)


def make_local_client(test, engine_cls=FakeMediaEngine):
    root = tempfile.TemporaryDirectory()
    test.addCleanup(root.cleanup)
    assets = AssetStore(root.name)
    supervisor = ResidentSupervisor(lambda profile: engine_cls(profile, assets))
    queue = AdmissionQueue(supervisor, context_size=64, max_queue=4,
                           media_validator=media_validator({CONFIG_ID: CONFIG_ID}))
    test.addCleanup(queue.shutdown, stop_engine=True)
    return LocalMediaClient(queue, assets)


def start_server(test, media_client, manager=None):
    server = web_server.DemoHTTPServer(
        ("127.0.0.1", 0), web_server.handler_for(manager or StubResidentManager(), media_client=media_client))
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    test.addCleanup(server.server_close)
    test.addCleanup(server.shutdown)
    return server


def raw_request(server, method, path, body=None, headers=()):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        connection.putrequest(method, path, skip_host=True)
        connection.putheader("Host", f"127.0.0.1:{server.server_port}")
        for name, value in headers:
            connection.putheader(name, value)
        connection.endheaders(body)
        response = connection.getresponse()
        return response.status, response.getheader("Content-Type"), response.read()
    finally:
        connection.close()


class HttpMediaClientBehaviourTests(MediaClientBehaviour, unittest.TestCase):
    def make_client(self):
        server = start_server(self, make_local_client(self))
        return HttpMediaClient(f"http://127.0.0.1:{server.server_port}")


class HttpMediaRouteTests(unittest.TestCase):
    def setUp(self):
        BlockingMediaEngine.release = threading.Event()
        BlockingMediaEngine.entered = threading.Event()
        self.addCleanup(BlockingMediaEngine.release.set)
        self.server = start_server(self, make_local_client(self, BlockingMediaEngine))
        self.client = HttpMediaClient(f"http://127.0.0.1:{self.server.server_port}")

    def envelope(self, method, path, body=None, headers=()):
        status, content_type, raw = raw_request(self.server, method, path, body, headers)
        self.assertTrue(content_type.startswith("application/json"), content_type)
        return status, ErrorEnvelope.from_dict(json.loads(raw))

    def test_http_client_satisfies_protocol(self):
        self.assertIsInstance(self.client, MediaClient)

    def test_wait_times_out_with_wait_timeout_then_cancel_is_terminal(self):
        job = self.client.submit(t2v_request("slow-1"))
        self.assertTrue(BlockingMediaEngine.entered.wait(5))
        outcome = job.wait(0.1)
        self.assertIsInstance(outcome, ErrorEnvelope)
        self.assertEqual((outcome.code, outcome.retryable, outcome.request_id), ("wait_timeout", True, "slow-1"))
        self.assertEqual(job.status(), JobStatus.RUNNING)

        self.assertTrue(job.cancel())
        outcome = job.wait(5)
        self.assertEqual((outcome.code, outcome.request_id), ("cancelled", "slow-1"))
        self.assertEqual(job.status(), JobStatus.CANCELLED)
        self.assertFalse(job.cancel())

    def test_get_job_view_reports_status_and_outcome(self):
        BlockingMediaEngine.release.set()
        self.client.submit(t2v_request("view-1")).wait(5)
        status, _, raw = raw_request(self.server, "GET", "/api/v2/media/jobs/view-1")
        view = json.loads(raw)
        self.assertEqual(status, 200)
        self.assertEqual((view["request_id"], view["status"], view["error"]), ("view-1", "completed", None))
        self.assertEqual(view["result"]["output"]["media_type"], "video/mp4")
        self.assertEqual(view["contract_version"], CONTRACT_VERSION)

    def test_errors_use_media_envelope_with_http_status(self):
        json_headers = [("Content-Type", "application/json")]
        unknown = json.dumps(t2v_request("bad-config", config_id="no-such-config").to_dict()).encode()
        cases = [
            ("GET", "/api/v2/media/jobs/never", None, (), 404, "job_not_found"),
            ("GET", "/api/v2/media/assets/sha256%3A" + "0" * 64, None, (), 404, "asset_not_found"),
            ("GET", "/api/v2/media/assets/..%2Fetc%2Fpasswd", None, (), 400, "invalid_request"),
            ("GET", "/api/v2/media/nope", None, (), 404, "not_found"),
            ("POST", "/api/v2/media/jobs", b"{not json", json_headers + [("Content-Length", "9")], 400,
             "invalid_request"),
            ("POST", "/api/v2/media/jobs", b'{"request_id": "x"}', json_headers + [("Content-Length", "19")], 400,
             "invalid_request"),
            ("POST", "/api/v2/media/jobs", unknown, json_headers + [("Content-Length", str(len(unknown)))], 422,
             "unknown_config"),
            ("POST", "/api/v2/media/jobs", b"{}", [("Content-Type", "text/plain"), ("Content-Length", "2")], 415,
             "unsupported_media_type"),
            ("POST", "/api/v2/media/jobs/never/cancel", b"{}", json_headers + [("Content-Length", "2")], 404,
             "job_not_found"),
            ("POST", "/api/v2/media/assets", b"hello", [("Content-Type", "text/plain"), ("Content-Length", "5")],
             400, "invalid_request"),
        ]
        for method, path, body, headers, http_status, code in cases:
            with self.subTest(path=path, code=code):
                status, envelope = self.envelope(method, path, body, headers)
                self.assertEqual((status, envelope.code), (http_status, code))
                self.assertEqual(envelope.contract_version, CONTRACT_VERSION)

    def test_asset_upload_body_is_bounded(self):
        too_big = str(web_server.MEDIA_UPLOAD_MAX_BYTES + 1)
        status, envelope = self.envelope("POST", "/api/v2/media/assets", None,
                                         [("Content-Type", "image/png"), ("Content-Length", too_big)])
        self.assertEqual((status, envelope.code), (413, "payload_too_large"))
        status, envelope = self.envelope("POST", "/api/v2/media/assets", None,
                                         [("Content-Type", "image/png"), ("Transfer-Encoding", "chunked")])
        self.assertEqual((status, envelope.code), (413, "payload_too_large"))
        self.assertEqual(web_server.MEDIA_UPLOAD_MAX_BYTES, 64 * 1024 * 1024)

    def test_asset_download_returns_raw_bytes(self):
        ref = self.client.put_asset(b"\x89PNG\r\n\x1a\nbytes", "image/png")
        status, content_type, raw = raw_request(self.server, "GET", "/api/v2/media/assets/" + ref.asset_id)
        self.assertEqual((status, content_type, raw), (200, "application/octet-stream", b"\x89PNG\r\n\x1a\nbytes"))

    def test_media_routes_are_loopback_and_same_origin_only(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        self.addCleanup(connection.close)
        connection.putrequest("GET", "/api/v2/media/jobs/x", skip_host=True)
        connection.putheader("Host", "evil.example")
        connection.endheaders()
        self.assertEqual(connection.getresponse().status, 403)
        status, _, _ = raw_request(self.server, "POST", "/api/v2/media/assets", b"x", [
            ("Origin", "http://evil.example"), ("Content-Type", "image/png"), ("Content-Length", "1")])
        self.assertEqual(status, 403)


class HttpMediaServerConfigurationTests(unittest.TestCase):
    def test_media_routes_without_client_return_clear_envelope(self):
        server = start_server(self, None)
        status, _, raw = raw_request(server, "GET", "/api/v2/media/jobs/x")
        envelope = ErrorEnvelope.from_dict(json.loads(raw))
        self.assertEqual((status, envelope.code), (503, "model_unavailable"))
        self.assertIn("not configured", envelope.message)
        client = HttpMediaClient(f"http://127.0.0.1:{server.server_port}")
        with self.assertRaises(MediaError) as raised:
            client.submit(t2v_request("no-media"))
        self.assertEqual(raised.exception.code, "model_unavailable")

    def test_v2_info_advertises_media_and_keeps_existing_fields(self):
        manager = StubResidentManager()
        for media_client, supported in ((None, False), (make_local_client(self), True)):
            with self.subTest(supported=supported):
                server = start_server(self, media_client, manager)
                status, _, raw = raw_request(server, "GET", "/api/v2/info")
                info = json.loads(raw)
                self.assertEqual(status, 200)
                media = info.pop("media")
                self.assertEqual(info, manager.info())
                self.assertEqual(media, {"supported": supported, "contract_version": CONTRACT_VERSION,
                                         "routes": "/api/v2/media"})

    def test_text_v2_routes_are_unchanged(self):
        manager = StubResidentManager()
        server = start_server(self, make_local_client(self), manager)
        body = json.dumps({"request_id": "text-1", "prompt": "hi", "max_new_tokens": 4}).encode()
        status, _, raw = raw_request(server, "POST", "/api/v2/runs", body, [
            ("Content-Type", "application/json"), ("Content-Length", str(len(body)))])
        self.assertEqual(status, 202)
        self.assertEqual(json.loads(raw), {"id": "text-1", "request_id": "text-1", "run_id": "text-1",
                                           "mode": "resident", "contract_version": 1})
        status, _, raw = raw_request(server, "GET", "/api/v2/runs/text-1")
        self.assertEqual((status, json.loads(raw)), (200, {"id": "text-1", "status": "completed"}))
        status, _, raw = raw_request(server, "POST", "/api/v2/runs", b"x" * 70000, [
            ("Content-Type", "application/json"), ("Content-Length", "70000")])
        self.assertEqual((status, json.loads(raw)), (413, {"error": "Request body must be at most 64 KB."}))


if __name__ == "__main__":
    unittest.main()
