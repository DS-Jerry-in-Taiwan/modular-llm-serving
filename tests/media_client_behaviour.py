"""Shared MediaClient behaviour suite.

Mix ``MediaClientBehaviour`` into a ``unittest.TestCase`` and implement
``make_client()`` returning a fresh ``MediaClient`` whose catalog contains
``CONFIG_ID`` and does not contain ``UNKNOWN_CONFIG_ID``.  Register teardown
with ``self.addCleanup`` inside ``make_client``.  This module has no ``test_``
prefix, so discovery runs the suite only through concrete subclasses.
"""
from __future__ import annotations

import hashlib

from inference_lab.media_contract import (
    CONTRACT_VERSION, AssetRef, ErrorEnvelope, InvalidMediaRequest, JobStatus, MediaClient, MediaError,
    MediaGenerationRequest, MediaGenerationResult,
)


def t2v_request(request_id="t2v-1", **overrides) -> MediaGenerationRequest:
    fields = dict(request_id=request_id, kind="t2v", config_id=MediaClientBehaviour.CONFIG_ID,
                  prompt="a red fox in snow", width=832, height=480, frames=21, seed=7)
    fields.update(overrides)
    return MediaGenerationRequest(**fields)


class MediaClientBehaviour:
    CONFIG_ID = "fake-t2v"
    UNKNOWN_CONFIG_ID = "no-such-config"
    WAIT_SECONDS = 10

    def make_client(self) -> MediaClient:  # pragma: no cover - overridden
        raise NotImplementedError

    def setUp(self):
        super().setUp()
        self.client = self.make_client()

    def t2v(self, request_id="t2v-1", **overrides):
        return t2v_request(request_id, **{"config_id": self.CONFIG_ID, **overrides})

    def test_client_satisfies_protocol(self):
        self.assertIsInstance(self.client, MediaClient)

    def test_t2v_completes_with_fetchable_output(self):
        request = self.t2v()
        job = self.client.submit(request)
        self.assertEqual(job.request_id, "t2v-1")

        outcome = job.wait(self.WAIT_SECONDS)

        self.assertIsInstance(outcome, MediaGenerationResult, outcome)
        self.assertEqual(job.status(), JobStatus.COMPLETED)
        self.assertEqual(outcome.contract_version, CONTRACT_VERSION)
        self.assertEqual((outcome.request_id, outcome.config_id), ("t2v-1", self.CONFIG_ID))
        self.assertEqual((outcome.width, outcome.height, outcome.frames, outcome.seed), (832, 480, 21, 7))
        self.assertGreater(outcome.fps, 0)
        self.assertAlmostEqual(outcome.duration_seconds, outcome.frames / outcome.fps, places=3)
        self.assertEqual(outcome.output.media_type, "video/mp4")
        data = self.client.fetch_asset(outcome.output.asset_id)
        self.assertTrue(data)
        self.assertEqual(outcome.output.asset_id, "sha256:" + hashlib.sha256(data).hexdigest())

    def test_get_returns_submitted_job(self):
        job = self.client.submit(self.t2v("get-me"))
        job.wait(self.WAIT_SECONDS)
        found = self.client.get("get-me")
        self.assertIsNotNone(found)
        self.assertEqual(found.request_id, "get-me")
        self.assertEqual(found.status(), JobStatus.COMPLETED)
        self.assertIsInstance(found.wait(self.WAIT_SECONDS), MediaGenerationResult)
        self.assertIsNone(self.client.get("never-submitted"))

    def test_put_asset_round_trips_by_sha256(self):
        data = b"\x89PNG\r\n\x1a\nfake image bytes"
        ref = self.client.put_asset(data, "image/png")

        self.assertEqual(ref, AssetRef("sha256:" + hashlib.sha256(data).hexdigest(), "image/png"))
        self.assertEqual(self.client.fetch_asset(ref.asset_id), data)
        self.assertEqual(self.client.put_asset(data, "image/png"), ref)

    def test_put_asset_rejects_unsupported_media_type(self):
        with self.assertRaises(MediaError) as raised:
            self.client.put_asset(b"text", "text/plain")
        self.assertEqual(raised.exception.code, "invalid_request")

    def test_fetch_unknown_asset_is_asset_not_found(self):
        with self.assertRaises(MediaError) as raised:
            self.client.fetch_asset("sha256:" + "0" * 64)
        self.assertEqual(raised.exception.code, "asset_not_found")
        with self.assertRaises(MediaError) as raised:
            self.client.fetch_asset("../etc/passwd")
        self.assertEqual(raised.exception.code, "invalid_request")

    def test_invalid_request_is_invalid_request(self):
        cases = [
            dict(kind="i2v"), dict(kind="bogus"), dict(width=833), dict(height=128), dict(frames=4),
            dict(frames=242), dict(prompt=" "), dict(seed=-1), dict(config_id="../models"),
            dict(deadline_seconds=3601),
            dict(kind="extend"),
            dict(kind="flf", first_image=AssetRef("sha256:" + "a" * 64, "image/png")),
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(InvalidMediaRequest) as raised:
                    self.t2v(**overrides)
                self.assertEqual(raised.exception.code, "invalid_request")
                self.assertFalse(raised.exception.retryable)
        with self.assertRaises(InvalidMediaRequest):
            MediaGenerationRequest.from_dict({**self.t2v().to_dict(), "model_path": "/models/x.gguf"})
        with self.assertRaises(MediaError) as raised:
            self.client.submit({"request_id": "dict-not-request"})
        self.assertEqual(raised.exception.code, "invalid_request")

    def test_unknown_config_is_rejected_before_queueing(self):
        with self.assertRaises(MediaError) as raised:
            self.client.submit(self.t2v("unknown", config_id=self.UNKNOWN_CONFIG_ID))
        self.assertEqual(raised.exception.code, "unknown_config")
        self.assertIsNone(self.client.get("unknown"))

    def test_idempotency_key_returns_same_job_and_detects_conflict(self):
        first = self.client.submit(self.t2v("idem-1", idempotency_key="plan1-seg01"))
        again = self.client.submit(self.t2v("idem-1", idempotency_key="plan1-seg01"))
        self.assertEqual(again.request_id, first.request_id)
        self.assertEqual(again.wait(self.WAIT_SECONDS), first.wait(self.WAIT_SECONDS))
        with self.assertRaises(MediaError) as raised:
            self.client.submit(self.t2v("idem-2", idempotency_key="plan1-seg01", seed=99))
        self.assertEqual(raised.exception.code, "idempotency_conflict")

    def test_wait_outcome_is_result_or_error_envelope(self):
        outcome = self.client.submit(self.t2v("shape")).wait(self.WAIT_SECONDS)
        self.assertIsInstance(outcome, (MediaGenerationResult, ErrorEnvelope))
        self.assertEqual(MediaGenerationResult.from_dict(outcome.to_dict()), outcome)
