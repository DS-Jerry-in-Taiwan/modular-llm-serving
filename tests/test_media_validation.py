"""Admission validates media requests against engine profiles and fails closed."""
import copy
import hashlib
import os
from pathlib import Path
import tempfile
import unittest

from media_client_behaviour import t2v_request

from inference_lab.media import (
    AssetStore, FakeMediaEngine, ModelVerifier, load_catalog, media_validator, parse_profile,
    validate_media_request,
)
from inference_lab.media.profiles import DEFAULT_PROFILE_DIR
from inference_lab.media_contract import AssetRef, GuideClip, MediaGenerationResult, fake_mp4_bytes
from inference_lab.serving import ResidentSupervisor
from inference_lab.serving.admission import AdmissionQueue, AdmissionRejected

from test_media_profiles import h3_shaped_profile

MODEL_BYTES = b"tiny model weights"


def model_profile(sha=None, size=None):
    data = copy.deepcopy(h3_shaped_profile())
    data["config_id"] = "with-model"
    data["models"] = [{
        "role": "diffusion", "repository": "owner/repo", "revision": "a" * 40, "filename": "m.gguf",
        "path": "unet/m.gguf", "size_bytes": size or len(MODEL_BYTES),
        "sha256": sha or hashlib.sha256(MODEL_BYTES).hexdigest(), "format": "gguf",
    }]
    return parse_profile(data)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.catalog = load_catalog(DEFAULT_PROFILE_DIR)
        self.assets = AssetStore(self.tmp / "assets")
        self.models_root = self.tmp / "models"

    def rejected(self, request, catalog=None, **kwargs):
        with self.assertRaises(AdmissionRejected) as raised:
            validate_media_request(request, catalog or self.catalog, **kwargs)
        return raised.exception.code

    def test_valid_request_returns_profile(self):
        self.assertIs(validate_media_request(t2v_request(), self.catalog), self.catalog["fake-t2v"])

    def test_unknown_config(self):
        self.assertEqual(self.rejected(t2v_request(config_id="no-such-config")), "unknown_config")

    def test_parameters_outside_limits_are_unsupported(self):
        cases = [
            dict(frames=20),                       # violates 4k+1
            dict(frames=125),                      # within contract, above profile max_frames
            dict(width=1280, height=1280),         # above max_pixels
            dict(steps=60),                        # above profile max_steps
        ]
        for overrides in cases:
            with self.subTest(overrides):
                self.assertEqual(self.rejected(t2v_request(**overrides)), "unsupported_parameters")

    def test_frame_rule_is_data_driven(self):
        profile = model_profile()  # 8k+1
        catalog = {profile.config_id: profile}
        verifier = ModelVerifier(self.models_root, hasher=lambda p: profile.models[0].sha256)
        (self.models_root / "unet").mkdir(parents=True)
        (self.models_root / "unet" / "m.gguf").write_bytes(MODEL_BYTES)
        request = t2v_request(config_id="with-model", frames=21)
        self.assertEqual(self.rejected(request, catalog, models=verifier), "unsupported_parameters")
        self.assertIs(validate_media_request(t2v_request(config_id="with-model", frames=25), catalog,
                                             models=verifier), profile)

    def test_unsupported_kind_and_audio(self):
        profile = model_profile()  # t2v and extend only
        catalog = {profile.config_id: profile}
        image = AssetRef("sha256:" + "1" * 64, "image/png")
        flf = t2v_request(config_id="with-model", kind="flf", frames=25, first_image=image, last_image=image)
        self.assertEqual(self.rejected(flf, catalog), "unsupported_parameters")
        data = copy.deepcopy(h3_shaped_profile())
        data["limits"]["supports_audio"] = False
        silent = parse_profile(data)
        request = t2v_request(config_id=silent.config_id, frames=25)
        self.assertEqual(self.rejected(request, {silent.config_id: silent}), "unsupported_parameters")

    def test_input_asset_must_be_in_store(self):
        stored = self.assets.put(fake_mp4_bytes(t2v_request()), "video/mp4")
        missing = AssetRef("sha256:" + "2" * 64, "video/mp4")
        ok = t2v_request(kind="extend", guide=GuideClip(stored))
        self.assertIs(validate_media_request(ok, self.catalog, asset_exists=self.assets.exists),
                      self.catalog["fake-t2v"])
        absent = t2v_request(kind="extend", guide=GuideClip(missing))
        self.assertEqual(self.rejected(absent, asset_exists=self.assets.exists), "asset_not_found")
        self.assertEqual(self.rejected(ok), "asset_not_found")  # no asset check configured: fail closed

    def test_model_missing_wrong_size_or_hash_is_model_unavailable(self):
        good = model_profile()
        wrong_hash = model_profile(sha="0" * 64)
        wrong_size = model_profile(size=len(MODEL_BYTES) + 1)
        request = t2v_request(config_id="with-model", frames=25)
        verifier = ModelVerifier(self.models_root)
        self.assertEqual(self.rejected(request, {"with-model": good}, models=verifier), "model_unavailable")
        self.assertEqual(self.rejected(request, {"with-model": good}), "model_unavailable")  # no root
        (self.models_root / "unet").mkdir(parents=True)
        (self.models_root / "unet" / "m.gguf").write_bytes(MODEL_BYTES)
        self.assertIs(validate_media_request(request, {"with-model": good}, models=verifier), good)
        for profile in (wrong_hash, wrong_size):
            with self.subTest(profile.models[0]):
                self.assertEqual(self.rejected(request, {"with-model": profile}, models=verifier),
                                 "model_unavailable")

    def test_hash_is_cached_by_path_size_and_mtime(self):
        calls = []

        def hasher(path):
            calls.append(path)
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()

        profile = model_profile()
        verifier = ModelVerifier(self.models_root, hasher=hasher)
        model_file = self.models_root / "unet" / "m.gguf"
        model_file.parent.mkdir(parents=True)
        model_file.write_bytes(MODEL_BYTES)
        for _ in range(3):
            self.assertIsNone(verifier.problem(profile.models[0]))
        self.assertEqual(len(calls), 1)
        tampered = bytes(reversed(MODEL_BYTES))  # same size, new content
        model_file.write_bytes(tampered)
        stat = model_file.stat()
        os.utime(model_file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        self.assertIn("SHA-256", verifier.problem(profile.models[0]))
        self.assertEqual(len(calls), 2)

    def test_opaque_catalog_values_only_check_config_id(self):
        self.assertEqual(validate_media_request(t2v_request(), {"fake-t2v": "fake-t2v"}), "fake-t2v")


class AdmissionValidationTests(unittest.TestCase):
    """Rejections happen in ``submit``: nothing is queued and no engine starts."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.assets = AssetStore(self.tmp / "assets")
        self.created = []

    def factory(self, profile):
        self.created.append(profile)
        return FakeMediaEngine(profile, self.assets)

    def make(self, catalog, **kwargs):
        supervisor = ResidentSupervisor(self.factory)
        validator = media_validator(catalog, asset_exists=self.assets.exists, **kwargs)
        queue = AdmissionQueue(supervisor, context_size=64, max_queue=4, media_validator=validator)
        self.addCleanup(queue.shutdown, stop_engine=True)
        return queue, supervisor

    def assert_rejected_before_queue(self, queue, supervisor, request, code):
        with self.assertRaises(AdmissionRejected) as raised:
            queue.submit(request)
        self.assertEqual(raised.exception.code, code)
        self.assertIsNone(queue.get(request.request_id))
        self.assertEqual(self.created, [])
        self.assertEqual(supervisor.state.value, "stopped")

    def test_each_rejection_happens_at_admission(self):
        catalog = load_catalog(DEFAULT_PROFILE_DIR)
        catalog["with-model"] = model_profile()
        queue, supervisor = self.make(catalog, models_root=self.tmp / "models")
        missing = AssetRef("sha256:" + "3" * 64, "video/mp4")
        cases = [
            (t2v_request("a", config_id="nope"), "unknown_config"),
            (t2v_request("b", frames=22), "unsupported_parameters"),
            (t2v_request("c", width=1280, height=1280), "unsupported_parameters"),
            (t2v_request("d", kind="extend", guide=GuideClip(missing)), "asset_not_found"),
            (t2v_request("e", config_id="with-model", frames=25), "model_unavailable"),
        ]
        for request, code in cases:
            with self.subTest(code=code, request=request.request_id):
                self.assert_rejected_before_queue(queue, supervisor, request, code)

    def test_valid_request_runs_with_engine_profile(self):
        catalog = load_catalog(DEFAULT_PROFILE_DIR)
        queue, supervisor = self.make(catalog)
        outcome = queue.submit(t2v_request("ok")).result(5)
        self.assertIsInstance(outcome.value, MediaGenerationResult)
        self.assertEqual(self.created, [catalog["fake-t2v"]])


if __name__ == "__main__":
    unittest.main()
