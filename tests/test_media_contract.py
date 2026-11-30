import ast
from pathlib import Path
import unittest

from inference_lab.media_contract import (
    CONTRACT_VERSION, MEDIA_CONTRACT_VERSION, AssetRef, ErrorEnvelope, GuideClip, InvalidMediaRequest, JobStatus,
    MediaGenerationRequest, MediaGenerationResult, fake_mp4_bytes,
)

PACKAGE = Path(__file__).resolve().parents[1] / "inference_lab" / "media_contract"
IMAGE = AssetRef("sha256:" + "a" * 64, "image/png")
CLIP = AssetRef("sha256:" + "b" * 64, "video/mp4")


def request(**overrides):
    fields = dict(request_id="r1", kind="t2v", config_id="h3-sulphur3-q3km-turbo8", prompt="fox",
                  width=480, height=832, frames=124, seed=7)
    fields.update(overrides)
    return MediaGenerationRequest(**fields)


class MediaContractTests(unittest.TestCase):
    def test_contract_package_is_standalone(self):
        for path in PACKAGE.glob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level == 0:
                    self.assertFalse((node.module or "").startswith("inference_lab"), path.name)
                if isinstance(node, ast.ImportFrom) and node.level > 1:
                    self.fail(f"{path.name} imports outside the package")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith("inference_lab"), path.name)

    def test_types_carry_contract_version(self):
        self.assertEqual((CONTRACT_VERSION, MEDIA_CONTRACT_VERSION), (1, 1))
        self.assertEqual(request().contract_version, 1)
        with self.assertRaises(InvalidMediaRequest):
            request(contract_version=2)

    def test_per_kind_inputs(self):
        self.assertEqual(request(kind="extend", guide=GuideClip(CLIP)).input_assets, (CLIP,))
        flf = request(kind="flf", first_image=IMAGE, last_image=IMAGE)
        self.assertEqual(flf.input_assets, (IMAGE, IMAGE))
        for bad in (dict(kind="t2v", guide=GuideClip(CLIP)), dict(kind="extend"),
                    dict(kind="extend", guide=GuideClip(CLIP), first_image=IMAGE),
                    dict(kind="flf", last_image=IMAGE), dict(kind="flf", first_image=CLIP, last_image=IMAGE)):
            with self.subTest(bad=bad), self.assertRaises(InvalidMediaRequest) as raised:
                request(**bad)
            self.assertEqual(raised.exception.envelope.request_id, "r1")

    def test_bounds(self):
        for good in (dict(width=256, height=1280), dict(frames=5), dict(frames=241), dict(seed=2**63 - 1),
                     dict(steps=8), dict(deadline_seconds=3600), dict(prompt="x" * 4000)):
            with self.subTest(good=good):
                request(**good)
        for bad in (dict(width=224), dict(width=1312), dict(width=500), dict(frames=True), dict(seed=2**63),
                    dict(steps=0), dict(deadline_seconds=0), dict(prompt="x" * 4001), dict(with_audio=1),
                    dict(request_id="a/b"), dict(idempotency_key="--flag"), dict(kind=["t2v"])):
            with self.subTest(bad=bad), self.assertRaises(InvalidMediaRequest):
                request(**bad)

    def test_asset_ref_is_content_address_not_path(self):
        for bad in ("/models/x.mp4", "sha256:" + "A" * 64, "sha256:abc", "md5:" + "a" * 32):
            with self.subTest(bad=bad), self.assertRaises(InvalidMediaRequest):
                AssetRef(bad, "video/mp4")
        with self.assertRaises(InvalidMediaRequest):
            AssetRef("sha256:" + "a" * 64, "text/html")

    def test_json_round_trip(self):
        original = request(kind="extend", guide=GuideClip(CLIP, at_frame=3), idempotency_key="k1")
        self.assertEqual(MediaGenerationRequest.from_dict(original.to_dict()), original)
        with self.assertRaises(InvalidMediaRequest):
            MediaGenerationRequest.from_dict({"request_id": "r1"})
        with self.assertRaises(InvalidMediaRequest):
            MediaGenerationRequest.from_dict("not an object")
        result = MediaGenerationResult("r1", "run1", "cfg", CLIP, 480, 832, 124, 24, 5.1667, 7, "c" * 64)
        self.assertEqual(MediaGenerationResult.from_dict(result.to_dict()), result)
        envelope = ErrorEnvelope.for_code("queue_full", request_id="r1")
        self.assertTrue(envelope.retryable)
        self.assertEqual(ErrorEnvelope.from_dict(envelope.to_dict()), envelope)

    def test_fake_output_is_deterministic_mp4_shaped(self):
        data = fake_mp4_bytes(request())
        self.assertEqual(data[4:8], b"ftyp")
        self.assertEqual(data, fake_mp4_bytes(request()))
        self.assertNotEqual(data, fake_mp4_bytes(request(seed=8)))
        self.assertEqual(fake_mp4_bytes(request(idempotency_key="k")), data)

    def test_job_status_values_match_admission(self):
        from inference_lab.serving.admission import AdmissionStatus
        self.assertEqual([s.value for s in JobStatus], [s.value for s in AdmissionStatus])


if __name__ == "__main__":
    unittest.main()
