import hashlib
from pathlib import Path
import tempfile
import unittest

from inference_lab.media import AssetStore
from inference_lab.media_contract import MediaError


class AssetStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "assets"

    def test_put_is_content_addressed_sharded_and_idempotent(self):
        store = AssetStore(self.root, clock=lambda: 100.0)
        data = b"clip bytes"
        digest = hashlib.sha256(data).hexdigest()
        ref = store.put(data, "video/mp4")
        self.assertEqual(ref.asset_id, "sha256:" + digest)
        self.assertEqual((self.root / digest[:2] / digest).read_bytes(), data)
        self.assertEqual(store.put(data, "video/mp4"), ref)
        self.assertEqual(store.put(bytearray(data), "image/png"), ref)  # first media type is kept
        self.assertEqual(sorted(p.name for p in (self.root / digest[:2]).iterdir()), [digest, digest + ".json"])

    def test_fetch_exists_and_persistence(self):
        ref = AssetStore(self.root).put(b"\x89PNG", "image/png")
        reopened = AssetStore(self.root)
        self.assertTrue(reopened.exists(ref.asset_id))
        self.assertEqual(reopened.fetch(ref.asset_id), b"\x89PNG")
        self.assertEqual(reopened.ref(ref.asset_id), ref)
        missing = "sha256:" + "f" * 64
        self.assertFalse(reopened.exists(missing))
        with self.assertRaises(MediaError) as raised:
            reopened.fetch(missing)
        self.assertEqual(raised.exception.code, "asset_not_found")

    def test_rejects_paths_and_unsupported_types(self):
        store = AssetStore(self.root)
        for bad in ("../x", "sha256:" + "0" * 63):
            with self.subTest(bad=bad), self.assertRaises(MediaError) as raised:
                store.fetch(bad)
            self.assertEqual(raised.exception.code, "invalid_request")
        with self.assertRaises(MediaError) as raised:
            store.put(b"x", "application/octet-stream")
        self.assertEqual(raised.exception.code, "invalid_request")
        with self.assertRaises(MediaError):
            store.put("not bytes", "video/mp4")


if __name__ == "__main__":
    unittest.main()
