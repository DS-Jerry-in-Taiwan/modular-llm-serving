from pathlib import Path
import tempfile
import threading
import unittest

from inference_lab.media.assets import (
    ASSET_ROOT_ENV, DEFAULT_MAX_ASSET_BYTES, AssetStore, default_asset_root,
)
from inference_lab.media_contract import MEDIA_TYPES, MediaError


class FakeClock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now

    def tick(self, seconds=1.0):
        self.now += seconds


def blob(tag, size):
    return (tag.encode() * size)[:size]


class AssetLimitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "assets"
        self.clock = FakeClock()

    def store(self, **kwargs):
        return AssetStore(self.root, clock=self.clock, **kwargs)

    def test_default_per_asset_limit_is_64_mb(self):
        self.assertEqual(DEFAULT_MAX_ASSET_BYTES, 64 * 1024 * 1024)
        store = self.store()
        ref = store.put(b"\0" * DEFAULT_MAX_ASSET_BYTES, "video/mp4")
        self.assertTrue(store.exists(ref.asset_id))
        with self.assertRaises(MediaError) as raised:
            store.put(b"\0" * (DEFAULT_MAX_ASSET_BYTES + 1), "video/mp4")
        self.assertEqual((raised.exception.code, raised.exception.retryable), ("invalid_request", False))
        self.assertIn("64 MB", str(raised.exception))

    def test_per_asset_limit_is_configurable_and_nothing_is_written(self):
        store = self.store(max_asset_bytes=10)
        store.put(b"x" * 10, "image/png")
        with self.assertRaises(MediaError) as raised:
            store.put(b"y" * 11, "image/png")
        self.assertEqual(raised.exception.code, "invalid_request")
        self.assertIn("11 bytes", str(raised.exception))
        self.assertEqual(store.total_bytes(), 10)
        with self.assertRaises(ValueError):
            self.store(max_asset_bytes=0)
        with self.assertRaises(ValueError):
            self.store(max_total_bytes=0)

    def test_only_the_four_media_types_are_accepted(self):
        self.assertEqual(MEDIA_TYPES, {"video/mp4", "image/png", "image/jpeg", "audio/wav"})
        store = self.store()
        for media_type in sorted(MEDIA_TYPES):
            with self.subTest(media_type=media_type):
                self.assertEqual(store.put(media_type.encode(), media_type).media_type, media_type)
        for bad in ("image/gif", "video/webm", "application/octet-stream", "VIDEO/MP4", "", None):
            with self.subTest(bad=bad), self.assertRaises(MediaError) as raised:
                store.put(b"data", bad)
            self.assertEqual(raised.exception.code, "invalid_request")

    def test_cap_evicts_least_recently_used_first(self):
        store = self.store(max_total_bytes=30)
        a = store.put(blob("a", 10), "image/png"); self.clock.tick()
        b = store.put(blob("b", 10), "image/png"); self.clock.tick()
        c = store.put(blob("c", 10), "image/png"); self.clock.tick()
        store.fetch(a.asset_id); self.clock.tick()   # a is now more recent than b and c
        d = store.put(blob("d", 10), "image/png"); self.clock.tick()
        self.assertFalse(store.exists(b.asset_id))
        self.assertTrue(all(store.exists(r.asset_id) for r in (a, c, d)))
        store.put(blob("c", 10), "image/png"); self.clock.tick()  # idempotent re-put refreshes c
        e = store.put(blob("e", 10), "image/png")
        self.assertFalse(store.exists(a.asset_id))
        self.assertTrue(all(store.exists(r.asset_id) for r in (c, d, e)))
        self.assertEqual(store.total_bytes(), 30)

    def test_eviction_frees_as_many_assets_as_needed(self):
        store = self.store(max_total_bytes=30)
        small = [store.put(blob(t, 10), "image/png") for t in "abc"]
        big = store.put(blob("z", 25), "video/mp4")
        self.assertEqual([store.exists(r.asset_id) for r in small], [False, False, False])
        self.assertTrue(store.exists(big.asset_id))
        self.assertEqual(store.total_bytes(), 25)

    def test_pinned_assets_are_never_evicted(self):
        store = self.store(max_total_bytes=30)
        a = store.put(blob("a", 10), "image/png"); self.clock.tick()
        b = store.put(blob("b", 10), "image/png"); self.clock.tick()
        c = store.put(blob("c", 10), "image/png"); self.clock.tick()
        store.pin(a.asset_id, b.asset_id)
        d = store.put(blob("d", 10), "image/png")
        self.assertFalse(store.exists(c.asset_id))
        self.assertTrue(all(store.exists(r.asset_id) for r in (a, b, d)))

    def test_all_pinned_rejects_put_retryably_and_evicts_nothing(self):
        store = self.store(max_total_bytes=30)
        refs = [store.put(blob(t, 10), "image/png") for t in "abc"]
        store.pin(refs[0].asset_id, refs[1].asset_id)
        with self.assertRaises(MediaError) as raised:
            store.put(blob("z", 25), "video/mp4")  # would need refs[2] and a pinned asset
        self.assertTrue(raised.exception.retryable)
        self.assertEqual(raised.exception.code, "queue_full")
        self.assertTrue(all(store.exists(r.asset_id) for r in refs))
        self.assertEqual(store.total_bytes(), 30)
        store.unpin(refs[0].asset_id)
        store.put(blob("y", 20), "video/mp4")  # fits by evicting the two unpinned assets
        self.assertTrue(store.exists(refs[1].asset_id))
        self.assertFalse(store.exists(refs[2].asset_id))
        self.assertFalse(store.exists(refs[0].asset_id))

    def test_asset_larger_than_the_cap_is_rejected_permanently(self):
        store = self.store(max_total_bytes=30)
        with self.assertRaises(MediaError) as raised:
            store.put(blob("z", 31), "video/mp4")
        self.assertEqual((raised.exception.code, raised.exception.retryable), ("invalid_request", False))

    def test_pins_are_counted_and_validated(self):
        store = self.store(max_total_bytes=20)
        a = store.put(blob("a", 10), "image/png"); self.clock.tick()
        store.pin(a.asset_id)
        store.pin(a.asset_id)                     # two jobs reference a
        store.unpin(a.asset_id)
        b = store.put(blob("b", 10), "image/png"); self.clock.tick()
        store.put(blob("c", 10), "image/png")
        self.assertTrue(store.exists(a.asset_id))  # still pinned once
        self.assertFalse(store.exists(b.asset_id))
        store.unpin(a.asset_id)
        store.unpin(a.asset_id)                   # extra unpin is harmless
        self.assertFalse(store.is_pinned(a.asset_id))
        missing = "sha256:" + "f" * 64
        with self.assertRaises(MediaError) as raised:
            store.pin(a.asset_id, missing)       # all or nothing
        self.assertEqual(raised.exception.code, "asset_not_found")
        self.assertFalse(store.is_pinned(a.asset_id))
        with self.assertRaises(MediaError) as raised:
            store.pin("../etc/passwd")
        self.assertEqual(raised.exception.code, "invalid_request")

    def test_size_and_access_order_survive_reopen(self):
        store = self.store(max_total_bytes=30)
        a = store.put(blob("a", 10), "image/png"); self.clock.tick()
        b = store.put(blob("b", 10), "image/png"); self.clock.tick()
        store.fetch(a.asset_id); self.clock.tick()
        (self.root / "ab").mkdir(exist_ok=True)
        (self.root / "ab" / ".tmp-leftover").write_bytes(b"junk")
        reopened = self.store(max_total_bytes=30)
        self.assertEqual(reopened.total_bytes(), 20)
        reopened.put(blob("c", 10), "image/png"); self.clock.tick()
        reopened.put(blob("d", 10), "image/png")
        self.assertFalse(reopened.exists(b.asset_id))
        self.assertTrue(reopened.exists(a.asset_id))

    def test_reopening_with_a_smaller_cap_does_not_evict_until_put(self):
        store = self.store()
        refs = []
        for tag in "abc":
            refs.append(store.put(blob(tag, 10), "image/png"))
            self.clock.tick()
        reopened = self.store(max_total_bytes=15)
        self.assertTrue(all(reopened.exists(r.asset_id) for r in refs))
        reopened.put(blob("d", 5), "image/png")
        self.assertLessEqual(reopened.total_bytes(), 15)
        self.assertTrue(reopened.exists(refs[2].asset_id))

    def test_concurrent_puts_stay_under_cap(self):
        store = self.store(max_total_bytes=100)
        errors = []

        def worker(n):
            try:
                for i in range(20):
                    store.put(f"{n}-{i}".encode().ljust(10, b"."), "image/png")
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertLessEqual(store.total_bytes(), 100)
        on_disk = sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file() and p.suffix != ".json")
        self.assertEqual(on_disk, store.total_bytes())


class DefaultRootTests(unittest.TestCase):
    def test_env_var_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(default_asset_root({ASSET_ROOT_ENV: tmp}), Path(tmp).resolve())

    def test_falls_back_to_user_cache(self):
        with tempfile.TemporaryDirectory() as home:
            root = default_asset_root({}, home=home)
            self.assertEqual(root, Path(home).resolve() / ".cache" / "inference-lab" / "assets")

    def test_refuses_a_root_inside_the_repository(self):
        repo = Path(__file__).resolve().parents[1]
        for inside in (repo, repo / "outputs" / "assets"):
            with self.subTest(inside=inside), self.assertRaises(ValueError):
                default_asset_root({ASSET_ROOT_ENV: str(inside)})
        with self.assertRaises(ValueError):
            default_asset_root({ASSET_ROOT_ENV: "relative/assets"})


if __name__ == "__main__":
    unittest.main()
