"""Media mode: one AdmissionQueue + one ResidentSupervisor for text and media (no GPU).

Fakes stand in for llama-server (text engine factory) and ComfyUI
(``comfyui_factory``); the real profile catalog, asset store, validator,
local media client, HTTP routes and HttpMediaClient are used as wired by
``build_media_mode``.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from inference_lab.media import AssetStore
from inference_lab.media.comfyui_engine import ComfyUIEngine
from inference_lab.media.graphs import GraphParams, build_graph, get_template
from inference_lab.media.profiles import DEFAULT_PROFILE_DIR, load_catalog, load_profile
from inference_lab.media.validation import ModelVerifier
from inference_lab.media_contract import (
    GuideClip, HttpMediaClient, MediaGenerationRequest, MediaGenerationResult, fake_mp4_bytes, fake_result,
)
from inference_lab.serving import TEXT_PROFILE
from inference_lab.web import server as web_server
from inference_lab.web.media_mode import MediaModeConfig, build_media_mode, media_engine_factory

H3 = "h3-sulphur3-q3km-turbo8"
LTX = "ltx25-distilled-q3kxl-flf"
TEXT_CONFIG = {"model": {"filename": "qwen.gguf"},
               "runtime": {"revision": "a" * 40, "context_size": 256, "gpu_layers": 0, "threads": 1, "parallel": 1}}
MODEL_BYTES = b"tiny-model-weights"


class FakeTextEngine:
    instances = []

    def __init__(self):
        type(self).instances.append(self)
        self.stopped = False

    def start(self):
        pass

    def ready(self):
        return not self.stopped

    def stop(self):
        self.stopped = True

    def generate(self, request, cancellation):
        return {"content": "text reply"}


class FakeComfyUI:
    """Stands in for ComfyUIEngine: same constructor, records what it was built with."""

    built = []

    def __init__(self, profile, assets, **options):
        type(self).built.append((profile.config_id, options))
        self.profile, self.assets, self.options = profile, assets, options
        self.alive = False
        self.runs = []

    def start(self):
        self.alive = True

    def ready(self):
        return self.alive

    def stop(self):
        self.alive = False

    def interrupt(self):
        return True

    def run(self, request, cancel_event):
        self.runs.append(request.kind)
        output = self.assets.put(fake_mp4_bytes(request), "video/mp4")
        return fake_result(request, output)


def tiny_profile_dir(root: Path) -> Path:
    """A catalog with an H3-shaped comfyui profile whose models are tiny local files."""
    directory = root / "profiles"
    directory.mkdir()
    models = root / "models"
    data = json.loads((DEFAULT_PROFILE_DIR / f"{H3}.json").read_text())
    for model in data["models"]:
        path = models / model["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        content = MODEL_BYTES + model["role"].encode()
        path.write_bytes(content)
        model["size_bytes"] = len(content)
        model["sha256"] = hashlib.sha256(content).hexdigest()
    (directory / f"{H3}.json").write_text(json.dumps(data))
    shutil.copy(DEFAULT_PROFILE_DIR / "fake-t2v.json", directory / "fake-t2v.json")
    return directory


class RealProfilesTests(unittest.TestCase):
    def test_pinned_h3_and_ltx_profiles_load_and_fit_their_templates(self):
        catalog = load_catalog()
        for config_id, kinds, flags in ((H3, {"t2v", "extend"}, ("--cache-none",)),
                                        (LTX, {"flf"}, ("--cache-none", "--reserve-vram", "2"))):
            profile = catalog[config_id]
            self.assertEqual(profile.engine_kind, "comfyui")
            self.assertEqual(set(profile.supported_kinds), kinds)
            self.assertEqual(profile.launch_flags, flags)
            self.assertEqual([n.name for n in profile.custom_nodes], ["ComfyUI-GGUF"])
            for kind in kinds:
                template = get_template(profile.template_for(kind))
                self.assertIn(kind, template.kinds)
                template.check_roles({m.role for m in profile.models})
        self.assertEqual(catalog[H3].defaults.guide_frames, 22)
        self.assertTrue(catalog[LTX].defaults.negative_prompt)

    def test_ltx_graph_uses_the_profile_negative_prompt(self):
        profile = load_catalog()[LTX]
        names = {m.role: m.path.split("/", 1)[1] for m in profile.models}
        params = GraphParams(prompt="p", width=832, height=480, frames=105, seed=1, steps=8, fps=24,
                             with_audio=True, filename_prefix="x", first_image="a.png", last_image="b.png",
                             negative_prompt=profile.defaults.negative_prompt)
        graph = build_graph("ltx25_flf", names, params)
        self.assertEqual(graph["6"]["inputs"]["text"], profile.defaults.negative_prompt)
        no_default = build_graph("ltx25_flf", names, GraphParams(**{**params.__dict__, "negative_prompt": None}))
        self.assertEqual(no_default["6"]["inputs"]["text"], "")

    def test_comfyui_engine_launches_with_profile_flags(self):
        profile = load_profile(DEFAULT_PROFILE_DIR / f"{LTX}.json")
        with tempfile.TemporaryDirectory() as temp:
            engine = ComfyUIEngine(profile, AssetStore(Path(temp) / "assets"), install_dir=temp, port=18190,
                                   python="/opt/comfy/python", revision_reader=None)
            argv = engine.launch_argv()
        self.assertEqual(argv[:2], ["/opt/comfy/python", "main.py"])
        self.assertEqual(argv[-3:], ["--cache-none", "--reserve-vram", "2"])
        self.assertIn("127.0.0.1", argv)


class ModelVerifierCacheTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.catalog = load_catalog(tiny_profile_dir(self.root))
        self.calls = []

    def hasher(self, path):
        self.calls.append(Path(path).name)
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def verifier(self):
        return ModelVerifier(self.root / "models", hasher=self.hasher, cache_path=self.root / "digests.json")

    def test_warm_hashes_once_and_a_restart_reuses_the_cache(self):
        self.assertEqual(self.verifier().warm(self.catalog), {"fake-t2v": None, H3: None})
        self.assertEqual(len(self.calls), 5)
        self.calls.clear()
        self.assertEqual(self.verifier().warm(self.catalog), {"fake-t2v": None, H3: None})
        self.assertEqual(self.calls, [])

    def test_a_changed_file_is_rehashed_and_reported(self):
        self.verifier().warm(self.catalog)
        self.calls.clear()
        lora = self.root / "models" / self.catalog[H3].models[1].path
        stat = lora.stat()
        lora.write_bytes(b"X" * stat.st_size)
        os.utime(lora, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
        verdicts = self.verifier().warm(self.catalog)
        self.assertIn("SHA-256", verdicts[H3])
        self.assertEqual(self.calls, [lora.name])

    def test_a_corrupt_cache_is_ignored(self):
        (self.root / "digests.json").write_text("{not json")
        self.assertEqual(self.verifier().warm(self.catalog)[H3], None)
        self.assertEqual(len(self.calls), 5)
        self.assertEqual(json.loads((self.root / "digests.json").read_text())["schema_version"], 1)


class MediaModeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        FakeTextEngine.instances = []
        FakeComfyUI.built = []
        self.hashes = 0
        comfy = self.root / "ComfyUI"
        (comfy / "models").mkdir(parents=True)

        def hasher(path):
            self.hashes += 1
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()

        profile_dir = tiny_profile_dir(self.root)
        self.config = MediaModeConfig(comfyui_dir=comfy, models_root=self.root / "models", profile_dir=profile_dir,
                                      asset_root=self.root / "assets", comfyui_port=18190)
        self.mode = build_media_mode(
            "unused", "unused", self.root / "out", TEXT_CONFIG, self.config, engine_factory=FakeTextEngine,
            comfyui_factory=FakeComfyUI, verify_async=False, source_commit="b" * 40,
            verifier=ModelVerifier(self.root / "models", hasher=hasher, cache_path=self.root / "digests.json"))
        self.addCleanup(self.mode.manager.shutdown)
        self.manager = self.mode.manager

    def text(self, request_id):
        self.assertEqual(self.manager.submit({"request_id": request_id, "prompt": "hi", "max_new_tokens": 8}),
                         request_id)
        for _ in range(500):
            record = self.manager.get(request_id)
            if record and record["status"] in {"completed", "failed", "cancelled", "deadline_exceeded"}:
                return record
            time.sleep(0.01)
        self.fail(f"text request {request_id} did not finish")

    def media(self, client, request_id, kind="t2v", guide=None):
        request = MediaGenerationRequest(request_id=request_id, kind=kind, config_id=H3, prompt="a red fox in snow",
                                         width=608, height=352, frames=56, seed=1, steps=6, guide=guide)
        return client.submit(request).wait(10)

    def test_asset_cap_and_idle_seconds_reach_the_store_and_queue(self):
        config = MediaModeConfig(comfyui_dir=self.config.comfyui_dir, models_root=self.config.models_root,
                                 profile_dir=self.config.profile_dir, asset_root=self.root / "capped",
                                 comfyui_port=18192, asset_max_total_bytes=4096, idle_seconds=42.0)
        mode = build_media_mode("unused", "unused", self.root / "out2", TEXT_CONFIG, config,
                                engine_factory=FakeTextEngine, comfyui_factory=FakeComfyUI, verify_async=False,
                                source_commit="b" * 40, verifier=ModelVerifier(self.root / "models"))
        self.addCleanup(mode.manager.shutdown)
        self.assertEqual(mode.assets.max_total_bytes, 4096)
        self.assertIs(mode.client.assets, mode.assets)  # the served store is the capped one
        self.assertEqual(mode.manager.queue.idle_seconds, 42.0)

    def test_one_queue_and_supervisor_serve_text_and_media_with_two_switches(self):
        client = self.mode.client
        self.assertIs(client.queue, self.manager.queue)
        self.assertEqual(self.text("text-1")["status"], "completed")
        first = self.media(client, "t2v-1")
        self.assertIsInstance(first, MediaGenerationResult)
        guide = GuideClip(client.put_asset(client.fetch_asset(first.output.asset_id), "video/mp4"))
        second = self.media(client, "extend-1", kind="extend", guide=guide)
        self.assertIsInstance(second, MediaGenerationResult)
        self.assertEqual(self.text("text-2")["status"], "completed")

        supervisor = self.mode.supervisor
        self.assertEqual(supervisor.switch_count, 2)
        switches = [(e.from_profile, e.profile) for e in supervisor.events if e.kind == "switch"]
        self.assertEqual(switches, [(TEXT_PROFILE, H3), (H3, TEXT_PROFILE)])
        self.assertEqual(len(FakeTextEngine.instances), 2)
        self.assertEqual([config_id for config_id, _ in FakeComfyUI.built], [H3])
        options = FakeComfyUI.built[0][1]
        self.assertEqual(options["port"], 18190)
        self.assertEqual(Path(options["python"]), self.root / "ComfyUI" / "venv" / "bin" / "python")
        self.assertEqual(Path(options["models_root"]), self.root / "models")
        engine = self.manager.info()["engine"]
        self.assertEqual(engine["switch_count"], 2)
        self.assertEqual(engine["profile"], TEXT_PROFILE)
        self.assertEqual([(e["from_profile"], e["profile"]) for e in engine["events"] if e["kind"] == "switch"],
                         [(TEXT_PROFILE, H3), (H3, TEXT_PROFILE)])
        # Media jobs never touch the text job ledger and never block the service.
        self.assertEqual(self.manager.status, "ready")
        self.assertIsNone(self.manager.get("t2v-1"))

    def test_fake_media_profiles_run_without_comfyui(self):
        request = MediaGenerationRequest(request_id="fake-1", kind="t2v", config_id="fake-t2v", prompt="p",
                                         width=256, height=256, frames=9, seed=1)
        self.assertIsInstance(self.mode.client.submit(request).wait(10), MediaGenerationResult)
        self.assertEqual(FakeComfyUI.built, [])

    def test_verification_warms_media_models_before_ready(self):
        with patch("inference_lab.web.jobs.verify_model", return_value={"ok": True}), \
                patch("inference_lab.web.jobs.runtime_identity", return_value={"ok": True}):
            self.manager.start_verification()
            self.manager.identity_worker.join(10)
        self.assertEqual(self.hashes, 5)
        info = self.manager.info()
        self.assertTrue(info["ready"])
        self.assertEqual(info["media_models"], {"fake-t2v": "verified", H3: "verified"})
        # Admission reuses the warmed digests: no hashing inside submit.
        self.assertIsInstance(self.media(self.mode.client, "after-warm"), MediaGenerationResult)
        self.assertEqual(self.hashes, 5)

    def test_http_routes_serve_text_and_media_over_one_queue(self):
        server = web_server.DemoHTTPServer(("127.0.0.1", 0),
                                           web_server.handler_for(self.manager, media_client=self.mode.client))
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        client = HttpMediaClient(f"http://127.0.0.1:{server.server_port}")
        self.assertEqual(self.text("text-h1")["status"], "completed")
        self.assertIsInstance(self.media(client, "http-t2v"), MediaGenerationResult)
        self.assertEqual(self.mode.supervisor.switch_count, 1)


class MediaModeCliTests(unittest.TestCase):
    def test_media_needs_resident_mode(self):
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            web_server.main(["--media"])

    def test_media_flag_builds_the_combined_service(self):
        calls = {}

        class Stop(Exception):
            pass

        def fake_build(binary, model, output_root, text_config, config, **options):
            calls["config"] = config
            calls["text_config"] = text_config
            raise Stop()

        with patch.object(web_server, "build_media_mode", fake_build), self.assertRaises(Stop):
            web_server.main(["--execution-mode", "resident", "--media", "--comfyui-dir", "/opt/ComfyUI",
                             "--comfyui-port", "18191", "--resident-config",
                             str(DEFAULT_PROFILE_DIR.parent / "qwen38-27b-q4-gpu40.json")])
        self.assertEqual(calls["config"].comfyui_port, 18191)
        self.assertEqual(calls["config"].comfyui_dir, Path("/opt/ComfyUI"))
        self.assertEqual(calls["text_config"]["runtime"]["gpu_layers"], 40)

    def capture_media_config(self, *extra):
        calls = {}

        class Stop(Exception):
            pass

        def fake_build(binary, model, output_root, text_config, config, **options):
            calls["config"] = config
            raise Stop()

        with patch.object(web_server, "build_media_mode", fake_build), self.assertRaises(Stop):
            web_server.main(["--execution-mode", "resident", "--media", "--comfyui-dir", "/opt/ComfyUI",
                             "--resident-config", str(DEFAULT_PROFILE_DIR.parent / "qwen38-27b-q4-gpu40.json"),
                             *extra])
        return calls["config"]

    def test_asset_cap_and_idle_flags_reach_the_media_config(self):
        config = self.capture_media_config("--asset-max-gb", "2", "--idle-seconds", "30")
        self.assertEqual(config.asset_max_total_bytes, 2 * 1024 ** 3)
        self.assertEqual(config.idle_seconds, 30.0)

    def test_default_asset_cap_is_set_in_the_served_path(self):
        config = self.capture_media_config()
        self.assertEqual(config.asset_max_total_bytes, int(web_server.DEFAULT_ASSET_MAX_GB * 1024 ** 3))

    def test_asset_cap_that_rounds_to_zero_bytes_is_a_cli_error(self):
        for value in ("1e-12", "0", "-1", "nan", "inf", "1e308"):
            with self.subTest(value=value), self.assertRaises(SystemExit), patch("sys.stderr"):
                self.capture_media_config("--asset-max-gb", value)

    def test_factory_refuses_unknown_engine_kinds(self):
        with tempfile.TemporaryDirectory() as temp:
            factory = media_engine_factory(MediaModeConfig(comfyui_dir=Path(temp)), AssetStore(Path(temp) / "a"))

            class Odd:
                engine_kind = "llama-server"
                config_id = "odd"

            with self.assertRaises(Exception):
                factory(Odd())


if __name__ == "__main__":
    unittest.main()
