"""ComfyUIEngine extend (H3) and flf (LTX-2.5) with uploaded input assets, against the fake ComfyUI server."""
import copy
import threading
import unittest

from fake_comfyui import FakeComfyUI, parse_multipart, video_bytes
from test_media_comfyui_engine import (
    COMFY_REV, CONFIG_ID, FLAGS, GGUF_REV, EngineFixture, expected_graph, model,
)

from inference_lab.media import LocalMediaClient, ProfileError, media_validator, parse_profile
from inference_lab.media.comfyui_engine import multipart_body, upload_name
from inference_lab.media.graphs import TEMPLATES
from inference_lab.media_contract import (
    ASSET_NOT_FOUND, ENGINE_ERROR, INVALID_REQUEST, UNSUPPORTED_PARAMETERS, AssetRef, GuideClip,
    InvalidMediaRequest, MediaError, MediaGenerationRequest, MediaGenerationResult,
)
from inference_lab.serving import ResidentSupervisor
from inference_lab.serving.admission import AdmissionQueue

LTX_ID = "comfy-ltx25-flf-test"
GUIDE_FRAMES = 22
# Bytes that would break a naive multipart encoder: CR/LF, NUL, a fake boundary and non-ASCII.
GUIDE_BYTES = b"\x00\x00\x00\x18ftypmp42guide\r\n--boundary\r\n\xff\xfe tail frames"
FIRST_BYTES = b"\x89PNG\r\n\x1a\nfirst frame \x00\xff"
LAST_BYTES = b"\xff\xd8\xff\xe0last frame \r\n\x00"
LIMITS = {"min_side": 256, "max_side": 1280, "side_multiple": 32, "max_pixels": 921600,
          "min_frames": 5, "max_frames": 241, "frames_modulus": 4, "frames_offset": 1,
          "min_steps": 1, "max_steps": 20, "supports_audio": True}


def h3_extend_document(models_root=None):
    model_ = lambda *args: model(*args, models_root=models_root)  # noqa: E731
    return {
        "schema_version": 1, "config_id": CONFIG_ID, "engine_kind": "comfyui",
        "engine": {"name": "ComfyUI", "repository": "comfyanonymous/ComfyUI", "revision": COMFY_REV},
        "custom_nodes": [{"name": "ComfyUI-GGUF", "repository": "city96/ComfyUI-GGUF", "revision": GGUF_REV}],
        "models": [
            model_("diffusion", "diffusion_models/Sulphur-3-Q3_K_M.gguf", "a1" * 32, "gguf"),
            model_("text_encoder", "text_encoders/qwen3vl_h3.safetensors", "b2" * 32),
            model_("vae", "vae/h3_video_vae.safetensors", "c3" * 32),
            model_("audio_vae", "vae/h3_audio_vae.safetensors", "d4" * 32),
            model_("lora", "loras/h3_turbo_8step.safetensors", "e5" * 32),
        ],
        "launch_flags": list(FLAGS), "graph_template": "h3_t2v", "graph_templates": {"extend": "h3_extend"},
        "supported_kinds": ["t2v", "extend"],
        "defaults": {"steps": 8, "fps": 24, "guide_frames": GUIDE_FRAMES},
        "limits": dict(LIMITS),
    }


def ltx_document(models_root=None):
    model_ = lambda *args: model(*args, models_root=models_root)  # noqa: E731
    return {
        "schema_version": 1, "config_id": LTX_ID, "engine_kind": "comfyui",
        "engine": {"name": "ComfyUI", "repository": "comfyanonymous/ComfyUI", "revision": COMFY_REV},
        "custom_nodes": [{"name": "ComfyUI-GGUF", "repository": "city96/ComfyUI-GGUF", "revision": GGUF_REV}],
        "models": [
            model_("diffusion", "diffusion_models/ltx-2.5-distilled-Q3_K_XL.gguf", "a1" * 32, "gguf"),
            model_("text_encoder", "text_encoders/ltx_text_encoder_int8.safetensors", "b2" * 32),
            model_("vae", "vae/ltx_video_vae.safetensors", "c3" * 32),
            model_("audio_vae", "vae/ltx_audio_vae.safetensors", "d4" * 32),
        ],
        "launch_flags": list(FLAGS), "graph_template": "ltx25_flf", "supported_kinds": ["flf"],
        "defaults": {"steps": 8, "fps": 24},
        "limits": {**LIMITS, "frames_modulus": 8, "frames_offset": 1, "min_frames": 9},
    }


def extend_request(guide_ref, request_id="ext-1", at_frame=0, **overrides):
    fields = dict(request_id=request_id, kind="extend", config_id=CONFIG_ID, prompt="a red fox walking in snow",
                  width=832, height=480, frames=57, seed=11, steps=6, guide=GuideClip(guide_ref, at_frame))
    fields.update(overrides)
    return MediaGenerationRequest(**fields)


def flf_request(first_ref, last_ref, request_id="flf-1", **overrides):
    fields = dict(request_id=request_id, kind="flf", config_id=LTX_ID, prompt="a red fox walking in snow",
                  width=832, height=512, frames=25, seed=5, first_image=first_ref, last_image=last_ref)
    fields.update(overrides)
    return MediaGenerationRequest(**fields)


def expected_extend_graph(guide_name, request_id="ext-1", *, at_frame=0, frames=57, seed=11, steps=6,
                          with_audio=True):
    graph = expected_graph(request_id, prompt="a red fox walking in snow", frames=frames, seed=seed, steps=steps,
                           with_audio=with_audio)
    graph["20"] = {"class_type": "LoadVideo", "inputs": {"file": guide_name}}
    graph["21"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["20", 0]}}
    graph["23"] = {"class_type": "ImageFromBatch", "inputs": {"image": ["21", 0], "batch_index": -22, "length": 22}}
    guide = {"positive": ["6", 0], "latent": ["6", 1], "frame_idx": at_frame, "vae": ["3", 0], "image": ["23", 0]}
    if with_audio:
        graph["24"] = {"class_type": "TrimAudioDuration", "inputs": {"audio": ["21", 1], "start_index": -0.916667,
                                                                     "duration": 0.916667}}
        guide.update({"audio_vae": ["4", 0], "audio": ["24", 0]})
    graph["22"] = {"class_type": "MiniMaxH3AddGuide", "inputs": guide}
    graph["10"]["inputs"]["conditioning"] = ["22", 0]
    return graph


def expected_flf_graph(first_name, last_name, request_id="flf-1", *, width=832, height=512, frames=25, seed=5,
                       with_audio=True):
    def guide(base, image, frame_idx, pos, neg, latent):
        load, resize, prep, add = (str(base + i) for i in range(4))
        return {
            load: {"class_type": "LoadImage", "inputs": {"image": image}},
            resize: {"class_type": "ResizeImageMaskNode", "inputs": {
                "input": [load, 0], "resize_type": "scale dimensions", "resize_type.width": width,
                "resize_type.height": height, "resize_type.crop": "center", "scale_method": "nearest-exact"}},
            prep: {"class_type": "LTXVPreprocess", "inputs": {"image": [resize, 0], "img_compression": 18}},
            add: {"class_type": "LTXVAddGuide", "inputs": {
                "positive": pos, "negative": neg, "vae": ["3", 0], "latent": latent, "image": [prep, 0],
                "frame_idx": frame_idx, "strength": 0.7}},
        }

    graph = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "ltx-2.5-distilled-Q3_K_XL.gguf"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "ltx_text_encoder_int8.safetensors",
                                                      "type": "ltxv", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ltx_video_vae.safetensors"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "ltx_audio_vae.safetensors"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": "a red fox walking in snow"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
        "7": {"class_type": "LTXVConditioning", "inputs": {"positive": ["5", 0], "negative": ["6", 0],
                                                            "frame_rate": 24.0}},
        "8": {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": width, "height": height, "length": frames,
                                                                "batch_size": 1}},
        "9": {"class_type": "LTXVEmptyLatentAudio", "inputs": {"frames_number": frames, "frame_rate": 24,
                                                                "batch_size": 1, "audio_vae": ["4", 0]}},
        **guide(30, first_name, 0, ["7", 0], ["7", 1], ["8", 0]),
        **guide(40, last_name, frames - 1, ["33", 0], ["33", 1], ["33", 2]),
        "10": {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["43", 2], "audio_latent": ["9", 0]}},
        "11": {"class_type": "LTXVDualCFGGuider", "inputs": {"model": ["1", 0], "positive": ["43", 0],
                                                              "negative": ["43", 1], "video_cfg": 1.0,
                                                              "audio_cfg": 1.0}},
        "12": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "13": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
        "14": {"class_type": "ManualSigmas", "inputs": {
            "sigmas": "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"}},
        "15": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["12", 0], "guider": ["11", 0],
                                                                  "sampler": ["13", 0], "sigmas": ["14", 0],
                                                                  "latent_image": ["10", 0]}},
        "16": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["15", 0]}},
        "17": {"class_type": "LTXVCropGuides", "inputs": {"positive": ["43", 0], "negative": ["43", 1],
                                                           "latent": ["16", 0]}},
        "18": {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["17", 2], "vae": ["3", 0], "tile_size": 512,
                                                           "overlap": 64, "temporal_size": 64,
                                                           "temporal_overlap": 16}},
        "20": {"class_type": "CreateVideo", "inputs": {"images": ["18", 0], "fps": 24.0}},
        "21": {"class_type": "SaveVideo", "inputs": {"video": ["20", 0],
                                                      "filename_prefix": f"inference-lab/{LTX_ID}/{request_id}",
                                                      "format": "auto", "codec": "auto"}},
    }
    if with_audio:
        graph["19"] = {"class_type": "LTXVAudioVAEDecode", "inputs": {"samples": ["16", 1], "audio_vae": ["4", 0]}}
        graph["20"]["inputs"]["audio"] = ["19", 0]
    return graph


class InputFixture(EngineFixture):
    def setUp(self):
        super().setUp()
        self.profile = parse_profile(h3_extend_document())
        self.guide = self.assets.put(GUIDE_BYTES, "video/mp4")
        self.first = self.assets.put(FIRST_BYTES, "image/png")
        self.last = self.assets.put(LAST_BYTES, "image/jpeg")

    def started(self, fake=None, **kwargs):
        engine, fake = self.make_engine(fake, **kwargs)
        engine.start()
        return engine, fake

    def use_ltx(self, models_root=None):
        self.profile = parse_profile(ltx_document(models_root))


class ProfileTemplateTests(unittest.TestCase):
    def test_per_kind_template_mapping_and_guide_frames(self):
        profile = parse_profile(h3_extend_document())
        self.assertEqual(profile.template_for("t2v"), "h3_t2v")
        self.assertEqual(profile.template_for("extend"), "h3_extend")
        self.assertEqual(profile.defaults.guide_frames, GUIDE_FRAMES)
        hash(profile)  # still an immutable value
        plain = parse_profile(ltx_document())
        self.assertEqual((plain.template_for("flf"), plain.defaults.guide_frames), ("ltx25_flf", None))

    def test_bad_mapping_or_guide_frames_fail_closed(self):
        cases = {
            "kind not supported": lambda d: d["graph_templates"].update(flf="ltx25_flf"),
            "not a mapping": lambda d: d.update(graph_templates=["h3_extend"]),
            "bad template id": lambda d: d["graph_templates"].update(extend="../x"),
            "guide_frames zero": lambda d: d["defaults"].update(guide_frames=0),
            "guide_frames not int": lambda d: d["defaults"].update(guide_frames="22"),
        }
        for name, mutate in cases.items():
            with self.subTest(name):
                data = copy.deepcopy(h3_extend_document())
                mutate(data)
                with self.assertRaises(ProfileError):
                    parse_profile(data)

    def test_templates_declare_their_kinds(self):
        self.assertEqual(TEMPLATES["h3_extend"].kinds, frozenset({"extend"}))
        self.assertEqual(TEMPLATES["ltx25_flf"].kinds, frozenset({"flf"}))

    def test_upload_names_are_derived_from_the_asset_sha256(self):
        hex_ = "ab" * 32
        self.assertEqual(upload_name(AssetRef("sha256:" + hex_, "video/mp4")), f"inference-lab-{hex_}.mp4")
        self.assertEqual(upload_name(AssetRef("sha256:" + hex_, "image/png")), f"inference-lab-{hex_}.png")
        self.assertEqual(upload_name(AssetRef("sha256:" + hex_, "image/jpeg")), f"inference-lab-{hex_}.jpg")

    def test_multipart_body_round_trips_binary_data(self):
        body, content_type = multipart_body({"type": "input", "overwrite": "true"}, "image", "x.mp4", GUIDE_BYTES,
                                            "video/mp4")
        fields = parse_multipart(content_type, body)
        self.assertEqual(fields["image"]["data"], GUIDE_BYTES)
        self.assertEqual(fields["image"]["filename"], "x.mp4")
        self.assertEqual(fields["overwrite"]["data"], b"true")


class ExtendTests(InputFixture, unittest.TestCase):
    def test_extend_uploads_guide_clip_and_anchors_it_at_frame(self):
        engine, fake = self.started()
        name = f"inference-lab-{self.guide.sha256}.mp4"
        engine.run(extend_request(self.guide), threading.Event())
        engine.run(extend_request(self.guide, "ext-2", at_frame=8, with_audio=False), threading.Event())
        self.assertEqual(fake.prompts[0]["prompt"], expected_extend_graph(name))
        self.assertEqual(fake.prompts[1]["prompt"], expected_extend_graph(name, "ext-2", at_frame=8,
                                                                          with_audio=False))
        self.assertEqual(fake.uploads[0], {"name": name, "type": "input", "subfolder": "", "overwrite": "true",
                                           "content_type": "video/mp4", "data": GUIDE_BYTES})
        self.assertEqual(len(fake.uploads), 2)  # uploaded per job, same deterministic name
        self.assertEqual(fake.inputs, {name: GUIDE_BYTES})

    def test_t2v_on_the_same_profile_still_uses_the_t2v_template_without_uploads(self):
        engine, fake = self.started()
        t2v = MediaGenerationRequest(request_id="h3-1", kind="t2v", config_id=CONFIG_ID, prompt="a red fox in snow",
                                     width=832, height=480, frames=21, seed=7, steps=6)
        engine.run(t2v, threading.Event())
        self.assertEqual(fake.prompts[0]["prompt"], expected_graph())
        self.assertEqual(fake.uploads, [])

    def test_evidence_records_input_assets_and_uploaded_names(self):
        engine, _ = self.started()
        result = engine.run(extend_request(self.guide), threading.Event())
        fields = self.evidence(result.evidence_sha256)["fields"]
        self.assertEqual(fields["graph_template"], "h3_extend")
        self.assertEqual(fields["input_asset_ids"], [self.guide.asset_id])
        self.assertEqual(fields["input_uploads"], [{"role": "guide", "asset_id": self.guide.asset_id,
                                                    "media_type": "video/mp4",
                                                    "uploaded_name": f"inference-lab-{self.guide.sha256}.mp4"}])

    def test_asset_missing_at_run_time_fails_before_submit(self):
        engine, fake = self.started()
        absent = AssetRef("sha256:" + "7" * 64, "video/mp4")
        with self.assertRaises(MediaError) as caught:
            engine.run(extend_request(absent), threading.Event())
        self.assertEqual(caught.exception.code, ASSET_NOT_FOUND)
        self.assertEqual((fake.uploads, fake.prompts), ([], []))

    def test_stored_type_mismatch_at_run_time_fails_before_upload(self):
        engine, fake = self.started()
        as_video = AssetRef(self.first.asset_id, "video/mp4")  # bytes were stored as image/png
        with self.assertRaises(MediaError) as caught:
            engine.run(extend_request(as_video), threading.Event())
        self.assertEqual(caught.exception.code, INVALID_REQUEST)
        self.assertEqual((fake.uploads, fake.prompts), ([], []))

    def test_upload_refused_is_engine_error_and_nothing_is_queued(self):
        engine, fake = self.started(FakeComfyUI(upload_status=500))
        with self.assertRaises(MediaError) as caught:
            engine.run(extend_request(self.guide), threading.Event())
        self.assertEqual(caught.exception.code, ENGINE_ERROR)
        self.assertEqual(len(fake.uploads), 1)
        self.assertEqual(fake.prompts, [])
        self.assertIn("upload HTTP 500", engine.last_evidence_path.read_text())

    def test_kind_without_a_template_is_unsupported(self):
        engine, fake = self.started()
        with self.assertRaises(MediaError) as caught:
            engine.run(flf_request(self.first, self.last, config_id=CONFIG_ID), threading.Event())
        self.assertEqual(caught.exception.code, UNSUPPORTED_PARAMETERS)
        self.assertEqual((fake.uploads, fake.prompts), ([], []))


class FlfTests(InputFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.use_ltx()

    def test_flf_uploads_both_images_and_places_first_at_0_and_last_at_final_frame(self):
        engine, fake = self.started()
        first = f"inference-lab-{self.first.sha256}.png"
        last = f"inference-lab-{self.last.sha256}.jpg"
        engine.run(flf_request(self.first, self.last), threading.Event())
        engine.run(flf_request(self.first, self.last, "flf-2", frames=49, width=512, height=832, seed=3,
                               with_audio=False), threading.Event())
        self.assertEqual(fake.prompts[0]["prompt"], expected_flf_graph(first, last))
        self.assertEqual(fake.prompts[1]["prompt"], expected_flf_graph(first, last, "flf-2", frames=49, width=512,
                                                                       height=832, seed=3, with_audio=False))
        self.assertEqual(fake.prompts[1]["prompt"]["43"]["inputs"]["frame_idx"], 48)
        self.assertEqual([(u["name"], u["content_type"], u["data"], u["type"], u["overwrite"])
                          for u in fake.uploads[:2]],
                         [(first, "image/png", FIRST_BYTES, "input", "true"),
                          (last, "image/jpeg", LAST_BYTES, "input", "true")])
        self.assertEqual(fake.inputs, {first: FIRST_BYTES, last: LAST_BYTES})

    def test_flf_result_and_evidence(self):
        engine, fake = self.started()
        result = engine.run(flf_request(self.first, self.last), threading.Event())
        self.assertEqual(self.assets.fetch(result.output.asset_id), video_bytes(next(iter(fake.jobs))))
        self.assertEqual(fake.views[0]["subfolder"], f"inference-lab/{LTX_ID}")
        fields = self.evidence(result.evidence_sha256)["fields"]
        self.assertEqual(fields["graph_template"], "ltx25_flf")
        self.assertEqual(fields["input_asset_ids"], [self.first.asset_id, self.last.asset_id])
        self.assertEqual([(u["role"], u["asset_id"], u["uploaded_name"]) for u in fields["input_uploads"]],
                         [("first_image", self.first.asset_id, f"inference-lab-{self.first.sha256}.png"),
                          ("last_image", self.last.asset_id, f"inference-lab-{self.last.sha256}.jpg")])


class ContractInputTests(unittest.TestCase):
    """Missing or declared-wrong-type inputs never reach admission: ``invalid_request`` on construction."""

    def test_missing_or_wrong_type_inputs_are_invalid_request(self):
        video = AssetRef("sha256:" + "1" * 64, "video/mp4")
        image = AssetRef("sha256:" + "2" * 64, "image/png")
        cases = {
            "extend without guide": lambda: extend_request(video, guide=None),
            "flf without last image": lambda: flf_request(image, None),
            "guide is an image": lambda: GuideClip(image),
            "first image is a video": lambda: flf_request(video, image),
        }
        for name, build in cases.items():
            with self.subTest(name), self.assertRaises(InvalidMediaRequest):
                build()


class AdmissionInputTests(InputFixture, unittest.TestCase):
    """Validation runs in ``submit``: nothing is queued, uploaded or started."""

    def make_client(self, fake, *, ltx=False):
        models_root = self.tmp / "models"
        if ltx:
            self.use_ltx(models_root)
        else:
            self.profile = parse_profile(h3_extend_document(models_root))
        engines = []

        def factory(profile):
            engine, _ = self.make_engine(fake)
            engines.append(engine)
            return engine

        supervisor = ResidentSupervisor(factory, default_profile=self.profile)
        validator = media_validator({self.profile.config_id: self.profile}, models_root=models_root,
                                    asset_ref=self.assets.ref)
        queue = AdmissionQueue(supervisor, context_size=64, max_queue=4, media_validator=validator)
        self.addCleanup(queue.shutdown, stop_engine=True)
        return LocalMediaClient(queue, self.assets), engines

    def assert_rejected(self, client, fake, request, code):
        with self.assertRaises(MediaError) as caught:
            client.submit(request)
        self.assertEqual(caught.exception.code, code)
        self.assertEqual((fake.launches, fake.uploads, fake.prompts), ([], [], []))

    def test_extend_end_to_end_through_local_client(self):
        fake = FakeComfyUI()
        client, engines = self.make_client(fake)
        outcome = client.submit(extend_request(self.guide, "e2e-ext")).wait(10)
        self.assertIsInstance(outcome, MediaGenerationResult, outcome)
        name = f"inference-lab-{self.guide.sha256}.mp4"
        self.assertEqual(fake.prompts[0]["prompt"], expected_extend_graph(name, "e2e-ext"))
        self.assertEqual(fake.inputs, {name: GUIDE_BYTES})
        self.assertEqual(client.fetch_asset(outcome.output.asset_id), video_bytes(next(iter(fake.jobs))))
        self.assertFalse(self.assets.is_pinned(self.guide.asset_id))  # unpinned once terminal
        self.assertEqual(len(engines), 1)

    def test_flf_end_to_end_through_local_client(self):
        fake = FakeComfyUI()
        client, _ = self.make_client(fake, ltx=True)
        outcome = client.submit(flf_request(self.first, self.last, "e2e-flf")).wait(10)
        self.assertIsInstance(outcome, MediaGenerationResult, outcome)
        first = f"inference-lab-{self.first.sha256}.png"
        last = f"inference-lab-{self.last.sha256}.jpg"
        self.assertEqual(fake.prompts[0]["prompt"], expected_flf_graph(first, last, "e2e-flf"))
        self.assertEqual(fake.inputs, {first: FIRST_BYTES, last: LAST_BYTES})

    def test_missing_input_asset_is_rejected_before_queueing(self):
        fake = FakeComfyUI()
        client, _ = self.make_client(fake)
        absent = AssetRef("sha256:" + "7" * 64, "video/mp4")
        self.assert_rejected(client, fake, extend_request(absent), ASSET_NOT_FOUND)

    def test_input_stored_under_another_type_is_rejected_before_queueing(self):
        fake = FakeComfyUI()
        client, _ = self.make_client(fake, ltx=True)
        video_as_image = AssetRef(self.guide.asset_id, "image/png")  # bytes were stored as video/mp4
        self.assert_rejected(client, fake, flf_request(self.first, video_as_image), INVALID_REQUEST)
        png_as_jpeg = AssetRef(self.first.asset_id, "image/jpeg")
        self.assert_rejected(client, fake, flf_request(png_as_jpeg, self.last), INVALID_REQUEST)

    def test_guide_that_does_not_fit_or_unserved_kind_is_unsupported(self):
        fake = FakeComfyUI()
        client, _ = self.make_client(fake)
        self.assert_rejected(client, fake, extend_request(self.guide, at_frame=40), UNSUPPORTED_PARAMETERS)
        self.assert_rejected(client, fake, flf_request(self.first, self.last, config_id=CONFIG_ID),
                             UNSUPPORTED_PARAMETERS)


if __name__ == "__main__":
    unittest.main()
