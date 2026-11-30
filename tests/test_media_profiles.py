"""Engine profiles load from pinned JSON and fail closed on any bad pin."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from inference_lab.media import EngineProfile, ProfileError, load_catalog, load_profile, parse_profile
from inference_lab.media.profiles import DEFAULT_PROFILE_DIR

REV = "0123456789abcdef0123456789abcdef01234567"
SHA = "ab" * 32


def h3_shaped_profile():
    """Shape of a real ComfyUI profile (H3/LTX live in #54); hashes here are placeholders."""
    return {
        "schema_version": 1,
        "config_id": "comfy-shape-t2v",
        "engine_kind": "comfyui",
        "engine": {"name": "ComfyUI", "repository": "comfyanonymous/ComfyUI", "revision": REV},
        "custom_nodes": [{"name": "ComfyUI-GGUF", "repository": "city96/ComfyUI-GGUF", "revision": "f" * 40}],
        "models": [
            {"role": "diffusion", "repository": "owner/video-GGUF", "revision": REV,
             "filename": "quant/model-Q3_K_M.gguf", "path": "unet/model-Q3_K_M.gguf",
             "size_bytes": 9_000_000_000, "sha256": SHA, "format": "gguf", "license": "other"},
            {"role": "text_encoder", "repository": "owner/encoders", "revision": REV,
             "filename": "split_files/text_encoders/enc_int8.safetensors",
             "path": "text_encoders/enc_int8.safetensors", "size_bytes": 1234, "sha256": "cd" * 32,
             "format": "safetensors"},
        ],
        "launch_flags": ["--cache-none", "--reserve-vram", "2"],
        "graph_template": "h3_t2v_chain",
        "supported_kinds": ["t2v", "extend"],
        "defaults": {"steps": 8, "fps": 24},
        "limits": {"min_side": 256, "max_side": 1280, "side_multiple": 32, "max_pixels": 921600,
                   "min_frames": 9, "max_frames": 241, "frames_modulus": 8, "frames_offset": 1,
                   "min_steps": 4, "max_steps": 12, "supports_audio": True},
        "license": "minimax-h3",
    }


class ProfileLoadingTests(unittest.TestCase):
    def test_comfyui_profile_with_custom_nodes_gguf_safetensors_and_flags(self):
        profile = parse_profile(h3_shaped_profile())
        self.assertIsInstance(profile, EngineProfile)
        self.assertEqual(profile.engine.revision, REV)
        self.assertEqual([n.name for n in profile.custom_nodes], ["ComfyUI-GGUF"])
        self.assertEqual([m.format for m in profile.models], ["gguf", "safetensors"])
        self.assertEqual(profile.launch_flags, ("--cache-none", "--reserve-vram", "2"))
        self.assertEqual(profile.supported_kinds, frozenset({"t2v", "extend"}))
        self.assertEqual((profile.limits.frames_modulus, profile.limits.frames_offset), (8, 1))
        hash(profile)  # profiles are immutable values

    def test_allowed_sizes_alternative_to_side_range(self):
        data = h3_shaped_profile()
        for key in ("min_side", "max_side", "side_multiple"):
            del data["limits"][key]
        data["limits"]["allowed_sizes"] = [[832, 480], [480, 832]]
        profile = parse_profile(data)
        self.assertIsNone(profile.limits.size_problem(832, 480))
        self.assertIsNotNone(profile.limits.size_problem(512, 512))

    def test_missing_or_malformed_pins_are_rejected(self):
        def drop(*path):
            def mutate(d):
                for key in path[:-1]:
                    d = d[key]
                del d[path[-1]]
            return mutate

        def put(value, *path):
            def mutate(d):
                for key in path[:-1]:
                    d = d[key]
                d[path[-1]] = value
            return mutate

        cases = {
            "no engine": drop("engine"),
            "no engine revision": drop("engine", "revision"),
            "short engine revision": put("abc123", "engine", "revision"),
            "branch as revision": put("master", "engine", "revision"),
            "uppercase revision": put(REV.upper(), "engine", "revision"),
            "bad custom node revision": put("1" * 39, "custom_nodes", 0, "revision"),
            "no model sha": drop("models", 0, "sha256"),
            "short model sha": put("ab" * 31, "models", 0, "sha256"),
            "no model revision": drop("models", 1, "revision"),
            "model revision not hex": put("z" * 40, "models", 0, "revision"),
            "no model size": drop("models", 0, "size_bytes"),
            "zero model size": put(0, "models", 0, "size_bytes"),
            "bool model size": put(True, "models", 0, "size_bytes"),
            "bad repository": put("not-a-repo", "models", 0, "repository"),
            "absolute model path": put("/etc/model.gguf", "models", 0, "path"),
            "escaping model path": put("../model.gguf", "models", 0, "path"),
            "format mismatch": put("safetensors", "models", 0, "format"),
            "no models for comfyui": put([], "models"),
            "unknown key": put(1, "extra"),
            "unknown model key": put("x", "models", 0, "url"),
            "schema version": put(2, "schema_version"),
            "engine kind": put("diffusers", "engine_kind"),
            "flag with space": put(["--reserve-vram 2"], "launch_flags"),
            "no graph template": put(None, "graph_template"),
            "reserved kind": put(["i2v"], "supported_kinds"),
            "empty kinds": put([], "supported_kinds"),
            "frame offset >= modulus": put(8, "limits", "frames_offset"),
            "max below min frames": put(5, "limits", "max_frames"),
            "both size styles": put([[832, 480]], "limits", "allowed_sizes"),
            "default steps outside limits": put(20, "defaults", "steps"),
            "missing limits key": drop("limits", "supports_audio"),
            "bad config id": put("../h3", "config_id"),
        }
        for name, mutate in cases.items():
            with self.subTest(name):
                data = copy.deepcopy(h3_shaped_profile())
                mutate(data)
                with self.assertRaises(ProfileError):
                    parse_profile(data)

    def test_load_profile_requires_matching_file_name_and_valid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "comfy-shape-t2v.json"
            good.write_text(json.dumps(h3_shaped_profile()))
            self.assertEqual(load_profile(good).config_id, "comfy-shape-t2v")
            renamed = Path(tmp) / "other.json"
            renamed.write_text(json.dumps(h3_shaped_profile()))
            with self.assertRaises(ProfileError):
                load_profile(renamed)
            broken = Path(tmp) / "broken.json"
            broken.write_text("{")
            with self.assertRaises(ProfileError):
                load_profile(broken)

    def test_catalog_fails_closed_if_any_profile_is_bad(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "comfy-shape-t2v.json").write_text(json.dumps(h3_shaped_profile()))
            self.assertEqual(set(load_catalog(tmp)), {"comfy-shape-t2v"})
            bad = h3_shaped_profile()
            bad["config_id"] = "bad"
            bad["engine"]["revision"] = "HEAD"
            (Path(tmp) / "bad.json").write_text(json.dumps(bad))
            with self.assertRaises(ProfileError):
                load_catalog(tmp)
        with self.assertRaises(ProfileError):
            load_catalog(Path(tmp) / "missing")

    def test_repository_catalog_has_fake_profile(self):
        catalog = load_catalog(DEFAULT_PROFILE_DIR)
        fake = catalog["fake-t2v"]
        self.assertEqual(fake.engine_kind, "fake-media")
        self.assertEqual(fake.models, ())
        self.assertEqual(fake.supported_kinds, frozenset({"t2v", "extend", "flf"}))


if __name__ == "__main__":
    unittest.main()
