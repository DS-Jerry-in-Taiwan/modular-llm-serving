"""LTX-2.5 (distilled) graphs, derived from the official ``video_ltx2_5`` FLF2V template.

``ltx25_flf`` is one 8-sigma distilled stage at full resolution with synced
audio latents.  The first image is anchored at frame 0 and the last image at
the final frame index (``frames - 1``) with ``LTXVAddGuide`` at strength 0.7;
each image is loaded from ComfyUI's input folder (``LoadImage``), resized to
the request size (centre crop) and preprocessed like the template.  The guide
latents are cropped off again (``LTXVCropGuides``) before a tiled VAE decode.
The distilled model uses a fixed sigma schedule, so the request's step count
does not change the graph; profile limits pin it.  The diffusion model is
loaded from GGUF through ComfyUI-GGUF's ``UnetLoaderGGUF`` (``UNETLoader``
for safetensors).  The audio latent is always sampled (the model is
audio-video); it is decoded and muxed only when audio is requested.
"""
from __future__ import annotations

from typing import Any, Mapping

#: The SaveVideo node; its history output is the result video.
OUTPUT_NODE = "21"
STAGE1_SIGMAS = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
GUIDE_STRENGTH = 0.7
IMAGE_COMPRESSION = 18
#: Negative conditioning text when the profile sets none (``defaults.negative_prompt``).
NEGATIVE_PROMPT = ""


def _guide(graph: dict[str, Any], base: int, image_name: str, frame_idx: int, params: Any,
           pos: list, neg: list, latent: list) -> tuple[list, list, list]:
    load, resize, prep, guide = (str(base + i) for i in range(4))
    graph[load] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
    graph[resize] = {"class_type": "ResizeImageMaskNode", "inputs": {
        "input": [load, 0], "resize_type": "scale dimensions", "resize_type.width": params.width,
        "resize_type.height": params.height, "resize_type.crop": "center", "scale_method": "nearest-exact"}}
    graph[prep] = {"class_type": "LTXVPreprocess", "inputs": {"image": [resize, 0],
                                                              "img_compression": IMAGE_COMPRESSION}}
    graph[guide] = {"class_type": "LTXVAddGuide", "inputs": {
        "positive": pos, "negative": neg, "vae": ["3", 0], "latent": latent, "image": [prep, 0],
        "frame_idx": frame_idx, "strength": GUIDE_STRENGTH}}
    return [guide, 0], [guide, 1], [guide, 2]


def build_ltx25_flf(models: Mapping[str, str], params: Any) -> dict[str, Any]:
    if not params.first_image or not params.last_image:
        raise ValueError("ltx25_flf needs uploaded first and last images")
    diffusion = models["diffusion"]
    if diffusion.endswith(".gguf"):
        unet = {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": diffusion}}
    else:
        unet = {"class_type": "UNETLoader", "inputs": {"unet_name": diffusion, "weight_dtype": "default"}}
    graph: dict[str, Any] = {
        "1": unet,
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": models["text_encoder"], "type": "ltxv",
                                                      "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": models["vae"]}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": models["audio_vae"]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": params.prompt}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": params.negative_prompt or NEGATIVE_PROMPT}},
        "7": {"class_type": "LTXVConditioning", "inputs": {"positive": ["5", 0], "negative": ["6", 0],
                                                            "frame_rate": float(params.fps)}},
        "8": {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": params.width, "height": params.height,
                                                                "length": params.frames, "batch_size": 1}},
        "9": {"class_type": "LTXVEmptyLatentAudio", "inputs": {"frames_number": params.frames,
                                                                "frame_rate": params.fps, "batch_size": 1,
                                                                "audio_vae": ["4", 0]}},
    }
    pos, neg, latent = ["7", 0], ["7", 1], ["8", 0]
    pos, neg, latent = _guide(graph, 30, params.first_image, 0, params, pos, neg, latent)
    pos, neg, latent = _guide(graph, 40, params.last_image, params.frames - 1, params, pos, neg, latent)
    graph.update({
        "10": {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": latent, "audio_latent": ["9", 0]}},
        "11": {"class_type": "LTXVDualCFGGuider", "inputs": {"model": ["1", 0], "positive": pos, "negative": neg,
                                                              "video_cfg": 1.0, "audio_cfg": 1.0}},
        "12": {"class_type": "RandomNoise", "inputs": {"noise_seed": params.seed}},
        "13": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
        "14": {"class_type": "ManualSigmas", "inputs": {"sigmas": STAGE1_SIGMAS}},
        "15": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["12", 0], "guider": ["11", 0], "sampler": ["13", 0], "sigmas": ["14", 0],
            "latent_image": ["10", 0]}},
        "16": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["15", 0]}},
        "17": {"class_type": "LTXVCropGuides", "inputs": {"positive": pos, "negative": neg, "latent": ["16", 0]}},
        "18": {"class_type": "VAEDecodeTiled", "inputs": {
            "samples": ["17", 2], "vae": ["3", 0], "tile_size": 512, "overlap": 64,
            "temporal_size": 64, "temporal_overlap": 16}},
    })
    video_inputs: dict[str, Any] = {"images": ["18", 0], "fps": float(params.fps)}
    if params.with_audio:
        graph["19"] = {"class_type": "LTXVAudioVAEDecode", "inputs": {"samples": ["16", 1], "audio_vae": ["4", 0]}}
        video_inputs["audio"] = ["19", 0]
    graph["20"] = {"class_type": "CreateVideo", "inputs": video_inputs}
    graph[OUTPUT_NODE] = {"class_type": "SaveVideo", "inputs": {
        "video": ["20", 0], "filename_prefix": params.filename_prefix, "format": "auto", "codec": "auto"}}
    return graph


LTX25_FLF = dict(
    name="ltx25_flf",
    kinds=frozenset({"flf"}),
    required_roles=frozenset({"diffusion", "text_encoder", "vae", "audio_vae"}),
    optional_roles=frozenset(),
    output_node=OUTPUT_NODE,
    build=build_ltx25_flf,
)
