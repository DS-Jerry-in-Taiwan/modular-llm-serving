"""MiniMax H3 (Sulphur-3) graphs, derived from the official ``video_minimax_h3_t2v`` template.

The diffusion model is loaded from GGUF through ComfyUI-GGUF's
``UnetLoaderGGUF`` (``UNETLoader`` for safetensors); an optional turbo LoRA
is applied model-only.  Audio is decoded and muxed only when requested.
"""
from __future__ import annotations

from typing import Any, Mapping

#: The SaveVideo node; its history output is the result video.
OUTPUT_NODE = "15"
LORA_STRENGTH = 1.0


def build_h3_t2v(models: Mapping[str, str], params: Any) -> dict[str, Any]:
    diffusion = models["diffusion"]
    if diffusion.endswith(".gguf"):
        unet = {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": diffusion}}
    else:
        unet = {"class_type": "UNETLoader", "inputs": {"unet_name": diffusion, "weight_dtype": "default"}}
    graph: dict[str, Any] = {
        "1": unet,
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": models["text_encoder"], "type": "minimax",
                                                      "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": models["vae"]}},
        "6": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
            "clip": ["2", 0], "vae": ["3", 0], "prompt": params.prompt,
            "width": params.width, "height": params.height, "length": params.frames}},
        "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": params.seed}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "11": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["7", 0], "guider": ["10", 0], "sampler": ["8", 0],
            "sigmas": ["9", 0], "latent_image": ["6", 1]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
    }
    model = ["1", 0]
    if "lora" in models:
        graph["5"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["1", 0], "lora_name": models["lora"], "strength_model": LORA_STRENGTH}}
        model = ["5", 0]
    graph["9"] = {"class_type": "BasicScheduler", "inputs": {"model": model, "scheduler": "simple",
                                                             "steps": params.steps, "denoise": 1.0}}
    graph["10"] = {"class_type": "BasicGuider", "inputs": {"model": model, "conditioning": ["6", 0]}}
    video_inputs: dict[str, Any] = {"images": ["12", 0], "fps": params.fps}
    if params.with_audio:
        graph["4"] = {"class_type": "VAELoader", "inputs": {"vae_name": models["audio_vae"]}}
        graph["13"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}}
        video_inputs["audio"] = ["13", 0]
    graph["14"] = {"class_type": "CreateVideo", "inputs": video_inputs}
    graph[OUTPUT_NODE] = {"class_type": "SaveVideo", "inputs": {
        "video": ["14", 0], "filename_prefix": params.filename_prefix, "format": "mp4", "codec": "h264"}}
    return graph


H3_T2V = dict(
    name="h3_t2v",
    kinds=frozenset({"t2v"}),
    required_roles=frozenset({"diffusion", "text_encoder", "vae", "audio_vae"}),
    optional_roles=frozenset({"lora"}),
    output_node=OUTPUT_NODE,
    build=build_h3_t2v,
)
