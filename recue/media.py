"""Prepare images and uniformly sampled video frames."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .assets import model_profile

SYSTEM = "You are a helpful assistant."
LLAVA_SYSTEM = (
    "A chat between a curious human and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the human's questions."
)


def processor_for(model, profile):
    from transformers import AutoProcessor, AutoTokenizer

    if profile["model_type"] == "qwen3_vl":
        from transformers import Qwen2VLImageProcessor, Qwen2VLProcessor
        from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor

        config = json.loads((Path(model) / "preprocessor_config.json").read_text())
        image_processor = Qwen2VLImageProcessor(
            patch_size=config["patch_size"],
            temporal_patch_size=config["temporal_patch_size"],
            merge_size=config["merge_size"],
            image_mean=config["image_mean"],
            image_std=config["image_std"],
            min_pixels=65536,
            max_pixels=profile["max_pixels"],
        )
        return Qwen2VLProcessor(
            image_processor=image_processor,
            tokenizer=AutoTokenizer.from_pretrained(model, local_files_only=True),
            video_processor=Qwen2VLVideoProcessor(),
        )
    options = (
        {"use_fast": False}
        if profile["model_type"] == "llava_next"
        else {"max_pixels": profile["max_pixels"]}
    )
    return AutoProcessor.from_pretrained(model, local_files_only=True, **options)


def sample_frames(path, count=32):
    from decord import VideoReader, cpu

    reader = VideoReader(str(path), ctx=cpu(0), num_threads=1)
    total, rate = len(reader), float(reader.get_avg_fps())
    count = min(count, total)
    count -= count % 2
    if count < 2 or rate <= 0:
        raise ValueError("The video must contain at least two frames and a valid frame rate")
    indices = np.linspace(0, total - 1, count).round().astype(int).tolist()
    frames = reader.get_batch(indices).asnumpy()
    metadata = dict(total_num_frames=total, fps=rate, frames_indices=indices)
    sampled_fps = rate * (count - 1) / (indices[-1] - indices[0])
    return frames, sampled_fps, metadata


def storyboard(frames):
    from PIL import ImageDraw, ImageOps

    canvas = Image.new("RGB", (672, 672), "white")
    draw = ImageDraw.Draw(canvas)
    for i, frame in enumerate(frames[np.linspace(0, len(frames) - 1, 4).round().astype(int)]):
        tile = ImageOps.contain(Image.fromarray(frame), (336, 312))
        x, y = (i % 2) * 336, (i // 2) * 336
        canvas.paste(tile, (x + (336 - tile.width) // 2, y + 24 + (312 - tile.height) // 2))
        draw.text((x + 4, y + 4), f"Frame {i + 1}", fill="black")
    return canvas


class Inputs:
    def __init__(self, model):
        self.model = str(model)
        _, self.profile = model_profile(model)
        self.processor = processor_for(self.model, self.profile)
        self.video_processor = None

    def __call__(self, case):
        if case.get("prepared_inputs"):
            from .assets import digest

            path = Path(case["prepared_inputs"])
            if case.get("prepared_sha256") and digest(path) != case["prepared_sha256"]:
                raise ValueError("Prepared-input checksum mismatch")
            return torch.load(path, map_location="cpu", weights_only=True)
        prompt = case["prompt"]
        processor = self.processor
        model_type = self.profile["model_type"]
        if case.get("video"):
            frames, fps, metadata = sample_frames(case["video"])
            if model_type == "llava_next":
                image = storyboard(frames)
                prompt = (
                    "These are four chronological video frames, ordered left to right and top to bottom. "
                    + prompt
                )
            else:
                if model_type == "qwen3_vl":
                    return self.qwen3_video(frames, metadata, case)
                messages = [
                    {"role": "system", "content": SYSTEM},
                    {
                        "role": "user",
                        "content": [
                            {"type": "video", "video": str(case["video"])},
                            {"type": "text", "text": prompt},
                        ],
                    },
                ]
                text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                values = dict(
                    processor(
                        text=[text],
                        videos=[frames],
                        do_sample_frames=False,
                        fps=fps,
                        return_tensors="pt",
                    )
                )
                if "second_per_grid_ts" in values:
                    values["second_per_grid_ts"] = torch.as_tensor(
                        values["second_per_grid_ts"], dtype=torch.float32
                    )
                return values
        else:
            with Image.open(case["image"]) as source:
                image = source.convert("RGB")
        if model_type == "llava_next":
            content = [{"type": "image"}, {"type": "text", "text": prompt}]
            text = processor.apply_chat_template(
                [
                    {"role": "system", "content": [{"type": "text", "text": LLAVA_SYSTEM}]},
                    {"role": "user", "content": content},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            text = (
                f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"
                f"<|vision_start|><|image_pad|><|vision_end|>{prompt}<|im_end|>\n<|im_start|>assistant\n"
            )
        return processor(text=[text], images=[image], return_tensors="pt")

    def qwen3_video(self, frames, metadata, case):
        from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor

        if self.video_processor is None:
            config = json.loads((Path(self.model) / "config.json").read_text())["vision_config"]
            self.video_processor = Qwen2VLVideoProcessor(
                patch_size=config["patch_size"],
                temporal_patch_size=config["temporal_patch_size"],
                merge_size=config["spatial_merge_size"],
                min_pixels=4096,
                max_pixels=512 * 32**2,
                image_mean=(0.5, 0.5, 0.5),
                image_std=(0.5, 0.5, 0.5),
            )
        processor = self.video_processor
        values = dict(
            processor(
                videos=[frames],
                do_sample_frames=False,
                input_data_format="channels_last",
                return_tensors="pt",
            )
        )
        steps, height, width = values["video_grid_thw"][0].tolist()
        per_step = height * width // processor.merge_size**2
        stride = processor.temporal_patch_size
        indices = metadata["frames_indices"]
        if steps * stride != len(indices):
            raise ValueError("Temporal patches do not match the sampled frames")
        spans = []
        for i in range(steps):
            start, end = indices[i * stride], indices[(i + 1) * stride - 1]
            timestamp = (start + end) / (2 * metadata["fps"])
            spans.append(
                f"<{timestamp:.1f} seconds><|vision_start|>"
                + "<|video_pad|>" * per_step
                + "<|vision_end|>"
            )
        tokenizer = self.processor.tokenizer
        text = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": str(case["video"])},
                        {"type": "text", "text": case["prompt"]},
                    ],
                },
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        placeholder = "<|vision_start|><|video_pad|><|vision_end|>"
        if text.count(placeholder) != 1:
            raise ValueError("Expected one video placeholder")
        values.update(tokenizer(text.replace(placeholder, "".join(spans)), return_tensors="pt"))
        return values
