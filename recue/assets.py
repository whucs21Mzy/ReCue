"""Load the predictor, prediction bank, and calibrated tree weights."""

import gzip
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def profiles():
    return json.loads((ROOT / "profiles.json").read_text())


def model_profile(model):
    config = json.loads((Path(model) / "config.json").read_text())
    text = config.get("text_config", config)
    matches = [
        (name, profile)
        for name, profile in profiles().items()
        if profile["model_type"] == config.get("model_type")
        and profile["hidden_size"] == text.get("hidden_size")
        and profile["vocab_size"] == text.get("vocab_size")
    ]
    if len(matches) != 1:
        raise ValueError("No ReCue profile matches this target checkpoint")
    return matches[0]


def load_assets(model):
    name, profile = model_profile(model)
    folder = ROOT / "resources" / name
    for filename, expected in profile["files"].items():
        if digest(folder / filename) != expected:
            raise ValueError(f"Resource checksum mismatch: {name}/{filename}")
    with gzip.open(folder / "bank.pt.gz", "rb") as stream:
        bank = torch.load(io.BytesIO(stream.read()), map_location="cpu", weights_only=True)
    if set(bank) != {"index", "previous", "pools"}:
        raise ValueError("Unexpected prediction-bank fields")
    if (
        bank["previous"].shape[1] != profile["hidden_size"]
        or bank["index"].shape[0] != profile["vocab_size"]
    ):
        raise ValueError("Prediction-bank dimensions do not match the target")
    return dict(
        key=name,
        prior=folder / "prior.json",
        head=folder / "head.safetensors",
        bank_data=bank,
        profile=profile["rank_weights"],
        root_width=profile["root_proposals"],
        max_pixels=profile["max_pixels"],
    )
