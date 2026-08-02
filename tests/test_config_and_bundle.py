from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from whispervc_infer.bundle import FORMAT_NAME, FORMAT_VERSION, verify_bundle
from whispervc_infer.config import load_inference_config, validate_inference_assets


def test_load_builtin_config_from_package():
    config = load_inference_config("cn")
    assert config.language == "cn"
    assert config.config_path.name == "cn.yaml"
    assert config.whispervc.bundle.name == "whispervc_cn_v1.safetensors"
    assert config.gate.threshold == 0.7


def test_verify_synthetic_bundle(tmp_path: Path):
    bundle = tmp_path / "whispervc_cn_v1.safetensors"
    tensors = {
        "stage2.weight": torch.zeros(1),
        "hifigan.weight": torch.zeros(1),
        "gate.weight": torch.zeros(1),
        "whisper_flamingo.weight": torch.zeros(1),
    }
    dims = {
        "n_mels": 128,
        "n_audio_ctx": 8,
        "n_audio_state": 4,
        "n_audio_head": 2,
        "n_audio_layer": 1,
    }
    save_file(
        tensors,
        bundle,
        metadata={
            "format": FORMAT_NAME,
            "format_version": FORMAT_VERSION,
            "language": "cn",
            "whisper_dimensions": json.dumps(dims),
        },
    )
    result = verify_bundle(bundle, language="cn")
    assert result["tensor_counts"] == {
        "stage2": 1,
        "hifigan": 1,
        "gate": 1,
        "whisper_flamingo": 1,
    }


def test_asset_validation_lists_missing_bundle(tmp_path: Path):
    config = load_inference_config(
        "cn",
        checkpoint=tmp_path / "missing.safetensors",
        wespeaker_model_dir=tmp_path / "missing-wespeaker",
    )
    with pytest.raises(FileNotFoundError, match="missing.safetensors"):
        validate_inference_assets(config)
