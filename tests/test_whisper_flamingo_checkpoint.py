from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from whispervc_infer.features import WhisperFlamingoFeatureExtractor
from whispervc_infer.models.whisper_flamingo import WhisperAudioFeatureModel


def test_encoder_only_bundle_loads_without_asr_decoder(tmp_path: Path):
    dims = {
        "n_mels": 128,
        "n_audio_ctx": 8,
        "n_audio_state": 4,
        "n_audio_head": 2,
        "n_audio_layer": 1,
    }
    model = WhisperAudioFeatureModel(dims)
    bundle = tmp_path / "encoder.safetensors"
    save_file(
        {f"whisper_flamingo.{key}": value for key, value in model.state_dict().items()},
        bundle,
        metadata={"whisper_dimensions": json.dumps(dims)},
    )
    extractor = WhisperFlamingoFeatureExtractor(bundle, device="cpu")
    base = extractor.extract_base_feature(torch.zeros(1, 800))
    whisper = extractor.adapt_whisper_feature(base)
    assert base.shape == whisper.shape
    assert not hasattr(extractor.model, "decoder")
