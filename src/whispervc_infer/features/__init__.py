from __future__ import annotations

from pathlib import Path

import torch

from ..audio import load_16k_log_mel
from ..bundle import load_component, whisper_dimensions
from ..models.whisper_flamingo import WhisperAudioFeatureModel


class WhisperFlamingoFeatureExtractor:
    def __init__(self, bundle_path: str | Path, device: str | torch.device = "cpu"):
        self.bundle_path = Path(bundle_path)
        self.device = torch.device(device)
        self.model = WhisperAudioFeatureModel(whisper_dimensions(self.bundle_path))
        self.model.load_state_dict(
            load_component(self.bundle_path, "whisper_flamingo"),
            strict=True,
        )
        self.model.to(self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad = False

    def extract_base_feature(self, audio_or_path: str | Path | torch.Tensor) -> torch.Tensor:
        mel = load_16k_log_mel(audio_or_path, n_mels=128, device=self.device)
        with torch.inference_mode():
            return self.model.encode(mel)

    def adapt_whisper_feature(self, features: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return self.model.adapt_whisper(features)
