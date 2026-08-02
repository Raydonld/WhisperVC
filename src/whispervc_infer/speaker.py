from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torchaudio

from .audio import load_waveform


class SpeakerEmbeddingExtractor:
    def __init__(self, model_dir: str | Path, device: str = "cpu"):
        try:
            import wespeaker
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("wespeaker is required for speaker embedding extraction") from exc

        self._wespeaker = wespeaker
        self.model_dir = str(model_dir)
        self.device = str(device)
        self.model = wespeaker.load_model(self.model_dir)
        if hasattr(self.model, "set_device"):
            self.model.set_device(self.device)

    def extract_embedding(self, audio_or_path: str | Path | torch.Tensor, sample_rate: int = 16000) -> torch.Tensor:
        if isinstance(audio_or_path, (str, Path)):
            embedding = self.model.extract_embedding(str(audio_or_path))
        else:
            waveform, _ = load_waveform(audio_or_path, sample_rate=sample_rate, normalize=False)
            with NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                torchaudio.save(tmp.name, waveform.cpu(), sample_rate)
                embedding = self.model.extract_embedding(tmp.name)

        if not torch.is_tensor(embedding):
            embedding = torch.as_tensor(embedding)
        return embedding.detach().cpu()
