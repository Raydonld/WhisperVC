from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160


@lru_cache(maxsize=None)
def mel_filters(device: str | torch.device, n_mels: int) -> torch.Tensor:
    if n_mels not in {80, 128}:
        raise ValueError(f"Unsupported n_mels: {n_mels}")
    asset = Path(__file__).with_name("assets") / "mel_filters.npz"
    with np.load(asset, allow_pickle=False) as filters:
        return torch.from_numpy(filters[f"mel_{n_mels}"]).to(device)


def log_mel_spectrogram(
    audio: np.ndarray | torch.Tensor,
    n_mels: int = 128,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    if not torch.is_tensor(audio):
        audio = torch.from_numpy(audio)
    target_device = torch.device(device) if device is not None else audio.device
    audio = audio.to(target_device).float()
    window = torch.hann_window(N_FFT, device=target_device)
    stft = torch.stft(audio, N_FFT, HOP_LENGTH, window=window, return_complex=True)
    magnitudes = stft[..., :-1].abs().square()
    mel_spec = mel_filters(target_device, n_mels) @ magnitudes
    log_spec = torch.clamp(mel_spec, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    return (log_spec + 4.0) / 4.0
