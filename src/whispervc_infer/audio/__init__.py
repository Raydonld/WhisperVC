from __future__ import annotations

import math
from pathlib import Path

import torch
import torchaudio

from ..models.whisper_flamingo.audio import log_mel_spectrogram as whisper_log_mel_spectrogram


def load_waveform(path_or_waveform: str | Path | torch.Tensor, sample_rate: int = 16000, normalize: bool = True) -> tuple[torch.Tensor, int]:
    if isinstance(path_or_waveform, (str, Path)):
        waveform, source_sr = torchaudio.load(str(path_or_waveform))
    elif torch.is_tensor(path_or_waveform):
        waveform = path_or_waveform
        source_sr = sample_rate
    else:
        waveform = torch.as_tensor(path_or_waveform)
        source_sr = sample_rate

    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    elif waveform.ndim > 2:
        raise ValueError(f"Expected mono/stereo waveform, got shape {tuple(waveform.shape)}")

    waveform = waveform.float()
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if source_sr != sample_rate:
        resampler = torchaudio.transforms.Resample(orig_freq=source_sr, new_freq=sample_rate)
        waveform = resampler(waveform)

    if normalize:
        waveform = rms_normalize(waveform)

    return waveform, sample_rate


def rms_normalize(waveform: torch.Tensor, target_db: float = -20.0, eps: float = 1e-8) -> torch.Tensor:
    rms = waveform.pow(2).mean().sqrt()
    rms_db = 20 * torch.log10(rms + eps)
    gain_db = target_db - rms_db
    gain = 10 ** (gain_db / 20)
    return waveform * gain


def peak_normalize(waveform: torch.Tensor, peak: float = 0.98, eps: float = 1e-8) -> torch.Tensor:
    max_abs = waveform.abs().max().clamp_min(eps)
    if max_abs <= peak:
        return waveform
    return waveform * (peak / max_abs)


def expected_output_samples(
    input_num_samples: int,
    input_sample_rate: int = 16000,
    output_sample_rate: int = 22050,
) -> int:
    return max(1, round(input_num_samples * output_sample_rate / input_sample_rate))


def expected_mel_frames(
    input_num_samples: int,
    input_sample_rate: int = 16000,
    output_sample_rate: int = 22050,
    hop_length: int = 256,
) -> int:
    output_samples = expected_output_samples(
        input_num_samples,
        input_sample_rate=input_sample_rate,
        output_sample_rate=output_sample_rate,
    )
    return max(1, math.ceil(output_samples / hop_length))


def load_16k_log_mel(path_or_waveform: str | Path | torch.Tensor, n_mels: int = 128, device: str | torch.device | None = None) -> torch.Tensor:
    waveform, _ = load_waveform(path_or_waveform, sample_rate=16000, normalize=False)
    mel = whisper_log_mel_spectrogram(waveform.squeeze(0), n_mels=n_mels, device=device)
    return mel.unsqueeze(0)


def save_wav(path: str | Path, waveform: torch.Tensor, sample_rate: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    torchaudio.save(str(path), waveform.detach().cpu(), sample_rate)
