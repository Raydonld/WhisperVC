from __future__ import annotations

import math

import torch

from whispervc_infer.audio import expected_mel_frames, expected_output_samples, load_waveform, peak_normalize
from whispervc_infer.pipeline import _fit_mel_frames


def test_load_waveform_tensor_and_peak_normalize():
    stereo = torch.randn(2, 1600)
    waveform, sr = load_waveform(stereo, sample_rate=16000, normalize=False)
    assert sr == 16000
    assert waveform.shape == (1, 1600)
    normalized = peak_normalize(waveform)
    assert normalized.shape == waveform.shape


def test_expected_output_lengths():
    assert expected_output_samples(16000) == 22050
    assert expected_mel_frames(16000) == math.ceil(22050 / 256)
    assert expected_mel_frames(3200) * 256 >= expected_output_samples(3200)


def test_fit_mel_frames_pads_and_crops():
    mel = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)
    padded = _fit_mel_frames(mel, 4)
    assert padded.shape == (1, 2, 4)
    assert torch.equal(padded[..., -1], mel[..., -1])
    assert torch.equal(_fit_mel_frames(padded, 2), mel[..., :2])
