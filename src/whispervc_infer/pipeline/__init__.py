from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ..audio import (
    expected_mel_frames,
    expected_output_samples,
    load_waveform,
    peak_normalize,
    save_wav,
)
from ..config import load_inference_config, validate_inference_assets
from ..features import WhisperFlamingoFeatureExtractor
from ..gate import WhisperGate
from ..model_loader import load_whispervc_model
from ..speaker import SpeakerEmbeddingExtractor


@dataclass(frozen=True)
class InferenceResult:
    input_path: Path
    output_wav: Path
    route: str
    gate_probability: float | None


def _fit_mel_frames(mel: torch.Tensor, target_frames: int) -> torch.Tensor:
    if mel.shape[-1] < target_frames:
        mel = F.pad(mel, (0, target_frames - mel.shape[-1]), mode="replicate")
    return mel[..., :target_frames]


class WhisperVCInferencePipeline:
    def __init__(
        self,
        config_or_language: str | Path = "cn",
        *,
        checkpoint: str | Path | None = None,
        wespeaker_model_dir: str | Path | None = None,
        device: str | torch.device | None = None,
    ):
        self.config = load_inference_config(
            config_or_language,
            checkpoint=checkpoint,
            wespeaker_model_dir=wespeaker_model_dir,
        )
        validate_inference_assets(self.config)
        requested_device = str(device or self.config.device or "auto")
        if requested_device == "auto":
            requested_device = "cuda" if torch.cuda.is_available() else "cpu"
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device {requested_device!r} is unavailable; use --device cpu")
        self.device = torch.device(requested_device)

        bundle = self.config.whispervc.bundle
        self.feature_extractor = WhisperFlamingoFeatureExtractor(bundle, device=self.device)
        self.speaker_encoder = SpeakerEmbeddingExtractor(
            self.config.speaker.model_dir,
            device=str(self.device),
        )
        self.gate = None
        if self.config.gate.enabled:
            self.gate = WhisperGate(
                bundle,
                input_dim=self.config.gate.input_dim,
                hidden_dim=self.config.gate.hidden_dim,
                dropout=self.config.gate.dropout,
                threshold=self.config.gate.threshold,
                device=self.device,
            )
        self.model = load_whispervc_model(bundle, device=self.device)

    def infer_one(
        self,
        input_path: str | Path,
        output_path: str | Path,
        ref_audio: str | Path | None = None,
        *,
        mode: str = "w2n",
        gate_threshold: float | None = None,
        n_timesteps: int | None = None,
        temperature: float | None = None,
        overwrite: bool = False,
    ) -> InferenceResult:
        input_path = Path(input_path).expanduser().resolve()
        output_path = Path(output_path).expanduser().resolve()
        if not input_path.is_file():
            raise FileNotFoundError(input_path)
        if output_path.suffix.lower() != ".wav":
            raise ValueError("--output must end with .wav")
        if output_path.exists() and not overwrite:
            raise FileExistsError(f"Output already exists: {output_path}; use --overwrite to replace it")
        if mode not in {"w2n", "vc", "auto"}:
            raise ValueError(f"Unknown mode: {mode}")

        waveform, _ = load_waveform(
            input_path,
            sample_rate=self.config.audio.input_sample_rate,
            normalize=self.config.audio.rms_normalize,
        )
        input_samples = int(waveform.shape[-1])
        duration = input_samples / self.config.audio.input_sample_rate
        if duration < self.config.audio.min_duration_seconds:
            raise ValueError(f"Input audio is shorter than {self.config.audio.min_duration_seconds:.1f}s")
        if duration > self.config.audio.max_duration_seconds:
            raise ValueError(f"Input audio is longer than {self.config.audio.max_duration_seconds:.1f}s")

        base_feature = self.feature_extractor.extract_base_feature(waveform)
        gate_probability = None
        if mode == "w2n":
            route_is_whisper = True
        elif mode == "vc":
            route_is_whisper = False
        elif self.gate is None:
            route_is_whisper = self.config.gate.fallback_route == "whisper"
        else:
            gate_probability, route_is_whisper = self.gate.route(
                base_feature,
                threshold=gate_threshold,
            )
        content_feature = (
            self.feature_extractor.adapt_whisper_feature(base_feature)
            if route_is_whisper
            else base_feature
        )

        reference = input_path if ref_audio is None else Path(ref_audio).expanduser().resolve()
        if not reference.is_file():
            raise FileNotFoundError(reference)
        speaker_embedding = self.speaker_encoder.extract_embedding(
            reference,
            sample_rate=self.config.speaker.sample_rate,
        )
        if speaker_embedding.ndim == 1:
            speaker_embedding = speaker_embedding.unsqueeze(0)
        speaker_embedding = speaker_embedding.to(self.device)

        steps = self.config.whispervc.n_timesteps if n_timesteps is None else int(n_timesteps)
        sampling_temperature = (
            self.config.whispervc.temperature if temperature is None else float(temperature)
        )
        if steps < 1:
            raise ValueError("--n-timesteps must be at least 1")
        if sampling_temperature < 0:
            raise ValueError("--temperature must be non-negative")

        try:
            with torch.inference_mode():
                outputs = self.model(
                    ids=None,
                    whisper_16k_feats=content_feature,
                    whisper_16k_lengths=None,
                    whisper_mels=None,
                    whisper_lengths=None,
                    normal_mels=None,
                    normal_lengths=None,
                    spk_embds=speaker_embedding,
                    spk_embds_lengths=None,
                    pitchs=None,
                    pitchs_lengths=None,
                    energys=None,
                    energys_lengths=None,
                    durations=None,
                    durations_lengths=None,
                    normal_16k_feats=None,
                    normal_16k_lengths=None,
                    input_is_whisper=[route_is_whisper],
                    is_inference=True,
                    is_output_wav=False,
                    n_timesteps=steps,
                    temperature=sampling_temperature,
                )
                generated_mel = outputs[2][1]
                mel_frames = expected_mel_frames(
                    input_samples,
                    input_sample_rate=self.config.audio.input_sample_rate,
                    output_sample_rate=self.config.audio.vocoder_sample_rate,
                    hop_length=self.config.audio.hop_length,
                )
                generated_wav = self.model.gen_audio_from_mel(
                    _fit_mel_frames(generated_mel, mel_frames)
                )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise RuntimeError("WhisperVC inference ran out of memory; use a shorter input") from exc
            raise

        output_samples = expected_output_samples(
            input_samples,
            input_sample_rate=self.config.audio.input_sample_rate,
            output_sample_rate=self.config.audio.vocoder_sample_rate,
        )
        generated_wav = generated_wav[..., :output_samples]
        if self.config.whispervc.stage3_gain != 1.0:
            generated_wav = generated_wav * self.config.whispervc.stage3_gain
        if self.config.whispervc.peak_normalize_after_gain:
            generated_wav = peak_normalize(generated_wav)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_wav(output_path, generated_wav, self.config.audio.vocoder_sample_rate)
        return InferenceResult(
            input_path=input_path,
            output_wav=output_path,
            route="whisper" if route_is_whisper else "normal",
            gate_probability=gate_probability,
        )
