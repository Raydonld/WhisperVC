from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import yaml


PACKAGE_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class AudioConfig:
    input_sample_rate: int
    vocoder_sample_rate: int
    whisper_n_mels: int
    hop_length: int
    rms_normalize: bool = True
    min_duration_seconds: float = 0.1
    max_duration_seconds: float = 20.0


@dataclass(frozen=True)
class SpeakerConfig:
    backend: str
    model_dir: Path
    sample_rate: int


@dataclass(frozen=True)
class GateConfig:
    enabled: bool
    threshold: float
    input_dim: int
    hidden_dim: int
    dropout: float
    fallback_route: str


@dataclass(frozen=True)
class WhisperVCConfig:
    bundle: Path
    n_timesteps: int
    temperature: float
    stage3_gain: float
    peak_normalize_after_gain: bool


@dataclass(frozen=True)
class InferenceConfig:
    language: str
    device: str
    model_name: str
    audio: AudioConfig
    speaker: SpeakerConfig
    gate: GateConfig
    whispervc: WhisperVCConfig
    config_path: Path


def _resolve_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base_dir / path).resolve()


def load_inference_config(
    config_or_language: str | Path,
    *,
    checkpoint: str | Path | None = None,
    wespeaker_model_dir: str | Path | None = None,
) -> InferenceConfig:
    if str(config_or_language) in {"cn", "en"}:
        config_path = PACKAGE_ROOT / "configs" / f"{config_or_language}.yaml"
        asset_base = Path.cwd()
    else:
        config_path = Path(config_or_language).expanduser().resolve()
        asset_base = config_path.parent

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    speaker = SpeakerConfig(
        backend=str(raw["speaker"]["backend"]),
        model_dir=_resolve_path(raw["speaker"]["model_dir"], asset_base),
        sample_rate=int(raw["speaker"]["sample_rate"]),
    )
    gate = GateConfig(
        enabled=bool(raw["gate"]["enabled"]),
        threshold=float(raw["gate"]["threshold"]),
        input_dim=int(raw["gate"]["input_dim"]),
        hidden_dim=int(raw["gate"]["hidden_dim"]),
        dropout=float(raw["gate"]["dropout"]),
        fallback_route=str(raw["gate"]["fallback_route"]),
    )
    whispervc = WhisperVCConfig(
        bundle=_resolve_path(raw["whispervc"]["bundle"], asset_base),
        n_timesteps=int(raw["whispervc"]["n_timesteps"]),
        temperature=float(raw["whispervc"]["temperature"]),
        stage3_gain=float(raw["whispervc"]["stage3_gain"]),
        peak_normalize_after_gain=bool(raw["whispervc"]["peak_normalize_after_gain"]),
    )

    if checkpoint is not None:
        whispervc = replace(whispervc, bundle=Path(checkpoint).expanduser().resolve())
    if wespeaker_model_dir is not None:
        speaker = replace(speaker, model_dir=Path(wespeaker_model_dir).expanduser().resolve())

    return InferenceConfig(
        language=str(raw["language"]),
        device=str(raw["device"]),
        model_name=str(raw["model_name"]),
        audio=AudioConfig(**raw["audio"]),
        speaker=speaker,
        gate=gate,
        whispervc=whispervc,
        config_path=config_path,
    )


def required_asset_paths(config: InferenceConfig) -> dict[str, Path]:
    return {
        "WhisperVC bundle": config.whispervc.bundle,
        "WeSpeaker model directory": config.speaker.model_dir,
    }


def validate_inference_assets(config: InferenceConfig) -> None:
    missing = [f"- {name}: {path}" for name, path in required_asset_paths(config).items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "WhisperVC inference assets are incomplete:\n"
            + "\n".join(missing)
            + "\nRun scripts/download_models.py, or pass --checkpoint and --wespeaker-model-dir."
        )
