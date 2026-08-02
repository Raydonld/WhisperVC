from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open


FORMAT_NAME = "whispervc-inference-bundle"
FORMAT_VERSION = "1"
COMPONENTS = ("stage2", "hifigan", "gate", "whisper_flamingo")


def read_metadata(path: str | Path) -> dict[str, str]:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return dict(handle.metadata() or {})


def load_component(path: str | Path, component: str) -> dict[str, torch.Tensor]:
    if component not in COMPONENTS:
        raise ValueError(f"Unknown bundle component: {component}")
    prefix = f"{component}."
    state: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if key.startswith(prefix):
                state[key[len(prefix):]] = handle.get_tensor(key)
    if not state:
        raise ValueError(f"Bundle does not contain component {component!r}")
    return state


def whisper_dimensions(path: str | Path) -> dict[str, int]:
    metadata = read_metadata(path)
    try:
        dims = json.loads(metadata["whisper_dimensions"])
    except (KeyError, json.JSONDecodeError) as exc:
        raise ValueError("Bundle has no valid Whisper dimension metadata") from exc
    required = {"n_mels", "n_audio_ctx", "n_audio_state", "n_audio_head", "n_audio_layer"}
    if not isinstance(dims, dict) or not required.issubset(dims):
        raise ValueError("Bundle Whisper dimension metadata is incomplete")
    return {key: int(value) for key, value in dims.items()}


def verify_bundle(path: str | Path, language: str | None = None) -> dict[str, object]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    metadata = read_metadata(path)
    if metadata.get("format") != FORMAT_NAME or metadata.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported WhisperVC bundle format")
    if language is not None and metadata.get("language") != language:
        raise ValueError(f"Bundle language is {metadata.get('language')!r}, expected {language!r}")
    whisper_dimensions(path)

    counts = {component: 0 for component in COMPONENTS}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            for component in COMPONENTS:
                if key.startswith(f"{component}."):
                    counts[component] += 1
                    break
    missing = [component for component, count in counts.items() if count == 0]
    if missing:
        raise ValueError(f"Bundle is missing components: {missing}")
    return {
        "path": str(path.resolve()),
        "language": metadata.get("language"),
        "size_bytes": path.stat().st_size,
        "tensor_counts": counts,
    }
