from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

from whispervc_infer.bundle import verify_bundle, whisper_dimensions
from whispervc_infer.config import load_inference_config
from whispervc_infer.gate import WhisperGateMLP
from whispervc_infer.model_loader import build_whispervc_model
from whispervc_infer.models.whisper_flamingo import WhisperAudioFeatureModel


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _module_shapes(module: torch.nn.Module) -> dict[str, tuple[int, ...]]:
    return {key: tuple(value.shape) for key, value in module.state_dict().items()}


def _component_shapes(path: Path, component: str) -> dict[str, tuple[int, ...]]:
    prefix = f"{component}."
    shapes = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if key.startswith(prefix):
                shapes[key[len(prefix):]] = tuple(handle.get_slice(key).get_shape())
    return shapes


def _verify_component(
    path: Path,
    component: str,
    expected: dict[str, tuple[int, ...]],
) -> int:
    actual = _component_shapes(path, component)
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    mismatched = sorted(
        key for key in set(expected) & set(actual) if expected[key] != actual[key]
    )
    if missing or unexpected or mismatched:
        raise ValueError(
            f"{component} is incompatible: missing={missing[:8]}, "
            f"unexpected={unexpected[:8]}, shape_mismatch={mismatched[:8]}"
        )
    return len(actual)


def verify_runtime_compatibility(path: Path, language: str) -> dict[str, int]:
    config = load_inference_config(language, checkpoint=path)
    with torch.device("meta"):
        model = build_whispervc_model()
        gate = WhisperGateMLP(
            input_dim=config.gate.input_dim,
            hidden_dim=config.gate.hidden_dim,
            dropout=config.gate.dropout,
        )
        flamingo = WhisperAudioFeatureModel(whisper_dimensions(path))

    stage2 = {
        key: tuple(value.shape)
        for key, value in model.state_dict().items()
        if not key.startswith("vocoder.")
    }
    hifigan = _module_shapes(model.vocoder.model)
    expected = {
        "stage2": stage2,
        "hifigan": hifigan,
        "gate": _module_shapes(gate),
        "whisper_flamingo": _module_shapes(flamingo),
    }
    return {
        component: _verify_component(path, component, shapes)
        for component, shapes in expected.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify a WhisperVC model bundle")
    parser.add_argument("--language", choices=["cn", "en"], default="cn")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--sha256", default=None, help="Optional expected SHA-256")
    parser.add_argument("--quick", action="store_true", help="Skip runtime key and shape checks")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint or f"checkpoints/whispervc_{args.language}_v1.safetensors")
    result = verify_bundle(checkpoint, language=args.language)
    actual_sha256 = sha256_file(checkpoint)
    if args.sha256 is not None and actual_sha256.lower() != args.sha256.lower():
        raise ValueError(f"SHA-256 mismatch: expected {args.sha256}, got {actual_sha256}")
    result["sha256"] = actual_sha256
    if not args.quick:
        result["runtime_compatible_tensor_counts"] = verify_runtime_compatibility(
            checkpoint,
            args.language,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
