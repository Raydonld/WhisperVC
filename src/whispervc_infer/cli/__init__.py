from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert one whisper or speech audio file")
    parser.add_argument("--input", required=True, help="Input audio path")
    parser.add_argument("--output", required=True, help="Generated WAV path")
    parser.add_argument("--mode", choices=["w2n", "vc", "auto"], default="w2n")
    parser.add_argument("--ref-audio", default=None, help="Reference speaker audio; defaults to input")
    parser.add_argument("--language", choices=["cn", "en"], default="cn")
    parser.add_argument("--checkpoint", default=None, help="WhisperVC .safetensors bundle")
    parser.add_argument("--wespeaker-model-dir", default=None, help="Extracted WeSpeaker model directory")
    parser.add_argument("--device", default=None, help="Torch device, such as cuda or cpu")
    parser.add_argument("--n-timesteps", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--gate-threshold", type=float, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    from ..pipeline import WhisperVCInferencePipeline

    pipeline = WhisperVCInferencePipeline(
        args.language,
        checkpoint=args.checkpoint,
        wespeaker_model_dir=args.wespeaker_model_dir,
        device=args.device,
    )
    result = pipeline.infer_one(
        args.input,
        args.output,
        ref_audio=args.ref_audio,
        mode=args.mode,
        gate_threshold=args.gate_threshold,
        n_timesteps=args.n_timesteps,
        temperature=args.temperature,
        overwrite=args.overwrite,
    )
    print(result.output_wav)
