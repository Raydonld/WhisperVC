from whispervc_infer.cli import build_parser


def test_single_audio_cli_contract():
    args = build_parser().parse_args(
        [
            "--input",
            "input.wav",
            "--output",
            "output.wav",
            "--mode",
            "w2n",
            "--ref-audio",
            "reference.wav",
        ]
    )
    assert args.input == "input.wav"
    assert args.output == "output.wav"
    assert args.mode == "w2n"
    assert args.ref_audio == "reference.wav"
