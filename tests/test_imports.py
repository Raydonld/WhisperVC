from __future__ import annotations

import whispervc_infer.cli as cli
import whispervc_infer.pipeline as pipeline


def test_cli_and_pipeline_imports():
    assert hasattr(cli, "main")
    assert hasattr(pipeline, "WhisperVCInferencePipeline")
