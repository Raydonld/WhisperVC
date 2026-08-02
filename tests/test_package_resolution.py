from __future__ import annotations

from pathlib import Path

import whisperVC
import whispervc_infer.cli as cli
import whispervc_infer.pipeline as pipeline


def test_runtime_packages_resolve():
    assert Path(cli.__file__).name == "__init__.py"
    assert Path(pipeline.__file__).name == "__init__.py"
    assert Path(whisperVC.__file__).name == "__init__.py"


def test_public_runtime_has_no_training_or_internal_references():
    source_root = Path(__file__).resolve().parents[1] / "src"
    banned = (
        "whisper_" + "wavlm",
        "Soft" + "DTW",
        "compute_" + "loss",
        "/" + "public" + "/",
    )
    references = []
    for path in source_root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if any(value in text for value in banned):
            references.append(path.relative_to(source_root).as_posix())
    assert references == []
