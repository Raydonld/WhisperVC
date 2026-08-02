from __future__ import annotations

import sys
from types import SimpleNamespace

from whispervc_infer.speaker import SpeakerEmbeddingExtractor


def test_wespeaker_model_path_is_passed_positionally(monkeypatch, tmp_path):
    calls = []

    class FakeSpeaker:
        def set_device(self, device):
            calls.append(("device", device))

    def load_model(model_path):
        calls.append(("model", model_path))
        return FakeSpeaker()

    monkeypatch.setitem(sys.modules, "wespeaker", SimpleNamespace(load_model=load_model))
    extractor = SpeakerEmbeddingExtractor(tmp_path / "wespeaker", device="cpu")

    assert extractor.model_dir == str(tmp_path / "wespeaker")
    assert calls == [("model", extractor.model_dir), ("device", "cpu")]
