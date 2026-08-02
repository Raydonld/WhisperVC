from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import save_file

from whispervc_infer.gate import WhisperGate, WhisperGateMLP


def test_gate_loads_from_bundle_and_honors_threshold(tmp_path: Path):
    model = WhisperGateMLP(input_dim=8, hidden_dim=4, dropout=0.0)
    bundle = tmp_path / "gate.safetensors"
    save_file({f"gate.{key}": value for key, value in model.state_dict().items()}, bundle)
    gate = WhisperGate(bundle, input_dim=8, hidden_dim=4, dropout=0.0, threshold=0.5)
    probability, route = gate.route(torch.randn(1, 12, 8), threshold=1.0)
    assert 0.0 <= probability <= 1.0
    assert route is False
