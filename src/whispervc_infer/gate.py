from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from .bundle import load_component


def masked_global_avg_pool(content: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    _, time, _ = content.shape
    mask = torch.arange(time, device=content.device).expand(content.shape[0], time)
    mask = (mask < lengths.unsqueeze(1)).to(content.dtype).unsqueeze(-1)
    return (content * mask).sum(dim=1) / lengths.unsqueeze(1).clamp_min(1)


class WhisperGateMLP(nn.Module):
    def __init__(self, input_dim: int = 1280, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class WhisperGate:
    def __init__(
        self,
        bundle_path: str | Path,
        *,
        input_dim: int = 1280,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        threshold: float = 0.7,
        device: str | torch.device = "cpu",
    ):
        self.device = torch.device(device)
        self.threshold = float(threshold)
        self.model = WhisperGateMLP(input_dim, hidden_dim, dropout)
        self.model.load_state_dict(load_component(bundle_path, "gate"), strict=True)
        self.model.to(self.device).eval()

    def score(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim == 2:
            features = features.unsqueeze(0)
        if features.ndim != 3:
            raise ValueError(f"Expected [B, T, D] or [T, D], got {tuple(features.shape)}")
        features = features.to(self.device)
        lengths = torch.full(
            (features.shape[0],),
            features.shape[1],
            device=self.device,
            dtype=torch.long,
        )
        with torch.inference_mode():
            return torch.sigmoid(self.model(masked_global_avg_pool(features, lengths)))

    def route(self, features: torch.Tensor, threshold: float | None = None) -> tuple[float, bool]:
        probability = float(self.score(features).squeeze().item())
        selected_threshold = self.threshold if threshold is None else float(threshold)
        return probability, probability > selected_threshold
