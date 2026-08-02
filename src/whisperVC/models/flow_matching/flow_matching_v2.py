from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .cfm_decoder import Decoder


class BaseCFM(nn.Module):
    def __init__(
        self,
        n_feats: int,
        cfm_params: dict[str, Any],
        n_spks: int,
        spk_embed_dim: int = 256,
    ):
        super().__init__()
        self.n_feats = n_feats
        self.n_spks = n_spks
        self.spk_embed_dim = spk_embed_dim
        self.solver = str(cfm_params["solver"])
        self.sigma_min = float(cfm_params.get("sigma_min", 1e-4))
        self.noise_scale = float(cfm_params.get("noise_scale", 1.0))
        self.infer_noise_scale = float(cfm_params.get("infer_noise_scale", self.noise_scale))
        self.estimator: nn.Module | None = None

    @torch.no_grad()
    def forward(
        self,
        mu: torch.Tensor,
        mask: torch.Tensor,
        n_timesteps: int,
        temperature: float = 1.0,
        spks: torch.Tensor | None = None,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.estimator is None:
            raise RuntimeError("CFM estimator is not initialized")
        batch, _, length = mu.shape
        sample = torch.randn(
            batch,
            self.output_channels,
            length,
            device=mu.device,
            dtype=mu.dtype,
        ) * (temperature * self.infer_noise_scale)
        time_steps = torch.linspace(
            0,
            1,
            n_timesteps + 1,
            device=mu.device,
            dtype=mu.dtype,
        )
        sample = sample * mask
        for index in range(1, len(time_steps)):
            start = time_steps[index - 1]
            delta = time_steps[index] - start
            time_batch = start.expand(batch)
            velocity = self.estimator(sample * mask, mask, mu, time_batch, spks, cond)
            sample = (sample + delta * velocity * mask) * mask
        return sample


class CFM(BaseCFM):
    def __init__(
        self,
        in_channels: int,
        out_channel: int,
        cfm_params: dict[str, Any],
        decoder_params: dict[str, Any],
        n_spks: int = 1,
        spk_embed_dim: int = 256,
    ):
        super().__init__(in_channels, cfm_params, n_spks, spk_embed_dim)
        self.in_channels = in_channels + (spk_embed_dim if n_spks > 1 else 0)
        self.output_channels = out_channel
        self.estimator = Decoder(
            self.in_channels,
            out_channels=self.output_channels,
            **decoder_params,
        )
