from __future__ import annotations

import torch
import torch.nn as nn
from diffusers.models.attention_processor import Attention


class SnakeBeta(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        alpha: float = 1.0,
        alpha_trainable: bool = True,
        alpha_logscale: bool = True,
    ):
        super().__init__()
        self.proj = nn.Linear(in_features, out_features)
        self.alpha_logscale = alpha_logscale
        if alpha_logscale:
            self.alpha = nn.Parameter(torch.zeros(out_features) * alpha)
            self.beta = nn.Parameter(torch.zeros(out_features) * alpha)
        else:
            self.alpha = nn.Parameter(torch.ones(out_features) * alpha)
            self.beta = nn.Parameter(torch.ones(out_features) * alpha)
        self.alpha.requires_grad = alpha_trainable
        self.beta.requires_grad = alpha_trainable
        self.no_div_by_zero = 0.000000001

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        if self.alpha_logscale:
            alpha = torch.exp(self.alpha)
            beta = torch.exp(self.beta)
        else:
            alpha = self.alpha
            beta = self.beta
        return x + (1.0 / (beta + self.no_div_by_zero)) * torch.pow(
            torch.sin(x * alpha),
            2,
        )


class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_out: int | None = None,
        mult: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        inner_dim = int(dim * mult)
        output_dim = dim if dim_out is None else dim_out
        self.net = nn.ModuleList(
            [
                SnakeBeta(dim, inner_dim),
                nn.Dropout(dropout),
                nn.Linear(inner_dim, output_dim),
            ]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for module in self.net:
            hidden_states = module(hidden_states)
        return hidden_states


class BasicTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        dropout: float = 0.0,
        activation_fn: str = "snakebeta",
    ):
        super().__init__()
        if activation_fn != "snakebeta":
            raise ValueError("The release runtime supports snakebeta activation only")
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = Attention(
            query_dim=dim,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            dropout=dropout,
        )
        self.norm3 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, dropout=dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **_: object,
    ) -> torch.Tensor:
        attention = self.attn1(
            self.norm1(hidden_states),
            attention_mask=attention_mask,
        )
        hidden_states = attention + hidden_states
        return self.ff(self.norm3(hidden_states)) + hidden_states
