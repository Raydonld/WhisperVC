import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class StableMultiHeadAttention(nn.Module):
    def __init__(self, dim: int, n_head: int, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.n_head = n_head
        self.head_dim = dim // n_head
        if self.head_dim * n_head != dim:
            raise ValueError("dim must be divisible by n_head")

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim**-0.5
        self._init_weights()

    def _init_weights(self) -> None:
        for projection in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.xavier_uniform_(projection.weight, gain=0.5)
        nn.init.xavier_uniform_(self.out_proj.weight, gain=0.5)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, length, channels = x.shape
        query = self.q_proj(x).view(batch, length, self.n_head, self.head_dim).transpose(1, 2)
        key = self.k_proj(x).view(batch, length, self.n_head, self.head_dim).transpose(1, 2)
        value = self.v_proj(x).view(batch, length, self.n_head, self.head_dim).transpose(1, 2)

        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        scores = scores - scores.max(dim=-1, keepdim=True).values

        expanded_mask = None
        if mask is not None:
            expanded_mask = mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(expanded_mask, torch.finfo(scores.dtype).min)
            all_masked = expanded_mask.all(dim=-1, keepdim=True)
            scores = torch.where(all_masked, torch.zeros_like(scores), scores)

        attention = F.softmax(scores, dim=-1)
        if expanded_mask is not None:
            attention = attention.masked_fill(expanded_mask, 0.0)
            attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        attention = self.dropout(attention)

        output = torch.matmul(attention, value)
        output = output.transpose(1, 2).contiguous().view(batch, length, channels)
        return self.out_proj(output)


class PositionwiseFeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        expansion_factor: int = 4,
        dropout: float = 0.1,
        activation: str = "silu",
    ):
        super().__init__()
        hidden = dim * expansion_factor
        self.w1 = nn.Linear(dim, hidden)
        self.w2 = nn.Linear(hidden, dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU() if activation == "gelu" else nn.SiLU()
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.w1.weight)
        nn.init.zeros_(self.w1.bias)
        nn.init.xavier_uniform_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.dropout(self.act(self.w1(x))))


class ConformerConvModule(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 15, dropout: float = 0.1):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd")
        self.pw_conv1 = nn.Conv1d(dim, 2 * dim, kernel_size=1, bias=True)
        self.dw_conv = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=dim,
            bias=True,
        )
        self.bn = nn.BatchNorm1d(dim)
        self.act = nn.SiLU()
        self.pw_conv2 = nn.Conv1d(dim, dim, kernel_size=1, bias=True)
        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.kaiming_uniform_(self.pw_conv1.weight, a=math.sqrt(5))
        nn.init.zeros_(self.pw_conv1.bias)
        nn.init.kaiming_uniform_(self.dw_conv.weight, a=math.sqrt(5))
        nn.init.zeros_(self.dw_conv.bias)
        nn.init.kaiming_uniform_(self.pw_conv2.weight, a=math.sqrt(5))
        nn.init.zeros_(self.pw_conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pw_conv1(x.transpose(1, 2))
        x = F.glu(x, dim=1)
        x = self.dw_conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.pw_conv2(x).transpose(1, 2)
        return self.dropout(x)


class ConformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_head: int,
        ffn_expansion: int = 4,
        conv_kernel_size: int = 15,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ffn1 = PositionwiseFeedForward(dim, ffn_expansion, dropout)
        self.ffn2 = PositionwiseFeedForward(dim, ffn_expansion, dropout)
        self.mhsa = StableMultiHeadAttention(dim, n_head, dropout)
        self.conv = ConformerConvModule(dim, conv_kernel_size, dropout)
        self.ln_ffn1 = nn.LayerNorm(dim)
        self.ln_mhsa = nn.LayerNorm(dim)
        self.ln_conv = nn.LayerNorm(dim)
        self.ln_ffn2 = nn.LayerNorm(dim)
        self.ln_final = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + 0.5 * self.dropout(self.ffn1(self.ln_ffn1(x)))
        x = x + self.dropout(self.mhsa(self.ln_mhsa(x), mask))
        x = x + self.dropout(self.conv(self.ln_conv(x)))
        x = x + 0.5 * self.dropout(self.ffn2(self.ln_ffn2(x)))
        return self.ln_final(x)


class AudioVAEEncoderV2(nn.Module):
    def __init__(
        self,
        input_dim: int = 1280,
        latent_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        ffn_expansion: int = 4,
        conv_kernel_size: int = 15,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                ConformerBlock(
                    dim=hidden_dim,
                    n_head=num_heads,
                    ffn_expansion=ffn_expansion,
                    conv_kernel_size=conv_kernel_size,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.mu_proj = nn.Linear(hidden_dim, latent_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.zeros_(self.input_proj.bias)
        nn.init.xavier_uniform_(self.mu_proj.weight)
        nn.init.zeros_(self.mu_proj.bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.dropout(self.input_proj(x))
        for block in self.blocks:
            x = block(x, mask)
        return self.mu_proj(x)


class AudioVAEDecoderV2(nn.Module):
    def __init__(
        self,
        latent_dim: int = 256,
        output_dim: int = 1280,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        ffn_expansion: int = 4,
        conv_kernel_size: int = 15,
    ):
        super().__init__()
        self.input_proj = nn.Linear(latent_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                ConformerBlock(
                    dim=hidden_dim,
                    n_head=num_heads,
                    ffn_expansion=ffn_expansion,
                    conv_kernel_size=conv_kernel_size,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.zeros_(self.input_proj.bias)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.dropout(self.input_proj(z))
        for block in self.blocks:
            x = block(x, mask)
        return self.output_proj(x)


class AudioVAE(nn.Module):
    def __init__(
        self,
        input_dim: int = 1280,
        latent_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        ffn_expansion: int = 4,
        conv_kernel_size: int = 15,
    ):
        super().__init__()
        self.encoder_av = AudioVAEEncoderV2(
            input_dim=input_dim,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            ffn_expansion=ffn_expansion,
            conv_kernel_size=conv_kernel_size,
        )
        self.decoder = AudioVAEDecoderV2(
            latent_dim=latent_dim,
            output_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            ffn_expansion=ffn_expansion,
            conv_kernel_size=conv_kernel_size,
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.decoder(self.encoder_av(features, mask), mask)
