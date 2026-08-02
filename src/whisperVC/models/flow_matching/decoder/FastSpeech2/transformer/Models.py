from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .Layers import FFTBlock


def get_sinusoid_encoding_table(n_position: int, hidden_dim: int) -> torch.Tensor:
    def angle(position: int, index: int) -> float:
        return position / np.power(10000, 2 * (index // 2) / hidden_dim)

    table = np.array(
        [[angle(position, index) for index in range(hidden_dim)] for position in range(n_position)]
    )
    table[:, 0::2] = np.sin(table[:, 0::2])
    table[:, 1::2] = np.cos(table[:, 1::2])
    return torch.FloatTensor(table)


class Decoder(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        transformer = config["transformer"]
        hidden = transformer["decoder_hidden"]
        heads = transformer["decoder_head"]
        self.max_seq_len = config["max_seq_len"]
        self.d_model = hidden
        self.position_enc = nn.Parameter(
            get_sinusoid_encoding_table(self.max_seq_len + 1, hidden).unsqueeze(0),
            requires_grad=False,
        )
        self.layer_stack = nn.ModuleList(
            [
                FFTBlock(
                    hidden,
                    heads,
                    hidden // heads,
                    hidden // heads,
                    transformer["conv_filter_size"],
                    transformer["conv_kernel_size"],
                    dropout=transformer["decoder_dropout"],
                )
                for _ in range(transformer["decoder_layer"])
            ]
        )

    def forward(self, sequence, mask):
        batch, length = sequence.shape[:2]
        if length > self.max_seq_len:
            attention_mask = mask.unsqueeze(1).expand(-1, length, -1)
            output = sequence + get_sinusoid_encoding_table(length, self.d_model).unsqueeze(0).expand(
                batch, -1, -1
            ).to(sequence.device)
        else:
            length = min(length, self.max_seq_len)
            attention_mask = mask.unsqueeze(1).expand(-1, length, -1)[:, :, :length]
            output = sequence[:, :length] + self.position_enc[:, :length].expand(batch, -1, -1)
            mask = mask[:, :length]
        for layer in self.layer_stack:
            output, _ = layer(output, mask=mask, slf_attn_mask=attention_mask)
        return output, mask
