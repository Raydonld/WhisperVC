from __future__ import annotations

import json
from pathlib import Path

import torch.nn as nn

from .models import Generator


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self


class HifiGan(nn.Module):
    def __init__(self, config: str | Path):
        super().__init__()
        with Path(config).open("r", encoding="utf-8") as handle:
            self.model = Generator(AttrDict(json.load(handle)))
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        self.model.eval()

    def forward(self, mels, speaker_embeddings=None):
        return self.model(mels).squeeze(1)
