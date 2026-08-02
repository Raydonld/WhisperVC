from __future__ import annotations

from torch import nn

from whisperVC.models.flow_matching.decoder.FastSpeech2.transformer import Decoder


class MelBaseGenerator2(nn.Module):
    def __init__(self, model_config: dict):
        super().__init__()
        self.decoder = Decoder(model_config)
        self.mel_linear = nn.Linear(
            model_config["transformer"]["decoder_hidden"],
            model_config["n_mel_channels"],
        )

    def forward(self, features, source_mask, speakers=None):
        features = features + speakers.unsqueeze(1).expand(-1, features.shape[1], -1)
        if source_mask.ndim == 3:
            source_mask = source_mask.squeeze(1)
        features = features * source_mask.unsqueeze(-1)
        output, mel_mask = self.decoder(features, ~source_mask)
        output = self.mel_linear(output).transpose(1, 2)
        return output, ~mel_mask.unsqueeze(1)
