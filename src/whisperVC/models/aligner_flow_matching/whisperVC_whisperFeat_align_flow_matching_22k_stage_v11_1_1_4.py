from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sequence_mask(lengths: torch.Tensor) -> torch.Tensor:
    positions = torch.arange(lengths.max(), device=lengths.device)
    return positions.unsqueeze(0) < lengths.unsqueeze(1)


def _pad_features(features: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([item.shape[1] for item in features], device=features[0].device)
    padded = features[0].new_zeros(len(features), int(lengths.max()), features[0].shape[-1])
    for index, item in enumerate(features):
        padded[index, : item.shape[1]] = item.squeeze(0)
    return padded, lengths


class WhisperVC(nn.Module):
    def __init__(
        self,
        vocoder: nn.Module,
        decoder: nn.Module,
        aligner: nn.Module,
        mel_base_generator: nn.Module,
        n_feats: int = 256,
        mel_dim: int = 80,
        whisper_feat_dim: int = 1280,
        whisper_hop_length: int = 160,
        whisper_sample_rate: int = 16000,
        vocoder_sample_rate: int = 22050,
        vocoder_hop_length: int = 256,
        stage_id: str = "3",
        residual_scale: float = 1.0,
        stage3_target_type: str = "residual",
        **_: object,
    ):
        super().__init__()
        if stage_id != "3" or stage3_target_type != "residual":
            raise ValueError("The release runtime supports the Stage3 residual model only")
        if residual_scale <= 0:
            raise ValueError("residual_scale must be positive")

        self.n_feats = n_feats
        self.mel_dim = mel_dim
        self.whisper_feat_dim = whisper_feat_dim
        self.whisper_hop_length = whisper_hop_length
        self.whisper_sample_rate = whisper_sample_rate
        self.vocoder_sample_rate = vocoder_sample_rate
        self.vocoder_hop_length = vocoder_hop_length
        self.stage_id = stage_id
        self.stage3_target_type = stage3_target_type
        self.residual_scale = float(residual_scale)

        self.content_instance_norm = nn.InstanceNorm1d(whisper_feat_dim, affine=True)
        self.aligner = aligner
        self.upsampling_proj = nn.Sequential(
            nn.Conv1d(whisper_feat_dim, 1024, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(1024, n_feats, kernel_size=3, padding=1),
        )
        self.decoder = decoder
        self.mel_base_generator = mel_base_generator
        self.vocoder = vocoder

    def forward(
        self,
        whisper_16k_feats: torch.Tensor,
        spk_embds: torch.Tensor,
        input_is_whisper: list[bool],
        whisper_16k_lengths: torch.Tensor | None = None,
        is_output_wav: bool = False,
        n_timesteps: int = 10,
        temperature: float = 1.0,
        **_: object,
    ):
        device = whisper_16k_feats.device
        if whisper_16k_lengths is None:
            whisper_16k_lengths = torch.full(
                (whisper_16k_feats.shape[0],),
                whisper_16k_feats.shape[1],
                device=device,
                dtype=torch.long,
            )
        if len(input_is_whisper) != whisper_16k_feats.shape[0]:
            raise ValueError("input_is_whisper must contain one value per input")

        upsampled = []
        for index, feature in enumerate(whisper_16k_feats):
            feature = feature.unsqueeze(0)
            feature = self.content_instance_norm(feature.transpose(1, 2)).transpose(1, 2)
            if input_is_whisper[index]:
                feature = self.aligner(feature)

            target_length = (
                (2 * whisper_16k_lengths[index] - 1)
                * self.whisper_hop_length
                / self.whisper_sample_rate
                * self.vocoder_sample_rate
            ) // self.vocoder_hop_length + 1
            target_length_int = int(target_length.item())
            feature = F.interpolate(
                feature.transpose(1, 2),
                size=target_length_int,
                mode="linear",
                align_corners=False,
            )
            feature = self.upsampling_proj(feature)[:, :, :target_length_int]
            upsampled.append(feature.transpose(1, 2))

        hidden, mel_lengths = _pad_features(upsampled)
        mel_mask = _sequence_mask(mel_lengths).unsqueeze(1)
        speakers = spk_embds.to(device)
        mel_base, mel_mask = self.mel_base_generator(hidden, mel_mask, speakers)
        residual = self.decoder(
            hidden.transpose(1, 2),
            mel_mask,
            n_timesteps,
            temperature,
            speakers,
        )
        generated_mel = mel_base + residual / self.residual_scale
        generated_wav = self.vocoder(generated_mel, None) if is_output_wav else None
        return 0.0, {}, (generated_wav, generated_mel, None, None, None, None)

    def gen_audio_from_mel(
        self,
        mels: torch.Tensor,
        speaker_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.vocoder(mels, speaker_embeddings)
