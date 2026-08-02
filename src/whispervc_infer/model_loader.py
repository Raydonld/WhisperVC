from __future__ import annotations

from pathlib import Path

import torch

from .bundle import load_component
from .config import PACKAGE_ROOT
from .models.adapter.VAE.audio_vae_av_v4 import AudioVAE
from .models.aligner_flow_matching.mel_base_generator import MelBaseGenerator2
from .models.aligner_flow_matching.whispervc_v11_stage3 import WhisperVC
from .models.flow_matching.flow_matching_v2 import CFM
from .vocoder.hifigan.hifiwrapper import HifiGan


MEL_BASE_CONFIG = {
    "transformer": {
        "encoder_layer": 4,
        "encoder_head": 2,
        "encoder_hidden": 256,
        "decoder_layer": 6,
        "decoder_head": 2,
        "decoder_hidden": 256,
        "conv_filter_size": 1024,
        "conv_kernel_size": [9, 1],
        "encoder_dropout": 0.2,
        "decoder_dropout": 0.2,
    },
    "n_mel_channels": 80,
    "max_seq_len": 5000,
    "soft_unit": True,
    "soft_unit_dim": 256,
}


def build_whispervc_model() -> torch.nn.Module:
    aligner = AudioVAE(
        input_dim=1280,
        hidden_dim=512,
        latent_dim=256,
        num_heads=8,
        num_layers=4,
        dropout=0.1,
    )
    decoder = CFM(
        in_channels=336,
        out_channel=80,
        n_spks=2,
        cfm_params={
            "solver": "euler",
            "sigma_min": 1e-4,
            "noise_scale": 0.5,
            "infer_noise_scale": 0.5,
        },
        decoder_params={
            "channels": [256, 256],
            "dropout": 0.05,
            "attention_head_dim": 64,
            "n_blocks": 1,
            "num_mid_blocks": 2,
            "num_heads": 2,
            "act_fn": "snakebeta",
        },
    )
    vocoder = HifiGan(config=PACKAGE_ROOT / "configs" / "hifigan.json")
    mel_base_generator = MelBaseGenerator2(model_config=MEL_BASE_CONFIG)
    return WhisperVC(
        aligner=aligner,
        vocoder=vocoder,
        decoder=decoder,
        mel_base_generator=mel_base_generator,
        n_feats=256,
        mel_dim=80,
        stage_id="3",
        residual_scale=1.0,
        stage3_target_type="residual",
    )


def _load_stage2(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    expected = {key: value for key, value in model.state_dict().items() if not key.startswith("vocoder.")}
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    mismatched = sorted(
        key for key in set(expected) & set(state) if expected[key].shape != state[key].shape
    )
    if missing or unexpected or mismatched:
        raise ValueError(
            "Stage2 state is incompatible: "
            f"missing={missing[:8]}, unexpected={unexpected[:8]}, shape_mismatch={mismatched[:8]}"
        )
    with torch.no_grad():
        for key, tensor in state.items():
            expected[key].copy_(tensor)


def load_whispervc_model(
    bundle_path: str | Path,
    device: str | torch.device = "cpu",
) -> torch.nn.Module:
    model = build_whispervc_model()
    _load_stage2(model, load_component(bundle_path, "stage2"))
    model.vocoder.model.load_state_dict(load_component(bundle_path, "hifigan"), strict=True)
    model.to(torch.device(device)).eval()
    return model
