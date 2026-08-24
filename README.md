# WhisperVC Inference

[![Demo](https://img.shields.io/badge/Demo-online-blue?logo=googlechrome&logoColor=white)](https://demo-whispervc.github.io/demo-whispervc/) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model-ffd21e?logo=huggingface)](https://huggingface.co/RaydonLiu/WhisperVC) [![arXiv](https://img.shields.io/badge/arXiv-2511.01056-b31b1b?logo=arxiv)](https://arxiv.org/abs/2511.01056)

Inference-only runtime for Chinese and English WhisperVC models. See the [paper](https://arxiv.org/abs/2511.01056).

## Install

Use Python 3.10 or newer. Install matching PyTorch and TorchAudio builds for your CUDA environment, then run:

```bash
pip install -e .
```

## Download models

The [model repository](https://huggingface.co/RaydonLiu/WhisperVC) uses automatic gated access. Request access in the browser, authenticate locally, and download a language bundle:

```bash
hf auth login
python scripts/download_models.py \
  --repo-id RaydonLiu/WhisperVC \
  --language cn \
  --accept-wespeaker-license
```

Run the command again with `--language en` for English. Each bundle contains Stage2, HiFiGAN, Gate, and Whisper Flamingo encoder/adapter weights.

Verify a downloaded bundle with `python scripts/verify_checkpoint.py --language cn` (or `en`).

The WeSpeaker checkpoint is downloaded separately from the [official release](https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md) and is not redistributed. Review its upstream model and [VoxBlink2 dataset license](https://github.com/VoxBlink2/ScriptsForVoxBlink2#license) before accepting the terms.

## Run one audio file

```bash
python scripts/infer_single.py \
  --input path/to/whisper.wav \
  --output path/to/generated.wav \
  --mode w2n \
  --ref-audio path/to/reference_speaker.wav \
  --language cn
```

`w2n` treats the input as whisper speech, `vc` treats it as normal speech, and `auto` uses the bundled Gate. If `--ref-audio` is omitted, the input is also used as the speaker reference.

## Citation

If you find WhisperVC useful in your research, please cite:

```bibtex
@article{liu2025whispervc,
  title = {WhisperVC: Decoupled Cross-Domain Alignment and Speech Generation for Low-Resource Whisper-to-Normal Conversion},
  author = {Dong Liu and Juan Liu and Wei Ju and Yao Tian and Ming Li},
  journal = {arXiv preprint arXiv:2511.01056},
  year = {2025}
}
```

## License

The source code is licensed under Apache-2.0. WhisperVC model weights are licensed under CC BY-NC-SA 4.0 for non-commercial use. Training data: AISHELL6-Whisper, wTIMIT, and LibriTTS.
