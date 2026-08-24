# WhisperVC 推理

[![Demo](https://img.shields.io/badge/Demo-online-blue?logo=googlechrome&logoColor=white)](https://demo-whispervc.github.io/demo-whispervc/) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model-ffd21e?logo=huggingface)](https://huggingface.co/RaydonLiu/WhisperVC) [![arXiv](https://img.shields.io/badge/arXiv-2511.01056-b31b1b?logo=arxiv)](https://arxiv.org/abs/2511.01056)

WhisperVC 中英文单音频推理代码。论文见 [arXiv](https://arxiv.org/abs/2511.01056)。

## 环境安装

使用 Python 3.10 或更高版本。先安装与 CUDA 环境匹配的 PyTorch 和 TorchAudio，再运行：

```bash
pip install -e .
```

## 下载权值

[模型仓库](https://huggingface.co/RaydonLiu/WhisperVC)采用自动审批的 gated 访问。先在网页申请访问并完成本地登录，再下载对应语言的 bundle：

```bash
hf auth login
python scripts/download_models.py \
  --repo-id RaydonLiu/WhisperVC \
  --language cn \
  --accept-wespeaker-license
```

英文权值将 `--language` 改为 `en` 后再次运行。每个 bundle 包含 Stage2、HiFiGAN、Gate 和 Whisper Flamingo encoder/adapter 权值。

下载后可运行 `python scripts/verify_checkpoint.py --language cn`（或 `en`）校验 bundle。

WeSpeaker 权值从[官方发布地址](https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md)单独下载，不合并、不二次分发。使用前请确认上游模型和 [VoxBlink2 数据集许可](https://github.com/VoxBlink2/ScriptsForVoxBlink2#license)。

## 单音频推理

```bash
python scripts/infer_single.py \
  --input path/to/whisper.wav \
  --output path/to/generated.wav \
  --mode w2n \
  --ref-audio path/to/reference_speaker.wav \
  --language cn
```

`w2n` 将输入视为耳语，`vc` 将输入视为正常语音，`auto` 使用 bundle 内的 Gate 自动判断。不传 `--ref-audio` 时，输入音频同时作为说话人参考音频。

## 引用

如果 WhisperVC 对你的研究有帮助，请引用：

```bibtex
@article{liu2025whispervc,
  title = {WhisperVC: Decoupled Cross-Domain Alignment and Speech Generation for Low-Resource Whisper-to-Normal Conversion},
  author = {Dong Liu and Juan Liu and Wei Ju and Yao Tian and Ming Li},
  journal = {arXiv preprint arXiv:2511.01056},
  year = {2025}
}
```

## 许可证

源代码采用 Apache-2.0；WhisperVC 模型权值采用 CC BY-NC-SA 4.0，仅限非商业用途。训练数据为 AISHELL6-Whisper、wTIMIT 和 LibriTTS。
