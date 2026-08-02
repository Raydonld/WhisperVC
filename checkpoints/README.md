# Model directory

Downloaded WhisperVC bundles and the separately obtained WeSpeaker model are stored here. Model files are ignored by Git.

The gated model repository is https://huggingface.co/RaydonLiu/WhisperVC. Request access and run `hf auth login` before downloading:

```bash
python scripts/download_models.py --language cn --accept-wespeaker-license
python scripts/download_models.py --language en --accept-wespeaker-license
```

Run `python scripts/verify_checkpoint.py --language cn` (or `en`) before release or inference.
