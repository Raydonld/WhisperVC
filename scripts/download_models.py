from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

from whispervc_infer.bundle import verify_bundle


WESPEAKER_URL = "https://wenet.org.cn/downloads?models=wespeaker&version=voxblink2_samresnet34_ft.zip"
WESPEAKER_NAME = "voxblink2_samresnet34_ft"


def _safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    destination = destination.resolve()
    for member in archive.infolist():
        resolved = (destination / member.filename).resolve()
        if destination not in resolved.parents and resolved != destination:
            raise ValueError(f"Unsafe ZIP member: {member.filename}")
    archive.extractall(destination)


def download_wespeaker(output_dir: Path) -> Path:
    target = output_dir / "wespeaker" / WESPEAKER_NAME
    if (target / "avg_model.pt").is_file() and (target / "config.yaml").is_file():
        return target
    if target.exists():
        raise FileExistsError(f"Incomplete WeSpeaker directory exists: {target}")

    with tempfile.TemporaryDirectory(prefix="whispervc_wespeaker_") as temp_dir:
        temp = Path(temp_dir)
        archive_path = temp / f"{WESPEAKER_NAME}.zip"
        with urllib.request.urlopen(WESPEAKER_URL) as response, archive_path.open("wb") as output:
            shutil.copyfileobj(response, output)
        extracted = temp / "extracted"
        extracted.mkdir()
        with zipfile.ZipFile(archive_path) as archive:
            _safe_extract(archive, extracted)
        candidates = [
            path.parent
            for path in extracted.rglob("avg_model.pt")
            if (path.parent / "config.yaml").is_file()
        ]
        if len(candidates) != 1:
            raise RuntimeError(f"Expected one WeSpeaker model in archive, found {len(candidates)}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(candidates[0], target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Download WhisperVC and WeSpeaker models")
    parser.add_argument(
        "--repo-id",
        default="RaydonLiu/WhisperVC",
        help="Hugging Face model repository",
    )
    parser.add_argument("--language", choices=["cn", "en"], default="cn")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--skip-wespeaker", action="store_true")
    parser.add_argument(
        "--accept-wespeaker-license",
        action="store_true",
        help="Acknowledge the upstream model and dataset license terms",
    )
    args = parser.parse_args()

    if not args.skip_wespeaker and not args.accept_wespeaker_license:
        parser.error(
            "WeSpeaker download requires --accept-wespeaker-license after reviewing "
            "the upstream model and dataset terms"
        )

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"whispervc_{args.language}_v1.safetensors"
    checkpoint = Path(
        hf_hub_download(
            repo_id=args.repo_id,
            filename=filename,
            revision=args.revision,
            local_dir=output_dir,
        )
    )
    verify_bundle(checkpoint, language=args.language)
    print(f"WhisperVC: {checkpoint}")

    if not args.skip_wespeaker:
        print(f"WeSpeaker: {download_wespeaker(output_dir)}")


if __name__ == "__main__":
    main()
