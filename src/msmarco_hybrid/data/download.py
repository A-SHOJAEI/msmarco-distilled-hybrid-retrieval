"""Download MS MARCO files from the official manifest."""
from __future__ import annotations

import logging
from pathlib import Path

import requests
import yaml

from msmarco_hybrid.utils.files import ensure_dir

LOGGER = logging.getLogger(__name__)


def download_all(
    manifest_path: str | Path,
    output_dir: str | Path,
    timeout_seconds: int = 120,
    chunk_size: int = 1024 * 1024,
) -> None:
    manifest_path = Path(manifest_path)
    output_dir = ensure_dir(output_dir)

    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = yaml.safe_load(handle)

    for entry in manifest.get("files", []):
        filename = entry["filename"]
        url = entry["url"]
        dest = output_dir / filename

        if dest.exists():
            LOGGER.info("Already downloaded: %s", dest)
            continue

        LOGGER.info("Downloading %s -> %s", url, dest)
        response = requests.get(url, stream=True, timeout=timeout_seconds)
        response.raise_for_status()

        tmp_path = dest.with_suffix(dest.suffix + ".partial")
        with tmp_path.open("wb") as out:
            for chunk in response.iter_content(chunk_size=chunk_size):
                out.write(chunk)
        tmp_path.rename(dest)
        LOGGER.info("Saved: %s (%d bytes)", dest, dest.stat().st_size)
