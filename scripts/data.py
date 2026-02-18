#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from msmarco_hybrid.config import load_config, save_yaml
from msmarco_hybrid.data.download import download_all
from msmarco_hybrid.data.prepare import prepare_data
from msmarco_hybrid.utils.files import ensure_dir
from msmarco_hybrid.utils.logging_utils import configure_logging

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and prepare data")
    parser.add_argument("--config", default="configs/full.yaml", help="Path to YAML config")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Config override in key=value format (can be repeated)",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(verbose=args.verbose)
    cfg = load_config(args.config, overrides=args.override)

    data_cfg = cfg["data"]
    ensure_dir(data_cfg["raw_dir"])
    ensure_dir(data_cfg["processed_dir"])

    if data_cfg["mode"] == "msmarco" and data_cfg["download"].get("enabled", True):
        manifest_path = data_cfg["download"]["manifest_path"]
        timeout = int(data_cfg["download"].get("timeout_seconds", 120))
        chunk_size = int(data_cfg["download"].get("chunk_size_bytes", 1024 * 1024))
        download_all(
            manifest_path=manifest_path,
            output_dir=data_cfg["raw_dir"],
            timeout_seconds=timeout,
            chunk_size=chunk_size,
        )
    else:
        LOGGER.info("Skipping download step (mode=%s)", data_cfg["mode"])

    metadata = prepare_data(cfg)
    LOGGER.info("Prepared dataset metadata keys: %s", sorted(metadata.keys()))

    artifacts_dir = ensure_dir(cfg["project"]["artifacts_dir"])
    resolved_cfg_path = Path(artifacts_dir) / "config.resolved.yaml"
    save_yaml(cfg, resolved_cfg_path)
    LOGGER.info("Saved resolved config: %s", resolved_cfg_path)


if __name__ == "__main__":
    main()
