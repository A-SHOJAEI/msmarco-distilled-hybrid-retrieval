#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from msmarco_hybrid.config import load_config, save_json
from msmarco_hybrid.data.prepare import read_tsv_map, read_triples
from msmarco_hybrid.retrieval.bm25 import BM25Retriever
from msmarco_hybrid.training.trainer import build_dense_index_for_run, parse_triples, train_run
from msmarco_hybrid.utils.files import ensure_dir
from msmarco_hybrid.utils.logging_utils import configure_logging
from msmarco_hybrid.utils.reproducibility import set_global_seed

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train dense retriever and build indexes")
    parser.add_argument("--config", default="configs/full.yaml", help="Path to YAML config")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Config override in key=value format (can be repeated)",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser.parse_args()


def _load_metadata(processed_dir: str | Path) -> dict:
    metadata_path = Path(processed_dir) / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata file. Run data step first: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    args = parse_args()
    configure_logging(verbose=args.verbose)
    cfg = load_config(args.config, overrides=args.override)

    repro_cfg = cfg["reproducibility"]
    set_global_seed(seed=int(repro_cfg["seed"]), deterministic=bool(repro_cfg["deterministic"]))

    metadata = _load_metadata(cfg["data"]["processed_dir"])
    train_collection_path = metadata.get("collection_train_subset_path", metadata["collection_path"])
    retrieval_collection_path = metadata.get("collection_retrieval_path", metadata["collection_path"])

    queries_train = read_tsv_map(metadata["queries_train_path"])
    train_collection = read_tsv_map(train_collection_path)
    retrieval_collection = read_tsv_map(retrieval_collection_path)

    raw_triples = read_triples(metadata["train_triples_path"])
    triples = parse_triples(raw_triples, max_items=int(cfg["data"]["msmarco"].get("max_train_triples", -1)))

    checkpoints_dir = ensure_dir(cfg["project"]["checkpoints_dir"])
    artifacts_dir = ensure_dir(cfg["project"]["artifacts_dir"])

    bm25_dir = ensure_dir(Path(checkpoints_dir) / "bm25")
    bm25_path = bm25_dir / "index.pkl"
    bm25 = BM25Retriever.build(
        retrieval_collection,
        k1=float(cfg["retrieval"]["bm25"]["k1"]),
        b=float(cfg["retrieval"]["bm25"]["b"]),
    )
    bm25.save(bm25_path)
    LOGGER.info("Saved BM25 index: %s", bm25_path)

    run_summaries = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_configs: dict = cfg["training"]["runs"]
    dense_root = ensure_dir(Path(checkpoints_dir) / "dense")
    for run_name, run_cfg in run_configs.items():
        LOGGER.info("Training run '%s'", run_name)
        train_metrics = train_run(
            run_name=run_name,
            run_cfg=run_cfg,
            base_config=cfg,
            queries_train=queries_train,
            collection=train_collection,
            triples=triples,
            output_root=Path(dense_root),
            device=device,
        )
        index_stats = build_dense_index_for_run(
            run_name=run_name,
            base_config=cfg,
            collection=retrieval_collection,
            output_root=Path(dense_root),
            device=device,
        )
        run_summaries[run_name] = {
            "train": train_metrics,
            "index": index_stats,
        }

    summary = {
        "config_path": args.config,
        "seed": int(repro_cfg["seed"]),
        "deterministic": bool(repro_cfg["deterministic"]),
        "bm25_index_path": str(bm25_path),
        "runs": run_summaries,
    }
    summary_path = Path(artifacts_dir) / "train_summary.json"
    save_json(summary, summary_path)
    LOGGER.info("Wrote training summary: %s", summary_path)


if __name__ == "__main__":
    main()
