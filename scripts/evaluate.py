#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoTokenizer

from msmarco_hybrid.config import load_config, save_json
from msmarco_hybrid.data.prepare import read_qrels, read_tsv_map
from msmarco_hybrid.eval.metrics import (
    compute_metrics,
    file_size_gb,
    latency_summary_ms,
    paired_bootstrap_ci,
)
from msmarco_hybrid.eval.report import render_report
from msmarco_hybrid.retrieval.bm25 import BM25Retriever
from msmarco_hybrid.retrieval.dense import TextEncoder, maybe_prefix_for_e5
from msmarco_hybrid.retrieval.faiss_index import load_faiss_index, search_index
from msmarco_hybrid.retrieval.fusion import reciprocal_rank_fusion
from msmarco_hybrid.utils.files import ensure_dir
from msmarco_hybrid.utils.logging_utils import configure_logging
from msmarco_hybrid.utils.reproducibility import set_global_seed

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate baseline + hybrid + ablations")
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


def _bm25_rankings(
    bm25: BM25Retriever,
    queries: dict[str, str],
    top_k: int,
    warmup: int,
) -> tuple[dict[str, list[str]], list[float]]:
    rankings: dict[str, list[str]] = {}
    latencies = []
    for idx, (qid, query) in enumerate(queries.items()):
        start = perf_counter()
        ranked = bm25.search(query, top_k=top_k)
        elapsed_ms = (perf_counter() - start) * 1000.0
        if idx >= warmup:
            latencies.append(elapsed_ms)
        rankings[qid] = [doc_id for doc_id, _ in ranked]
    return rankings, latencies


def _dense_rankings(
    run_name: str,
    cfg: dict,
    queries: dict[str, str],
    checkpoints_dir: Path,
    warmup: int,
) -> tuple[dict[str, list[str]], list[float], float, Path]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = cfg["model"]

    run_root = checkpoints_dir / "dense" / run_name
    model_dir = run_root / "encoder"
    index_path = run_root / "dense.index"
    doc_ids_path = run_root / "doc_ids.json"

    with doc_ids_path.open("r", encoding="utf-8") as handle:
        doc_ids = json.load(handle)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    encoder = TextEncoder(str(model_dir)).to(device)
    encoder.eval()
    index = load_faiss_index(index_path)

    top_k = int(cfg["retrieval"]["dense_top_k"])
    rankings: dict[str, list[str]] = {}
    latencies: list[float] = []

    with torch.inference_mode():
        for idx, (qid, query) in enumerate(queries.items()):
            prefixed_query = maybe_prefix_for_e5([query], model_cfg["backbone_name"], kind="query")
            start = perf_counter()
            tokens = tokenizer(
                prefixed_query,
                padding=True,
                truncation=True,
                max_length=int(model_cfg["max_length"]),
                return_tensors="pt",
            )
            tokens = {key: value.to(device) for key, value in tokens.items()}
            embedding = encoder(tokens["input_ids"], tokens["attention_mask"]).cpu().numpy().astype(np.float32)
            scores, indices = search_index(index, embedding, top_k=top_k)
            elapsed_ms = (perf_counter() - start) * 1000.0
            if idx >= warmup:
                latencies.append(elapsed_ms)

            doc_ranking = []
            for position in indices[0]:
                if position < 0:
                    continue
                doc_ranking.append(doc_ids[position])
            rankings[qid] = doc_ranking

    return rankings, latencies, file_size_gb(index_path), index_path


def _fuse_rankings(
    bm25_rankings: dict[str, list[str]],
    dense_rankings: dict[str, list[str]],
    top_k: int,
    rrf_k: int,
) -> dict[str, list[str]]:
    fused: dict[str, list[str]] = {}
    for qid in bm25_rankings:
        sparse = [(doc_id, 1.0) for doc_id in bm25_rankings.get(qid, [])]
        dense = [(doc_id, 1.0) for doc_id in dense_rankings.get(qid, [])]
        fused[qid] = [doc_id for doc_id, _ in reciprocal_rank_fusion([sparse, dense], top_k=top_k, rrf_k=rrf_k)]
    return fused


def main() -> None:
    args = parse_args()
    configure_logging(verbose=args.verbose)
    cfg = load_config(args.config, overrides=args.override)

    repro_cfg = cfg["reproducibility"]
    set_global_seed(seed=int(repro_cfg["seed"]), deterministic=bool(repro_cfg["deterministic"]))

    metadata = _load_metadata(cfg["data"]["processed_dir"])
    queries_dev = read_tsv_map(metadata["queries_dev_path"])
    qrels = read_qrels(metadata["qrels_path"])

    checkpoints_dir = Path(cfg["project"]["checkpoints_dir"])
    artifacts_dir = ensure_dir(cfg["project"]["artifacts_dir"])

    bm25_path = checkpoints_dir / "bm25" / "index.pkl"
    if not bm25_path.exists():
        raise FileNotFoundError(f"Missing BM25 index. Run training first: {bm25_path}")

    bm25 = BM25Retriever.load(bm25_path)
    warmup = int(cfg["evaluation"]["latency_warmup_queries"])
    bm25_rankings, bm25_latencies = _bm25_rankings(
        bm25=bm25,
        queries=queries_dev,
        top_k=int(cfg["retrieval"]["bm25_top_k"]),
        warmup=warmup,
    )

    dense_runs = {
        "hybrid_distilled": "hybrid_distilled",
        "ablation_no_distillation": "ablation_no_distillation",
        "ablation_random_negatives": "ablation_random_negatives",
    }

    dense_rankings_cache: dict[str, dict[str, list[str]]] = {}
    dense_latency_cache: dict[str, list[float]] = {}
    dense_index_size_cache: dict[str, float] = {}

    for system_name, run_name in dense_runs.items():
        rankings, latencies, index_size_gb, _ = _dense_rankings(
            run_name=run_name,
            cfg=cfg,
            queries=queries_dev,
            checkpoints_dir=checkpoints_dir,
            warmup=warmup,
        )
        dense_rankings_cache[system_name] = rankings
        dense_latency_cache[system_name] = latencies
        dense_index_size_cache[system_name] = index_size_gb

    systems = {}
    bm25_metrics = compute_metrics(bm25_rankings, qrels)
    systems["bm25_only"] = {
        "metrics": {k: v for k, v in bm25_metrics.items() if k != "per_query_rr"},
        "per_query_rr": bm25_metrics["per_query_rr"],
        "latency_ms": latency_summary_ms(bm25_latencies),
        "index_size_gb": file_size_gb(bm25_path),
    }

    fused_main = _fuse_rankings(
        bm25_rankings,
        dense_rankings_cache["hybrid_distilled"],
        top_k=int(cfg["retrieval"]["top_k"]),
        rrf_k=int(cfg["fusion"]["rrf_k"]),
    )
    fused_no_dist = _fuse_rankings(
        bm25_rankings,
        dense_rankings_cache["ablation_no_distillation"],
        top_k=int(cfg["retrieval"]["top_k"]),
        rrf_k=int(cfg["fusion"]["rrf_k"]),
    )
    fused_random = _fuse_rankings(
        bm25_rankings,
        dense_rankings_cache["ablation_random_negatives"],
        top_k=int(cfg["retrieval"]["top_k"]),
        rrf_k=int(cfg["fusion"]["rrf_k"]),
    )

    system_rankings = {
        "hybrid_distilled": (fused_main, dense_latency_cache["hybrid_distilled"], dense_index_size_cache["hybrid_distilled"]),
        "ablation_no_distillation": (
            fused_no_dist,
            dense_latency_cache["ablation_no_distillation"],
            dense_index_size_cache["ablation_no_distillation"],
        ),
        "ablation_dense_only": (
            dense_rankings_cache["hybrid_distilled"],
            dense_latency_cache["hybrid_distilled"],
            dense_index_size_cache["hybrid_distilled"],
        ),
        "ablation_random_negatives": (
            fused_random,
            dense_latency_cache["ablation_random_negatives"],
            dense_index_size_cache["ablation_random_negatives"],
        ),
    }

    bm25_index_size = file_size_gb(bm25_path)
    for system_name, (rankings, latencies, dense_index_size) in system_rankings.items():
        metrics = compute_metrics(rankings, qrels)
        if system_name == "ablation_dense_only":
            total_index_size = dense_index_size
        else:
            total_index_size = dense_index_size + bm25_index_size

        systems[system_name] = {
            "metrics": {k: v for k, v in metrics.items() if k != "per_query_rr"},
            "per_query_rr": metrics["per_query_rr"],
            "latency_ms": latency_summary_ms(latencies),
            "index_size_gb": total_index_size,
        }

    ci_results = {}
    baseline_rr = systems["bm25_only"]["per_query_rr"]
    for system_name, payload in systems.items():
        if system_name == "bm25_only":
            continue
        ci_results[system_name] = paired_bootstrap_ci(
            baseline_rr=baseline_rr,
            candidate_rr=payload["per_query_rr"],
            samples=int(cfg["evaluation"]["bootstrap_samples"]),
            confidence_level=float(cfg["evaluation"]["confidence_level"]),
            seed=int(cfg["reproducibility"]["seed"]),
        )

    final_results = {
        "config_path": args.config,
        "seed": int(cfg["reproducibility"]["seed"]),
        "deterministic": bool(cfg["reproducibility"]["deterministic"]),
        "systems": {},
        "paired_bootstrap_ci_vs_bm25": ci_results,
    }

    for system_name, payload in systems.items():
        final_results["systems"][system_name] = {
            "metrics": payload["metrics"],
            "latency_ms": payload["latency_ms"],
            "index_size_gb": payload["index_size_gb"],
        }

    results_path = Path(cfg["evaluation"]["results_path"])
    report_path = Path(cfg["evaluation"]["report_path"])
    save_json(final_results, results_path)

    report_text = render_report(final_results)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as handle:
        handle.write(report_text)

    LOGGER.info("Wrote results: %s", results_path)
    LOGGER.info("Wrote report: %s", report_path)


if __name__ == "__main__":
    main()
