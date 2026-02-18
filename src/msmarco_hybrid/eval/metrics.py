from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np


def reciprocal_rank(ranked_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in relevant_doc_ids:
            dcg += 1.0 / math.log2(rank + 1.0)

    ideal_hits = min(len(relevant_doc_ids), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(rank + 1.0) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    if not relevant_doc_ids:
        return 0.0
    hits = sum(1 for doc_id in ranked_doc_ids[:k] if doc_id in relevant_doc_ids)
    return hits / len(relevant_doc_ids)


def compute_metrics(
    rankings: dict[str, list[str]],
    qrels: dict[str, set[str]],
    mrr_k: int = 10,
    ndcg_k: int = 10,
    recall_ks: tuple[int, int] = (100, 1000),
) -> dict:
    common_qids = [qid for qid in qrels.keys() if qid in rankings]
    if not common_qids:
        raise ValueError("No overlapping qids between rankings and qrels")

    rr_scores = []
    ndcg_scores = []
    recall_scores: dict[int, list[float]] = {k: [] for k in recall_ks}

    for qid in common_qids:
        ranked_doc_ids = rankings[qid]
        relevant_doc_ids = qrels[qid]
        rr_scores.append(reciprocal_rank(ranked_doc_ids, relevant_doc_ids, mrr_k))
        ndcg_scores.append(ndcg_at_k(ranked_doc_ids, relevant_doc_ids, ndcg_k))
        for k in recall_ks:
            recall_scores[k].append(recall_at_k(ranked_doc_ids, relevant_doc_ids, k))

    metrics = {
        "num_queries": len(common_qids),
        "mrr@10": float(np.mean(rr_scores)),
        "ndcg@10": float(np.mean(ndcg_scores)),
        "per_query_rr": {qid: rr for qid, rr in zip(common_qids, rr_scores)},
    }
    for k in recall_ks:
        metrics[f"recall@{k}"] = float(np.mean(recall_scores[k]))

    return metrics


def latency_summary_ms(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(arr.mean()),
    }


def paired_bootstrap_ci(
    baseline_rr: dict[str, float],
    candidate_rr: dict[str, float],
    samples: int,
    confidence_level: float,
    seed: int,
) -> dict[str, float]:
    qids = sorted(set(baseline_rr.keys()).intersection(candidate_rr.keys()))
    if not qids:
        raise ValueError("No overlapping qids for bootstrap")

    rng = random.Random(seed)
    deltas = []
    for _ in range(samples):
        sample_qids = [qids[rng.randrange(len(qids))] for _ in range(len(qids))]
        baseline_mean = sum(baseline_rr[qid] for qid in sample_qids) / len(sample_qids)
        candidate_mean = sum(candidate_rr[qid] for qid in sample_qids) / len(sample_qids)
        deltas.append(candidate_mean - baseline_mean)

    alpha = 1.0 - confidence_level
    lower = np.percentile(deltas, 100.0 * (alpha / 2.0))
    upper = np.percentile(deltas, 100.0 * (1.0 - alpha / 2.0))
    observed_delta = np.mean([candidate_rr[qid] - baseline_rr[qid] for qid in qids])

    return {
        "delta_mrr@10": float(observed_delta),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "confidence_level": float(confidence_level),
        "samples": int(samples),
    }


def file_size_gb(path: str | Path) -> float:
    return Path(path).stat().st_size / (1024.0**3)
