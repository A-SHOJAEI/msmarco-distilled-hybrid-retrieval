from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(
    runs: list[list[tuple[str, float]]],
    top_k: int,
    rrf_k: int = 60,
) -> list[tuple[str, float]]:
    fused_scores: dict[str, float] = defaultdict(float)
    for run in runs:
        for rank, (doc_id, _) in enumerate(run, start=1):
            fused_scores[doc_id] += 1.0 / (rrf_k + rank)
    ranked = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
    return ranked[:top_k]
