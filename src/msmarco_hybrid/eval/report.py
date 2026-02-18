from __future__ import annotations

from datetime import datetime, timezone


def render_report(results: dict) -> str:
    lines = []
    lines.append("# Distilled Hybrid Retrieval Report")
    lines.append("")
    lines.append(f"Generated at: {datetime.now(timezone.utc).isoformat()}")
    lines.append("")
    lines.append("## Systems")
    lines.append("")

    systems = results.get("systems", {})
    for system_name, payload in systems.items():
        metrics = payload.get("metrics", {})
        latency = payload.get("latency_ms", {})
        index_size = payload.get("index_size_gb", 0.0)
        lines.append(f"### {system_name}")
        lines.append(f"- MRR@10: {metrics.get('mrr@10', 0.0):.4f}")
        lines.append(f"- nDCG@10: {metrics.get('ndcg@10', 0.0):.4f}")
        lines.append(f"- Recall@100: {metrics.get('recall@100', 0.0):.4f}")
        lines.append(f"- Recall@1000: {metrics.get('recall@1000', 0.0):.4f}")
        lines.append(f"- Latency p50/p95 (ms): {latency.get('p50_ms', 0.0):.2f} / {latency.get('p95_ms', 0.0):.2f}")
        lines.append(f"- Index size (GB): {index_size:.4f}")
        lines.append("")

    lines.append("## Paired Bootstrap CIs vs BM25")
    lines.append("")
    for system_name, ci in results.get("paired_bootstrap_ci_vs_bm25", {}).items():
        lines.append(f"- {system_name}: delta={ci['delta_mrr@10']:.4f}, CI=[{ci['ci_lower']:.4f}, {ci['ci_upper']:.4f}]")

    lines.append("")
    lines.append("## Reproducibility")
    lines.append("")
    lines.append(f"- Seed: {results.get('seed')}")
    lines.append(f"- Deterministic mode: {results.get('deterministic')}")
    lines.append(f"- Config: {results.get('config_path')}")

    return "\n".join(lines) + "\n"
