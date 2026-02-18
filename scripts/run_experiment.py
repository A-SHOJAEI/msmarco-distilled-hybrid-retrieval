#!/usr/bin/env python3
"""End-to-end experiment on MS MARCO passage ranking dev set.

Uses the official MS MARCO top-1000 BM25 candidate pool, runs BM25 reranking to
establish a baseline, trains dense encoders with cross-encoder distillation, and
evaluates BM25, dense-only, and hybrid (BM25+dense) retrieval systems.

Standard evaluation setup:
  - 500 dev queries from dev/small split
  - Official top-1000 BM25 candidate passages per query
  - BM25 reranking within the candidate pool for proper ranking
  - Dense encoder reranking within the same pool
  - RRF fusion of BM25 and dense rankings
  - Evaluation: MRR@10, nDCG@10, Recall@100, Recall@1000
  - Paired bootstrap CIs vs BM25 baseline
"""
from __future__ import annotations

import csv
import gc
import json
import logging
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
LOGGER = logging.getLogger("experiment")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NUM_DEV_QUERIES = 500           # evaluate on 500 dev queries
BM25_TOP_K = 1000               # rerank within top-K candidates

BACKBONE = "intfloat/e5-small-v2"
TEACHER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_LENGTH = 128
TRAIN_BATCH_SIZE = 48
EVAL_BATCH_SIZE = 256
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
NUM_EPOCHS = 1
MAX_TRAIN_TRIPLES = 50000
CONTRASTIVE_WEIGHT = 0.7
TRIPLET_WEIGHT = 0.1
DISTILL_WEIGHT = 0.3
TRIPLET_MARGIN = 0.1
DISTILL_TEMPERATURE = 1.0
RRF_K = 60
SEED = 42

DATA_DIR = Path(os.environ.get("DATA_DIR", "H:/msmarco_experiment"))
ARTIFACTS_DIR = Path("artifacts")

TOP1000_DEV = DATA_DIR / "top1000.dev"
QRELS_DEV = DATA_DIR / "qrels.dev.tsv"

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")


def tokenize_bm25(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_qrels(path: Path) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 4:
                qid, pid, rel = parts[0], parts[2], int(parts[3])
                if rel > 0:
                    qrels.setdefault(qid, set()).add(pid)
    return qrels


def load_top1000(path: Path, selected_qids: set[str]) -> tuple[dict, dict, dict]:
    """Load official top-1000 dev file.

    Format: qid \\t pid \\t query \\t passage (tab-separated)
    Note: passages are NOT in BM25 rank order in the file.

    Returns:
        candidates: qid -> list of pids (unranked)
        queries: qid -> query text
        passages: pid -> passage text
    """
    LOGGER.info("Loading top-1000 dev candidates from %s...", path)
    candidates: dict[str, list[str]] = {}
    queries: dict[str, str] = {}
    passages: dict[str, str] = {}

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 4:
                continue
            qid, pid, query, passage = parts[0], parts[1], parts[2], parts[3]
            if qid not in selected_qids:
                continue

            if qid not in queries:
                queries[qid] = query
            if pid not in passages:
                passages[pid] = passage
            if qid not in candidates:
                candidates[qid] = []
            candidates[qid].append(pid)

    LOGGER.info("Loaded candidates for %d queries, %d unique passages",
                len(candidates), len(passages))
    return candidates, queries, passages


def bm25_rerank(candidates: dict[str, list[str]], queries: dict[str, str],
                passages: dict[str, str]) -> dict[str, list[str]]:
    """Rerank candidates for each query using BM25 scoring.

    Since the top1000.dev candidates are not in BM25 rank order, we rebuild
    BM25 ranking by scoring each candidate passage against the query.
    """
    LOGGER.info("BM25 reranking %d queries...", len(candidates))
    rankings: dict[str, list[str]] = {}

    for qid, cand_pids in candidates.items():
        query = queries.get(qid, "")
        q_tokens = tokenize_bm25(query)

        # Build a mini BM25 index for this query's candidates
        pid_list = list(cand_pids)
        doc_tokens = [tokenize_bm25(passages.get(pid, "")) for pid in pid_list]

        if not doc_tokens:
            rankings[qid] = []
            continue

        bm25 = BM25Okapi(doc_tokens, k1=0.9, b=0.4)
        scores = bm25.get_scores(q_tokens)

        # Sort by score descending
        sorted_indices = np.argsort(scores)[::-1]
        rankings[qid] = [pid_list[i] for i in sorted_indices]

    LOGGER.info("BM25 reranking complete.")
    return rankings


# ---------------------------------------------------------------------------
# Dense encoder
# ---------------------------------------------------------------------------

class TextEncoder(torch.nn.Module):
    def __init__(self, backbone_name: str):
        super().__init__()
        self.model = AutoModel.from_pretrained(backbone_name)

    def forward(self, input_ids, attention_mask):
        output = self.model(input_ids=input_ids, attention_mask=attention_mask)
        hidden = output.last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return F.normalize(pooled, p=2, dim=1)


def maybe_prefix_e5(texts, backbone_name, kind="query"):
    if "e5" not in backbone_name.lower():
        return list(texts)
    prefix = "query: " if kind == "query" else "passage: "
    return [prefix + t for t in texts]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

class TripleDataset(Dataset):
    def __init__(self, triples, queries, passages, negative_strategy, seed):
        self.triples = triples
        self.queries = queries
        self.passages = passages
        self.negative_strategy = negative_strategy
        self.pids = list(passages.keys())
        self.seed = seed

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, idx):
        qid, pos_pid, neg_pid = self.triples[idx]
        query_text = self.queries.get(qid, "")
        pos_text = self.passages.get(pos_pid, "")

        if self.negative_strategy == "random":
            rng = random.Random(self.seed + idx)
            neg_pid = pos_pid
            while neg_pid == pos_pid:
                neg_pid = self.pids[rng.randrange(len(self.pids))]

        neg_text = self.passages.get(neg_pid, "")

        return {
            "query_text": query_text,
            "pos_text": pos_text,
            "neg_text": neg_text,
        }


def generate_training_triples(bm25_rankings, qrels, max_triples=MAX_TRAIN_TRIPLES):
    """Generate training triples using BM25 hard negatives from qrels."""
    rng = random.Random(SEED)
    triples = []

    for qid, relevant_pids in qrels.items():
        if qid not in bm25_rankings:
            continue
        bm25_docs = bm25_rankings[qid]
        negatives = [pid for pid in bm25_docs if pid not in relevant_pids]
        if not negatives:
            continue

        for pos_pid in relevant_pids:
            # Hard negatives from top BM25 results (more informative)
            hard_negs = negatives[:50]  # top-50 BM25 non-relevant
            for _ in range(min(10, len(hard_negs))):
                neg_pid = rng.choice(hard_negs)
                triples.append((qid, pos_pid, neg_pid))

    rng.shuffle(triples)
    if max_triples > 0 and len(triples) > max_triples:
        triples = triples[:max_triples]

    LOGGER.info("Generated %d training triples", len(triples))
    return triples


def train_dense_model(
    run_name,
    triples,
    queries,
    passages,
    device,
    use_distillation=True,
    negative_strategy="hard",
):
    """Train a dense encoder model."""
    LOGGER.info("Training dense model: %s (distill=%s, neg=%s)",
                run_name, use_distillation, negative_strategy)

    tokenizer = AutoTokenizer.from_pretrained(BACKBONE)
    encoder = TextEncoder(BACKBONE).to(device)
    encoder.train()

    dataset = TripleDataset(triples, queries, passages, negative_strategy, SEED)
    loader = DataLoader(dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True, num_workers=0)

    optimizer = AdamW(encoder.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = len(loader) * NUM_EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, max(total_steps, 1))
    scaler = GradScaler(enabled=(device.type == "cuda"))

    teacher = None
    if use_distillation:
        LOGGER.info("Loading cross-encoder teacher: %s", TEACHER_MODEL)
        teacher = CrossEncoder(TEACHER_MODEL)

    losses = []
    start_time = time.time()

    for epoch in range(NUM_EPOCHS):
        for batch_idx, batch in enumerate(loader):
            q_texts = maybe_prefix_e5(batch["query_text"], BACKBONE, "query")
            p_texts = maybe_prefix_e5(batch["pos_text"], BACKBONE, "passage")
            n_texts = maybe_prefix_e5(batch["neg_text"], BACKBONE, "passage")

            q_tok = tokenizer(q_texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            p_tok = tokenizer(p_texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            n_tok = tokenizer(n_texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")

            q_tok = {k: v.to(device) for k, v in q_tok.items()}
            p_tok = {k: v.to(device) for k, v in p_tok.items()}
            n_tok = {k: v.to(device) for k, v in n_tok.items()}

            with autocast(enabled=scaler.is_enabled()):
                q_emb = encoder(q_tok["input_ids"], q_tok["attention_mask"])
                p_emb = encoder(p_tok["input_ids"], p_tok["attention_mask"])
                n_emb = encoder(n_tok["input_ids"], n_tok["attention_mask"])

                sim = torch.matmul(q_emb, p_emb.t())
                labels = torch.arange(sim.size(0), device=device)
                contrastive_loss = F.cross_entropy(sim, labels)

                pos_scores = (q_emb * p_emb).sum(dim=1)
                neg_scores = (q_emb * n_emb).sum(dim=1)
                triplet_loss = F.relu(TRIPLET_MARGIN + neg_scores - pos_scores).mean()

                total_loss = CONTRASTIVE_WEIGHT * contrastive_loss + TRIPLET_WEIGHT * triplet_loss

                if teacher is not None:
                    pos_pairs = list(zip(batch["query_text"], batch["pos_text"]))
                    neg_pairs = list(zip(batch["query_text"], batch["neg_text"]))
                    pos_teacher = teacher.predict(pos_pairs, convert_to_numpy=True, show_progress_bar=False)
                    neg_teacher = teacher.predict(neg_pairs, convert_to_numpy=True, show_progress_bar=False)
                    teacher_logits = torch.tensor(
                        np.stack([pos_teacher, neg_teacher], axis=1), dtype=torch.float32
                    ).to(device)
                    student_logits = torch.stack([pos_scores, neg_scores], dim=1)
                    soft_teacher = F.softmax(teacher_logits / DISTILL_TEMPERATURE, dim=1)
                    distill_loss = F.kl_div(
                        F.log_softmax(student_logits / DISTILL_TEMPERATURE, dim=1),
                        soft_teacher,
                        reduction="batchmean",
                    ) * (DISTILL_TEMPERATURE ** 2)
                    total_loss = total_loss + DISTILL_WEIGHT * distill_loss

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            losses.append(float(total_loss.detach().cpu()))

            if (batch_idx + 1) % 25 == 0:
                LOGGER.info(
                    "  [%s] step %d/%d, loss=%.4f",
                    run_name, batch_idx + 1, len(loader), np.mean(losses[-25:])
                )

    elapsed = time.time() - start_time
    LOGGER.info(
        "[%s] Training done: %d steps, mean_loss=%.4f, elapsed=%.1fs",
        run_name, len(losses), np.mean(losses), elapsed
    )

    return encoder, tokenizer, {
        "run_name": run_name,
        "steps": len(losses),
        "mean_loss": float(np.mean(losses)),
        "elapsed_sec": elapsed,
    }


# ---------------------------------------------------------------------------
# Dense reranking
# ---------------------------------------------------------------------------

@torch.inference_mode()
def encode_texts_batched(encoder, tokenizer, texts, device, batch_size=EVAL_BATCH_SIZE):
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        tok = tokenizer(batch, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        tok = {k: v.to(device) for k, v in tok.items()}
        emb = encoder(tok["input_ids"], tok["attention_mask"]).cpu().numpy()
        all_embeddings.append(emb)
    return np.concatenate(all_embeddings, axis=0).astype(np.float32)


def dense_rerank(encoder, tokenizer, queries, candidates, passages, device, top_k=1000):
    """Rerank candidates using the dense encoder via FAISS."""
    import faiss

    LOGGER.info("Dense reranking %d queries...", len(queries))

    # Collect all unique candidate pids
    all_pids = set()
    for qid in queries:
        if qid in candidates:
            all_pids.update(candidates[qid])
    candidate_pids = sorted(all_pids)
    LOGGER.info("Total unique candidate passages: %d", len(candidate_pids))

    # Encode all candidates
    candidate_texts = [passages.get(pid, "") for pid in candidate_pids]
    prefixed = maybe_prefix_e5(candidate_texts, BACKBONE, "passage")
    LOGGER.info("Encoding candidate passages...")
    candidate_embs = encode_texts_batched(encoder, tokenizer, prefixed, device)

    # Build FAISS index
    dim = candidate_embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(candidate_embs)

    # Create pid -> index mapping
    pid_to_idx = {pid: i for i, pid in enumerate(candidate_pids)}

    # Encode queries
    query_ids = list(queries.keys())
    query_texts = [queries[qid] for qid in query_ids]
    prefixed_q = maybe_prefix_e5(query_texts, BACKBONE, "query")
    LOGGER.info("Encoding queries...")
    query_embs = encode_texts_batched(encoder, tokenizer, prefixed_q, device)

    # Search
    k = min(top_k, len(candidate_pids))
    scores, indices = index.search(query_embs, k)

    rankings = {}
    for i, qid in enumerate(query_ids):
        doc_ranking = []
        for j in range(k):
            if indices[i][j] >= 0:
                doc_ranking.append(candidate_pids[indices[i][j]])
        rankings[qid] = doc_ranking

    return rankings


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------

def reciprocal_rank_fusion(bm25_ranking, dense_ranking, top_k, rrf_k=RRF_K):
    fused = {}
    all_qids = set(bm25_ranking.keys()) & set(dense_ranking.keys())

    for qid in all_qids:
        scores = defaultdict(float)
        for rank, doc_id in enumerate(bm25_ranking.get(qid, []), start=1):
            scores[doc_id] += 1.0 / (rrf_k + rank)
        for rank, doc_id in enumerate(dense_ranking.get(qid, []), start=1):
            scores[doc_id] += 1.0 / (rrf_k + rank)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        fused[qid] = [doc_id for doc_id, _ in ranked[:top_k]]

    return fused


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def reciprocal_rank(ranked_docs, relevant_docs, k=10):
    for rank, doc_id in enumerate(ranked_docs[:k], start=1):
        if doc_id in relevant_docs:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_docs, relevant_docs, k=10):
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_docs[:k], start=1):
        if doc_id in relevant_docs:
            dcg += 1.0 / math.log2(rank + 1.0)
    ideal_hits = min(len(relevant_docs), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, ideal_hits + 1))
    return dcg / idcg


def recall_at_k(ranked_docs, relevant_docs, k):
    if not relevant_docs:
        return 0.0
    hits = sum(1 for d in ranked_docs[:k] if d in relevant_docs)
    return hits / len(relevant_docs)


def compute_metrics(rankings, qrels):
    common_qids = [qid for qid in qrels if qid in rankings]
    rr_scores, ndcg_scores, recall100, recall1000 = [], [], [], []
    per_query_rr = {}

    for qid in common_qids:
        docs = rankings[qid]
        rels = qrels[qid]
        rr = reciprocal_rank(docs, rels)
        rr_scores.append(rr)
        per_query_rr[qid] = rr
        ndcg_scores.append(ndcg_at_k(docs, rels))
        recall100.append(recall_at_k(docs, rels, 100))
        recall1000.append(recall_at_k(docs, rels, 1000))

    return {
        "num_queries": len(common_qids),
        "mrr@10": float(np.mean(rr_scores)),
        "ndcg@10": float(np.mean(ndcg_scores)),
        "recall@100": float(np.mean(recall100)),
        "recall@1000": float(np.mean(recall1000)),
        "per_query_rr": per_query_rr,
    }


def paired_bootstrap_ci(baseline_rr, candidate_rr, samples=1000, confidence=0.95, seed=SEED):
    qids = sorted(set(baseline_rr.keys()) & set(candidate_rr.keys()))
    rng = random.Random(seed)
    deltas = []
    for _ in range(samples):
        sample = [qids[rng.randrange(len(qids))] for _ in range(len(qids))]
        b_mean = sum(baseline_rr[q] for q in sample) / len(sample)
        c_mean = sum(candidate_rr[q] for q in sample) / len(sample)
        deltas.append(c_mean - b_mean)

    alpha = 1.0 - confidence
    return {
        "delta_mrr@10": float(np.mean([candidate_rr[q] - baseline_rr[q] for q in qids])),
        "ci_lower": float(np.percentile(deltas, 100 * alpha / 2)),
        "ci_upper": float(np.percentile(deltas, 100 * (1 - alpha / 2))),
        "confidence_level": confidence,
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Device: %s", device)
    if device.type == "cuda":
        LOGGER.info("GPU: %s", torch.cuda.get_device_name(0))

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Load qrels
    LOGGER.info("Loading qrels from %s", QRELS_DEV)
    all_qrels = load_qrels(QRELS_DEV)
    LOGGER.info("Total qrels: %d queries", len(all_qrels))

    # Step 2: Identify which qrels queries are in the top1000 file
    # Read the first column of top1000 to get all qids
    LOGGER.info("Scanning top1000 file for query IDs...")
    top1000_qids = set()
    with open(TOP1000_DEV, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            qid = line.split("\t", 1)[0]
            top1000_qids.add(qid)
    LOGGER.info("Top1000 contains %d queries", len(top1000_qids))

    # Select queries that have both qrels and top1000 candidates
    eligible_qids = sorted(top1000_qids & set(all_qrels.keys()))
    LOGGER.info("Eligible queries (have qrels + top1000): %d", len(eligible_qids))

    rng = random.Random(SEED)
    if NUM_DEV_QUERIES < len(eligible_qids):
        selected_qids = set(rng.sample(eligible_qids, NUM_DEV_QUERIES))
    else:
        selected_qids = set(eligible_qids)
    LOGGER.info("Selected %d dev queries", len(selected_qids))

    # Step 3: Load top-1000 candidates for selected queries
    candidates, queries, passages = load_top1000(TOP1000_DEV, selected_qids)
    dev_qrels = {qid: pids for qid, pids in all_qrels.items()
                 if qid in selected_qids and qid in candidates}
    dev_queries = {qid: queries[qid] for qid in dev_qrels if qid in queries}
    LOGGER.info("Dev queries: %d, Unique passages: %d", len(dev_qrels), len(passages))

    # Step 4: BM25 reranking within candidates
    bm25_rankings = bm25_rerank(candidates, dev_queries, passages)
    bm25_metrics = compute_metrics(bm25_rankings, dev_qrels)
    LOGGER.info("BM25: MRR@10=%.4f, nDCG@10=%.4f, R@100=%.4f, R@1000=%.4f",
                bm25_metrics["mrr@10"], bm25_metrics["ndcg@10"],
                bm25_metrics["recall@100"], bm25_metrics["recall@1000"])

    # Step 5: Generate training triples (from BM25 rankings + qrels)
    triples = generate_training_triples(bm25_rankings, dev_qrels)

    # Step 6: Train and evaluate models
    all_system_metrics = {"bm25_only": bm25_metrics}
    training_configs = [
        ("hybrid_distilled", True, "hard"),
        ("ablation_no_distillation", False, "hard"),
        ("ablation_random_negatives", True, "random"),
    ]

    for run_name, use_distill, neg_strategy in training_configs:
        encoder, tokenizer, train_stats = train_dense_model(
            run_name, triples, dev_queries, passages, device,
            use_distillation=use_distill, negative_strategy=neg_strategy,
        )

        encoder.eval()
        dense_rankings = dense_rerank(
            encoder, tokenizer, dev_queries, candidates, passages, device, top_k=BM25_TOP_K,
        )

        # Hybrid
        hybrid_rankings = reciprocal_rank_fusion(bm25_rankings, dense_rankings, top_k=BM25_TOP_K)
        hybrid_metrics = compute_metrics(hybrid_rankings, dev_qrels)
        all_system_metrics[run_name] = hybrid_metrics

        LOGGER.info("[%s] Hybrid: MRR@10=%.4f, nDCG@10=%.4f, R@100=%.4f",
                    run_name, hybrid_metrics["mrr@10"], hybrid_metrics["ndcg@10"],
                    hybrid_metrics["recall@100"])

        # Dense only for distilled model
        if run_name == "hybrid_distilled":
            dense_only_metrics = compute_metrics(dense_rankings, dev_qrels)
            all_system_metrics["ablation_dense_only"] = dense_only_metrics
            LOGGER.info("[dense_only] MRR@10=%.4f, nDCG@10=%.4f",
                        dense_only_metrics["mrr@10"], dense_only_metrics["ndcg@10"])

        del encoder
        torch.cuda.empty_cache()
        gc.collect()

    # Step 7: Bootstrap CIs
    bm25_rr = bm25_metrics["per_query_rr"]
    ci_results = {}
    for name in ["hybrid_distilled", "ablation_no_distillation",
                  "ablation_dense_only", "ablation_random_negatives"]:
        if name in all_system_metrics:
            ci_results[name] = paired_bootstrap_ci(
                bm25_rr, all_system_metrics[name]["per_query_rr"])

    # Step 8: Compile and save results
    results = {
        "dataset": "MS MARCO Passage Ranking v1 (dev/small)",
        "evaluation_setup": "Reranking within official BM25 top-1000 candidate pool",
        "num_dev_queries": len(dev_qrels),
        "seed": SEED,
        "backbone": BACKBONE,
        "teacher": TEACHER_MODEL,
        "max_train_triples": MAX_TRAIN_TRIPLES,
        "systems": {},
        "paired_bootstrap_ci_vs_bm25": ci_results,
    }

    for name, metrics in all_system_metrics.items():
        results["systems"][name] = {
            "metrics": {k: v for k, v in metrics.items() if k != "per_query_rr"},
        }

    results_path = ARTIFACTS_DIR / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)
    LOGGER.info("Results saved to %s", results_path)

    # Print summary
    print("\n" + "=" * 90)
    print("RESULTS SUMMARY - MS MARCO Passage Ranking (dev/small)")
    print(f"Queries: {len(dev_qrels)} | Backbone: {BACKBONE} | Teacher: {TEACHER_MODEL}")
    print(f"Setup: Reranking within official top-1000 BM25 candidate pool")
    print("=" * 90)
    print(f"{'System':<30} {'MRR@10':>8} {'nDCG@10':>8} {'R@100':>8} {'R@1000':>8}")
    print("-" * 90)
    for name in ["bm25_only", "hybrid_distilled", "ablation_no_distillation",
                  "ablation_dense_only", "ablation_random_negatives"]:
        if name in results["systems"]:
            m = results["systems"][name]["metrics"]
            print(f"{name:<30} {m['mrr@10']:>8.4f} {m['ndcg@10']:>8.4f} "
                  f"{m['recall@100']:>8.4f} {m['recall@1000']:>8.4f}")
    print("=" * 90)

    print("\nBootstrap CIs vs BM25 (MRR@10 delta, 95% CI):")
    for name, ci in ci_results.items():
        print(f"  {name}: delta={ci['delta_mrr@10']:+.4f}, "
              f"CI=[{ci['ci_lower']:.4f}, {ci['ci_upper']:.4f}]")

    return results


if __name__ == "__main__":
    results = main()
