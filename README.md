# Distilled Hybrid Retrieval for MS MARCO Passage Ranking

A hybrid sparse-dense retrieval framework for the MS MARCO passage ranking task. Combines BM25 with a distilled dense dual-encoder, fused via Reciprocal Rank Fusion (RRF), and includes ablation studies to isolate the contribution of each component.

## Architecture

The system has four retrieval configurations evaluated against a BM25 baseline:

- **BM25 baseline** -- `rank-bm25` (BM25Okapi) with regex tokenization, `k1=0.9`, `b=0.4`
- **Hybrid distilled** -- BM25 + dense encoder trained with cross-encoder distillation, fused via RRF (`k=60`)
- **Ablation: no distillation** -- BM25 + dense encoder trained without teacher distillation
- **Ablation: dense only** -- Dense retrieval alone (no BM25 fusion)
- **Ablation: random negatives** -- BM25 + distilled dense encoder trained with random negatives instead of BM25 hard negatives

### Dense encoder

- Backbone: `intfloat/e5-small-v2` (mean pooling + L2 normalization)
- Training loss: in-batch contrastive cross-entropy + margin triplet loss + optional KL distillation from teacher
- Teacher: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Index: FAISS flat inner product

### Training details

- Hard negatives sourced from top-50 BM25 non-relevant passages
- Loss weights: contrastive=0.7, triplet=0.1, distillation=0.3
- Triplet margin: 0.1, distillation temperature: 1.0
- Optimizer: AdamW, lr=2e-5, weight_decay=0.01, linear warmup 10%
- Mixed precision (AMP) on GPU

## Evaluation setup

Reranking within the official MS MARCO top-1000 BM25 candidate pool on dev/small:
- 500 dev queries (randomly sampled, seed=42)
- MRR@10, nDCG@10, Recall@100, Recall@1000
- Paired bootstrap confidence intervals vs BM25 (1000 samples, 95% CI)

## Results

No pre-computed results are included in this repository. Run the experiment to generate results on real MS MARCO data.

## Getting started

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (tested on RTX 4090 24 GB)
- ~5 GB disk space for MS MARCO data files

### Installation

```bash
make setup
```

Or manually:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Data download

Download the following files from the [MS MARCO Passage Ranking](https://microsoft.github.io/msmarco/) dataset:

| File | URL |
|------|-----|
| `top1000.dev.tar.gz` | https://msmarco.z22.web.core.windows.net/msmarcoranking/top1000.dev.tar.gz |
| `qrels.dev.tsv` | https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.dev.tsv |

Extract `top1000.dev.tar.gz` to get `top1000.dev`. Place both files in `data/raw/` (or set the `DATA_DIR` environment variable).

For the config-driven pipeline, also download:

| File | URL |
|------|-----|
| `collectionandqueries.tar.gz` | https://msmarco.z22.web.core.windows.net/msmarcoranking/collectionandqueries.tar.gz |
| `qidpidtriples.train.full.2.tsv.gz` | https://msmarco.z22.web.core.windows.net/msmarcoranking/qidpidtriples.train.full.2.tsv.gz |

### Running the experiment

**Standalone experiment** (recommended, runs everything end-to-end):

```bash
DATA_DIR=data/raw python scripts/run_experiment.py
```

This will:
1. Load qrels and top-1000 candidates
2. BM25-rerank candidates to establish the baseline
3. Generate training triples from BM25 hard negatives
4. Train three dense encoder variants (distilled, no-distillation, random-negatives)
5. Evaluate all five systems (BM25, hybrid distilled, no distillation, dense only, random negatives)
6. Compute paired bootstrap CIs vs BM25
7. Save results to `artifacts/results.json`

**Config-driven pipeline** (modular steps):

```bash
make all CONFIG=configs/full.yaml
```

Or step by step:

```bash
make setup
make data CONFIG=configs/full.yaml
make train CONFIG=configs/full.yaml
make eval CONFIG=configs/full.yaml
make report
```

## Project structure

```
configs/
  full.yaml               # Full experiment configuration
  data_manifest.yaml      # MS MARCO download manifest
scripts/
  run_experiment.py       # Standalone end-to-end experiment
  data.py                 # Data download and preparation
  train.py                # Dense encoder training
  evaluate.py             # Evaluation and metrics
  report.py               # Markdown report generation
  download_data.sh        # Shell wrapper for data download
src/msmarco_hybrid/
  config.py               # YAML config loader
  data/
    download.py           # HTTP download with resume
    prepare.py            # MS MARCO data preparation
  retrieval/
    bm25.py               # BM25 retriever (rank-bm25)
    dense.py              # Dense encoder and text encoding
    faiss_index.py        # FAISS index build/search
    fusion.py             # Reciprocal Rank Fusion
  training/
    trainer.py            # Dense encoder training loop
  eval/
    metrics.py            # MRR, nDCG, Recall, bootstrap CI
    report.py             # Markdown report renderer
  utils/
    files.py              # File hashing and path utilities
    logging_utils.py      # Logging configuration
    reproducibility.py    # Seed and determinism setup
```

## Limitations

- Training uses a single epoch with 50k triples by default; longer training or more data may improve dense retrieval quality.
- FAISS uses a flat index (exact search); approximate nearest neighbor indexes (IVF, HNSW, PQ) are not yet implemented.
- Latency measurements in the config-driven pipeline only capture dense retrieval time, not the full hybrid path.
- The E5 backbone requires query/passage prefixes which adds slight overhead.
