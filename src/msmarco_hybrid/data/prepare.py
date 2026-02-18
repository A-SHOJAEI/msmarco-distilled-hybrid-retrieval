"""Prepare MS MARCO data for training and evaluation."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import logging
import random
import tarfile
from pathlib import Path

from msmarco_hybrid.utils.files import ensure_dir

LOGGER = logging.getLogger(__name__)


def read_tsv_map(path: str | Path) -> dict[str, str]:
    """Read a two-column TSV file into a dict mapping id -> text."""
    result: dict[str, str] = {}
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if len(row) >= 2:
                result[row[0]] = row[1]
    return result


def read_qrels(path: str | Path) -> dict[str, set[str]]:
    """Read TREC-format qrels file into dict mapping qid -> set of relevant pids."""
    qrels: dict[str, set[str]] = {}
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if len(row) >= 4:
                qid, _, pid, rel = row[0], row[1], row[2], row[3]
                if int(rel) > 0:
                    qrels.setdefault(qid, set()).add(pid)
    return qrels


def read_triples(path: str | Path) -> list[tuple[str, str, str]]:
    """Read a triples file (TSV, possibly gzipped)."""
    path = Path(path)
    triples: list[tuple[str, str, str]] = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if len(row) >= 3:
                triples.append((row[0], row[1], row[2]))
    return triples


def _hash_select(qid: str, hash_mod: int, hash_keep: int) -> bool:
    """Deterministic subset selection via sha1(qid) % hash_mod < hash_keep."""
    digest = hashlib.sha1(qid.encode("utf-8")).hexdigest()
    return int(digest, 16) % hash_mod < hash_keep


def _prepare_msmarco(cfg: dict) -> dict:
    """Prepare real MS MARCO passage ranking data."""
    data_cfg = cfg["data"]
    raw_dir = Path(data_cfg["raw_dir"])
    processed_dir = ensure_dir(data_cfg["processed_dir"])
    msmarco_cfg = data_cfg["msmarco"]
    files_cfg = msmarco_cfg["files"]

    # Extract collection and queries from tar.gz
    collection_archive = raw_dir / files_cfg["collection_archive"]
    if collection_archive.exists():
        LOGGER.info("Extracting %s", collection_archive)
        with tarfile.open(collection_archive, "r:gz") as tar:
            tar.extractall(path=raw_dir)

    # Extract top1000 dev
    top1000_archive = raw_dir / files_cfg["top1000_dev_archive"]
    if top1000_archive.exists():
        LOGGER.info("Extracting %s", top1000_archive)
        with tarfile.open(top1000_archive, "r:gz") as tar:
            tar.extractall(path=raw_dir)

    collection_path = raw_dir / files_cfg["collection_tsv"]
    queries_dev_path = raw_dir / files_cfg["queries_dev_tsv"]
    qrels_path = raw_dir / files_cfg["qrels_dev"]
    triples_path = raw_dir / files_cfg["triples"]
    top1000_path = raw_dir / files_cfg["top1000_dev_tsv"]

    # Determine dev query subset
    hash_mod = int(msmarco_cfg.get("hash_mod", 1000))
    hash_keep = int(msmarco_cfg.get("hash_keep", 50))

    # Read qrels to find dev queries
    qrels = read_qrels(qrels_path)
    LOGGER.info("Total qrels queries: %d", len(qrels))

    # Filter dev queries by hash
    dev_qids = {qid for qid in qrels if _hash_select(qid, hash_mod, hash_keep)}
    LOGGER.info("Selected %d dev queries (hash_mod=%d, hash_keep=%d)", len(dev_qids), hash_mod, hash_keep)

    # Read full queries dev file and filter
    all_queries_dev = read_tsv_map(queries_dev_path)
    queries_dev = {qid: text for qid, text in all_queries_dev.items() if qid in dev_qids}

    # Filter qrels to selected dev queries
    filtered_qrels: dict[str, set[str]] = {qid: pids for qid, pids in qrels.items() if qid in dev_qids}

    # Get all relevant pids for dev subset
    dev_relevant_pids: set[str] = set()
    for pids in filtered_qrels.values():
        dev_relevant_pids.update(pids)

    # Read top1000 dev to get candidate pids for dev queries
    dev_candidate_pids: set[str] = set()
    if top1000_path.exists():
        LOGGER.info("Reading top1000 dev candidates...")
        with open(top1000_path, "r", encoding="utf-8") as handle:
            reader = csv.reader(handle, delimiter="\t")
            for row in reader:
                if len(row) >= 2:
                    qid, pid = row[0], row[1]
                    if qid in dev_qids:
                        dev_candidate_pids.add(pid)
    dev_candidate_pids.update(dev_relevant_pids)
    LOGGER.info("Dev candidate pids: %d", len(dev_candidate_pids))

    # Read triples to find training queries and their pids
    LOGGER.info("Reading training triples...")
    raw_triples = read_triples(triples_path)
    max_train_triples = int(msmarco_cfg.get("max_train_triples", -1))
    if max_train_triples > 0:
        raw_triples = raw_triples[:max_train_triples]
    LOGGER.info("Using %d training triples", len(raw_triples))

    train_qids: set[str] = set()
    train_pids: set[str] = set()
    for qid, pos_pid, neg_pid in raw_triples:
        train_qids.add(qid)
        train_pids.add(pos_pid)
        train_pids.add(neg_pid)

    # Also need queries for training
    queries_train_path = raw_dir / "queries.train.tsv"
    if queries_train_path.exists():
        all_queries_train = read_tsv_map(queries_train_path)
    else:
        # Fall back: use dev queries that appear in triples
        all_queries_train = all_queries_dev
    queries_train = {qid: text for qid, text in all_queries_train.items() if qid in train_qids}
    LOGGER.info("Training queries: %d", len(queries_train))

    # Build collection subsets
    # For retrieval: need all dev candidate pids
    # For training: need all train pids
    all_needed_pids = dev_candidate_pids | train_pids
    LOGGER.info("Total pids needed from collection: %d", len(all_needed_pids))

    # Read collection, filtering to needed pids
    LOGGER.info("Reading and filtering collection...")
    collection: dict[str, str] = {}
    with open(collection_path, "r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if len(row) >= 2 and row[0] in all_needed_pids:
                collection[row[0]] = row[1]
    LOGGER.info("Filtered collection size: %d", len(collection))

    # Write processed files
    _write_tsv_map(processed_dir / "collection.tsv", collection)
    _write_tsv_map(processed_dir / "queries_dev.tsv", queries_dev)
    _write_tsv_map(processed_dir / "queries_train.tsv", queries_train)
    _write_qrels(processed_dir / "qrels.tsv", filtered_qrels)
    _write_triples(processed_dir / "triples.tsv", raw_triples)

    # Also write the retrieval collection (just dev candidates)
    retrieval_collection = {pid: text for pid, text in collection.items() if pid in dev_candidate_pids}
    _write_tsv_map(processed_dir / "collection_retrieval.tsv", retrieval_collection)
    LOGGER.info("Retrieval collection size: %d", len(retrieval_collection))

    # Write the training collection (just train pids)
    train_collection = {pid: text for pid, text in collection.items() if pid in train_pids}
    _write_tsv_map(processed_dir / "collection_train.tsv", train_collection)
    LOGGER.info("Training collection size: %d", len(train_collection))

    metadata = {
        "mode": "msmarco",
        "collection_path": str(processed_dir / "collection.tsv"),
        "collection_retrieval_path": str(processed_dir / "collection_retrieval.tsv"),
        "collection_train_subset_path": str(processed_dir / "collection_train.tsv"),
        "queries_dev_path": str(processed_dir / "queries_dev.tsv"),
        "queries_train_path": str(processed_dir / "queries_train.tsv"),
        "qrels_path": str(processed_dir / "qrels.tsv"),
        "train_triples_path": str(processed_dir / "triples.tsv"),
        "num_queries_dev": len(queries_dev),
        "num_queries_train": len(queries_train),
        "num_collection_docs": len(collection),
        "num_retrieval_docs": len(retrieval_collection),
        "num_train_docs": len(train_collection),
        "num_triples": len(raw_triples),
    }

    metadata_path = processed_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
    LOGGER.info("Saved metadata: %s", metadata_path)

    return metadata


def _prepare_synthetic(cfg: dict) -> dict:
    """Generate synthetic data for smoke testing."""
    data_cfg = cfg["data"]
    processed_dir = ensure_dir(data_cfg["processed_dir"])
    synth_cfg = data_cfg["synthetic"]
    seed = int(cfg["reproducibility"]["seed"])

    rng = random.Random(seed)

    num_docs = int(synth_cfg["num_docs"])
    num_queries = int(synth_cfg["num_queries"])
    num_triples = int(synth_cfg["num_triples"])

    # Generate synthetic documents
    topics = [
        "machine learning", "neural networks", "information retrieval",
        "natural language processing", "deep learning", "search engines",
        "text classification", "question answering", "knowledge graphs",
        "transfer learning", "attention mechanism", "transformer models",
    ]
    collection: dict[str, str] = {}
    for i in range(num_docs):
        topic = rng.choice(topics)
        doc_text = f"Document {i} about {topic}. This passage discusses aspects of {topic} in detail."
        collection[str(i)] = doc_text

    # Generate synthetic queries with known relevant docs
    queries: dict[str, str] = {}
    qrels: dict[str, set[str]] = {}
    for i in range(num_queries):
        topic = rng.choice(topics)
        queries[str(1000 + i)] = f"What is {topic}?"
        # Assign a relevant doc
        relevant_pid = str(rng.randrange(num_docs))
        qrels[str(1000 + i)] = {relevant_pid}

    # Generate triples
    triples: list[tuple[str, str, str]] = []
    qids = list(queries.keys())
    pids = list(collection.keys())
    for _ in range(num_triples):
        qid = rng.choice(qids)
        pos_pid = rng.choice(list(qrels[qid]))
        neg_pid = pos_pid
        while neg_pid in qrels[qid]:
            neg_pid = rng.choice(pids)
        triples.append((qid, pos_pid, neg_pid))

    # Write files
    _write_tsv_map(processed_dir / "collection.tsv", collection)
    _write_tsv_map(processed_dir / "queries_dev.tsv", queries)
    _write_tsv_map(processed_dir / "queries_train.tsv", queries)
    _write_qrels(processed_dir / "qrels.tsv", qrels)
    _write_triples(processed_dir / "triples.tsv", triples)

    metadata = {
        "mode": "synthetic",
        "collection_path": str(processed_dir / "collection.tsv"),
        "collection_retrieval_path": str(processed_dir / "collection.tsv"),
        "collection_train_subset_path": str(processed_dir / "collection.tsv"),
        "queries_dev_path": str(processed_dir / "queries_dev.tsv"),
        "queries_train_path": str(processed_dir / "queries_train.tsv"),
        "qrels_path": str(processed_dir / "qrels.tsv"),
        "train_triples_path": str(processed_dir / "triples.tsv"),
        "num_queries_dev": len(queries),
        "num_queries_train": len(queries),
        "num_collection_docs": len(collection),
        "num_retrieval_docs": len(collection),
        "num_train_docs": len(collection),
        "num_triples": len(triples),
    }

    metadata_path = processed_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
    LOGGER.info("Saved metadata: %s", metadata_path)

    return metadata


def prepare_data(cfg: dict) -> dict:
    """Prepare data based on the config mode."""
    mode = cfg["data"]["mode"]
    if mode == "msmarco":
        return _prepare_msmarco(cfg)
    elif mode == "synthetic":
        return _prepare_synthetic(cfg)
    else:
        raise ValueError(f"Unsupported data mode: {mode}")


def _write_tsv_map(path: Path, data: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        for key, value in data.items():
            writer.writerow([key, value])


def _write_qrels(path: Path, qrels: dict[str, set[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        for qid, pids in sorted(qrels.items()):
            for pid in sorted(pids):
                writer.writerow([qid, "0", pid, "1"])


def _write_triples(path: Path, triples: list[tuple[str, str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        for triple in triples:
            writer.writerow(triple)
