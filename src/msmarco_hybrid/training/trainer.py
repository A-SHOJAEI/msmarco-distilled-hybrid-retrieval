from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import CrossEncoder
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from msmarco_hybrid.retrieval.dense import TextEncoder, encode_texts, maybe_prefix_for_e5, save_encoder
from msmarco_hybrid.retrieval.faiss_index import build_faiss_index, save_faiss_index

LOGGER = logging.getLogger(__name__)


@dataclass
class TripleRecord:
    qid: str
    pos_pid: str
    neg_pid: str


class TripleTextDataset(Dataset):
    def __init__(
        self,
        triples: list[TripleRecord],
        queries: dict[str, str],
        collection: dict[str, str],
        negative_strategy: str,
        random_pid_pool: list[str],
        seed: int,
    ):
        self.triples = triples
        self.queries = queries
        self.collection = collection
        self.negative_strategy = negative_strategy
        self.random_pid_pool = random_pid_pool
        self.seed = seed

    def __len__(self) -> int:
        return len(self.triples)

    def __getitem__(self, index: int) -> dict[str, str]:
        triple = self.triples[index]
        query_text = self.queries.get(triple.qid)
        pos_text = self.collection.get(triple.pos_pid)
        if query_text is None or pos_text is None:
            raise KeyError(f"Missing query/doc text for triple {triple}")

        if self.negative_strategy == "hard":
            neg_pid = triple.neg_pid
        elif self.negative_strategy == "random":
            rng = random.Random(self.seed + index)
            neg_pid = triple.pos_pid
            while neg_pid == triple.pos_pid:
                neg_pid = self.random_pid_pool[rng.randrange(len(self.random_pid_pool))]
        else:
            raise ValueError(f"Unsupported negative strategy: {self.negative_strategy}")

        neg_text = self.collection.get(neg_pid)
        if neg_text is None:
            raise KeyError(f"Missing negative doc text for PID={neg_pid}")

        return {
            "qid": triple.qid,
            "query_text": query_text,
            "pos_pid": triple.pos_pid,
            "pos_text": pos_text,
            "neg_pid": neg_pid,
            "neg_text": neg_text,
        }


class TeacherScorer:
    def score(self, queries: list[str], positives: list[str], negatives: list[str]) -> torch.Tensor:
        raise NotImplementedError


class CrossEncoderTeacher(TeacherScorer):
    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name)

    def score(self, queries: list[str], positives: list[str], negatives: list[str]) -> torch.Tensor:
        pos_pairs = list(zip(queries, positives))
        neg_pairs = list(zip(queries, negatives))
        pos_scores = self.model.predict(pos_pairs, convert_to_numpy=True, show_progress_bar=False)
        neg_scores = self.model.predict(neg_pairs, convert_to_numpy=True, show_progress_bar=False)
        stacked = np.stack([pos_scores, neg_scores], axis=1)
        return torch.from_numpy(stacked).float()


class HeuristicTeacher(TeacherScorer):
    @staticmethod
    def _overlap_score(query: str, doc: str) -> float:
        q_tokens = set(query.lower().split())
        d_tokens = set(doc.lower().split())
        if not q_tokens:
            return 0.0
        return len(q_tokens.intersection(d_tokens)) / len(q_tokens)

    def score(self, queries: list[str], positives: list[str], negatives: list[str]) -> torch.Tensor:
        logits = []
        for query, pos, neg in zip(queries, positives, negatives):
            logits.append([self._overlap_score(query, pos), self._overlap_score(query, neg)])
        return torch.tensor(logits, dtype=torch.float32)


def parse_triples(raw_triples: list[tuple[str, str, str]], max_items: int) -> list[TripleRecord]:
    if max_items > 0:
        raw_triples = raw_triples[:max_items]
    return [TripleRecord(qid=qid, pos_pid=pos_pid, neg_pid=neg_pid) for qid, pos_pid, neg_pid in raw_triples]


def train_run(
    run_name: str,
    run_cfg: dict,
    base_config: dict,
    queries_train: dict[str, str],
    collection: dict[str, str],
    triples: list[TripleRecord],
    output_root: Path,
    device: torch.device,
) -> dict:
    seed = int(base_config["reproducibility"]["seed"])
    model_cfg = base_config["model"]
    train_cfg = base_config["training"]
    runtime_cfg = base_config["runtime"]

    random_pid_pool = list(collection.keys())
    if not random_pid_pool:
        raise ValueError("Collection is empty")

    dataset = TripleTextDataset(
        triples=triples,
        queries=queries_train,
        collection=collection,
        negative_strategy=run_cfg["negative_strategy"],
        random_pid_pool=random_pid_pool,
        seed=seed,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(runtime_cfg["num_workers"]),
        generator=generator,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["backbone_name"])
    encoder = TextEncoder(model_cfg["backbone_name"])
    if model_cfg.get("gradient_checkpointing", False):
        encoder.model.gradient_checkpointing_enable()
    encoder.to(device)
    encoder.train()

    optimizer = AdamW(
        encoder.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )

    grad_accum_steps = max(1, int(train_cfg.get("grad_accum_steps", 1)))
    total_steps = (len(loader) * int(train_cfg["epochs"])) // grad_accum_steps
    total_steps = max(total_steps, 1)
    max_steps = int(train_cfg.get("max_steps", -1))
    if max_steps > 0:
        total_steps = min(total_steps, max_steps)
    warmup_steps = int(total_steps * float(train_cfg["warmup_ratio"]))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max(total_steps, 1),
    )

    scaler = GradScaler(enabled=bool(runtime_cfg.get("amp", False) and device.type == "cuda"))

    teacher: TeacherScorer | None = None
    if run_cfg.get("use_distillation", False):
        backend = train_cfg.get("teacher_backend", "cross_encoder")
        if backend == "cross_encoder":
            teacher = CrossEncoderTeacher(train_cfg["teacher_model_name"])
        elif backend == "heuristic":
            teacher = HeuristicTeacher()
        else:
            raise ValueError(f"Unsupported teacher backend: {backend}")

    contrastive_weight = float(train_cfg["contrastive_weight"])
    distill_weight = float(train_cfg["distill_weight"])
    triplet_weight = float(train_cfg.get("triplet_weight", 0.1))
    distill_temperature = float(train_cfg.get("distill_temperature", 1.0))
    triplet_margin = float(train_cfg.get("triplet_margin", 0.1))

    step = 0
    optimizer_step = 0
    losses: list[float] = []
    start = perf_counter()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(int(train_cfg["epochs"])):
        for batch_idx, batch in enumerate(loader):
            if max_steps > 0 and optimizer_step >= max_steps:
                break

            queries = maybe_prefix_for_e5(batch["query_text"], model_cfg["backbone_name"], kind="query")
            positives = maybe_prefix_for_e5(batch["pos_text"], model_cfg["backbone_name"], kind="passage")
            negatives = maybe_prefix_for_e5(batch["neg_text"], model_cfg["backbone_name"], kind="passage")

            q_tokens = tokenizer(
                queries,
                padding=True,
                truncation=True,
                max_length=int(model_cfg["max_length"]),
                return_tensors="pt",
            )
            p_tokens = tokenizer(
                positives,
                padding=True,
                truncation=True,
                max_length=int(model_cfg["max_length"]),
                return_tensors="pt",
            )
            n_tokens = tokenizer(
                negatives,
                padding=True,
                truncation=True,
                max_length=int(model_cfg["max_length"]),
                return_tensors="pt",
            )
            q_tokens = {key: value.to(device) for key, value in q_tokens.items()}
            p_tokens = {key: value.to(device) for key, value in p_tokens.items()}
            n_tokens = {key: value.to(device) for key, value in n_tokens.items()}

            with autocast(enabled=scaler.is_enabled()):
                q_emb = encoder(q_tokens["input_ids"], q_tokens["attention_mask"])
                p_emb = encoder(p_tokens["input_ids"], p_tokens["attention_mask"])
                n_emb = encoder(n_tokens["input_ids"], n_tokens["attention_mask"])

                sim_matrix = torch.matmul(q_emb, p_emb.t())
                labels = torch.arange(sim_matrix.size(0), device=device)
                contrastive_loss = F.cross_entropy(sim_matrix, labels)

                pos_scores = torch.sum(q_emb * p_emb, dim=1)
                neg_scores = torch.sum(q_emb * n_emb, dim=1)
                triplet_loss = F.relu(triplet_margin + neg_scores - pos_scores).mean()

                total_loss = contrastive_weight * contrastive_loss + triplet_weight * triplet_loss

                if teacher is not None:
                    teacher_logits = teacher.score(
                        list(batch["query_text"]),
                        list(batch["pos_text"]),
                        list(batch["neg_text"]),
                    ).to(device)
                    student_logits = torch.stack([pos_scores, neg_scores], dim=1)
                    soft_teacher = F.softmax(teacher_logits / distill_temperature, dim=1)
                    distill_loss = F.kl_div(
                        F.log_softmax(student_logits / distill_temperature, dim=1),
                        soft_teacher,
                        reduction="batchmean",
                    ) * (distill_temperature**2)
                    total_loss = total_loss + distill_weight * distill_loss

            total_loss = total_loss / grad_accum_steps
            scaler.scale(total_loss).backward()

            should_step = (batch_idx + 1) % grad_accum_steps == 0 or (batch_idx + 1) == len(loader)
            if should_step:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                optimizer_step += 1

            losses.append(float(total_loss.detach().cpu()))
            step += 1

        if max_steps > 0 and optimizer_step >= max_steps:
            break

    elapsed_sec = perf_counter() - start

    run_dir = output_root / run_name
    model_dir = run_dir / "encoder"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_encoder(encoder, tokenizer, model_dir)

    train_metrics = {
        "run_name": run_name,
        "use_distillation": bool(run_cfg.get("use_distillation", False)),
        "negative_strategy": run_cfg["negative_strategy"],
        "steps": optimizer_step,
        "mean_loss": float(np.mean(losses)) if losses else None,
        "min_loss": float(np.min(losses)) if losses else None,
        "max_loss": float(np.max(losses)) if losses else None,
        "elapsed_sec": elapsed_sec,
    }

    with (run_dir / "train_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(train_metrics, handle, indent=2, sort_keys=True)

    return train_metrics


def build_dense_index_for_run(
    run_name: str,
    base_config: dict,
    collection: dict[str, str],
    output_root: Path,
    device: torch.device,
) -> dict:
    model_cfg = base_config["model"]
    train_cfg = base_config["training"]
    runtime_cfg = base_config["runtime"]

    run_dir = output_root / run_name
    model_dir = run_dir / "encoder"
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found for run '{run_name}': {model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    encoder = TextEncoder(str(model_dir))
    encoder.to(device)
    encoder.eval()

    doc_ids = list(collection.keys())
    passages = maybe_prefix_for_e5(collection.values(), model_cfg["backbone_name"], kind="passage")
    doc_embeddings = encode_texts(
        encoder=encoder,
        tokenizer=tokenizer,
        texts=list(passages),
        batch_size=int(train_cfg["eval_batch_size"]),
        max_length=int(model_cfg["max_length"]),
        device=device,
        num_workers=int(runtime_cfg["num_workers"]),
    ).numpy()

    index = build_faiss_index(doc_embeddings, index_type=base_config["retrieval"]["faiss"]["index_type"])
    index_path = run_dir / "dense.index"
    save_faiss_index(index, index_path)

    ids_path = run_dir / "doc_ids.json"
    with ids_path.open("w", encoding="utf-8") as handle:
        json.dump(doc_ids, handle)

    stats = {
        "run_name": run_name,
        "num_docs": len(doc_ids),
        "embedding_dim": int(doc_embeddings.shape[1]),
        "index_path": str(index_path),
        "doc_ids_path": str(ids_path),
    }
    with (run_dir / "index_stats.json").open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, sort_keys=True)

    return stats
