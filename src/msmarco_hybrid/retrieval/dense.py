from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer


class TextEncoder(nn.Module):
    def __init__(self, backbone_name: str):
        super().__init__()
        self.backbone_name = backbone_name
        self.model = AutoModel.from_pretrained(backbone_name)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        output = self.model(input_ids=input_ids, attention_mask=attention_mask)
        hidden = output.last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return F.normalize(pooled, p=2, dim=1)


class TextBatchDataset(Dataset):
    def __init__(self, texts: list[str]):
        self.texts = texts

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> str:
        return self.texts[idx]


def save_encoder(encoder: TextEncoder, tokenizer: AutoTokenizer, output_dir: str | Path) -> None:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    encoder.model.save_pretrained(path)
    tokenizer.save_pretrained(path)


def load_encoder(model_dir: str | Path, device: torch.device) -> tuple[TextEncoder, AutoTokenizer]:
    model_path = Path(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    encoder = TextEncoder.__new__(TextEncoder)
    nn.Module.__init__(encoder)
    encoder.backbone_name = str(model_path)
    encoder.model = AutoModel.from_pretrained(model_path)
    encoder.to(device)
    encoder.eval()
    return encoder, tokenizer


@torch.inference_mode()
def encode_texts(
    encoder: TextEncoder,
    tokenizer: AutoTokenizer,
    texts: list[str],
    batch_size: int,
    max_length: int,
    device: torch.device,
    num_workers: int = 0,
) -> torch.Tensor:
    dataset = TextBatchDataset(texts)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    vectors = []

    for batch_texts in loader:
        tokens = tokenizer(
            list(batch_texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        tokens = {key: value.to(device) for key, value in tokens.items()}
        embeddings = encoder(tokens["input_ids"], tokens["attention_mask"])
        vectors.append(embeddings.cpu())

    return torch.cat(vectors, dim=0)


def maybe_prefix_for_e5(texts: Iterable[str], backbone_name: str, kind: str) -> list[str]:
    if "e5" not in backbone_name.lower():
        return list(texts)
    prefix = "query: " if kind == "query" else "passage: "
    return [prefix + text for text in texts]
