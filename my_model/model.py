from __future__ import annotations

import hashlib
import re
from typing import Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F



CLASS_NAMES = ["FoxNews", "NBC"]
NUM_BUCKETS = 50000
MAX_TREE_NODES = 255


def _simple_tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    tokens = [t for t in text.split() if t]
    return tokens


def _hash_token(token: str, mod: int) -> int:
    h = hashlib.md5(token.encode("utf-8")).hexdigest()
    return int(h, 16) % mod


def texts_to_bucket_ids(texts: Sequence[str], num_buckets: int = NUM_BUCKETS) -> List[List[int]]:
    id_lists = []
    for text in texts:
        ids = []
        for tok in _simple_tokenize(text):
            ids.append(_hash_token(tok, num_buckets))
        id_lists.append(ids)
    return id_lists


def texts_to_bag_inputs(texts: Sequence[str], num_buckets: int) -> Tuple[torch.Tensor, torch.Tensor]:
    all_ids: List[int] = []
    offsets: List[int] = []
    running_total = 0
    for text_ids in texts_to_bucket_ids(texts, num_buckets):
        offsets.append(running_total)
        ids = text_ids or [0]
        all_ids.extend(ids)
        running_total += len(ids)
    token_ids_t = torch.tensor(all_ids, dtype=torch.long)
    offsets_t = torch.tensor(offsets, dtype=torch.long)
    return token_ids_t, offsets_t


def bucket_ids_to_counts(id_lists: Sequence[List[int]], num_buckets: int = NUM_BUCKETS) -> torch.Tensor:
    counts = torch.zeros(len(id_lists), num_buckets)
    for i in range(len(id_lists)):
        for j in id_lists[i]:
            counts[i, j] += 1
    return counts


def texts_to_counts(texts: Sequence[str], num_buckets: int = NUM_BUCKETS) -> torch.Tensor:
    id_lists = texts_to_bucket_ids(texts, num_buckets)
    return bucket_ids_to_counts(id_lists, num_buckets)


class HashedTextClassifier(nn.Module):

    def __init__(self, num_buckets: int = 50000, embed_dim: int = 128, hidden_dim: int = 128, num_classes: int = 2):
        super().__init__()
        self.num_buckets = num_buckets
        self.embedding = nn.EmbeddingBag(num_buckets, embed_dim, mode="mean")
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, token_ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        x = self.embedding(token_ids, offsets)
        logits = self.fc(x)
        return logits

    @torch.no_grad()
    def predict(self, texts: Iterable[str]) -> List[int]:
        self.eval()
        token_ids_t, offsets_t = texts_to_bag_inputs(list(texts), self.num_buckets)
        logits = self.forward(token_ids_t, offsets_t)
        preds = torch.argmax(logits, dim=-1)
        return preds.cpu().tolist()




class NewsClassifier(nn.Module):

    def __init__(self):
        super().__init__()
        self.num_buckets = NUM_BUCKETS

        self.linear = nn.Linear(NUM_BUCKETS, 2)

        self.register_buffer("tree_feature", torch.zeros(MAX_TREE_NODES, dtype=torch.long))
        self.register_buffer("tree_threshold", torch.zeros(MAX_TREE_NODES))
        self.register_buffer("tree_left", -torch.ones(MAX_TREE_NODES, dtype=torch.long))
        self.register_buffer("tree_right", -torch.ones(MAX_TREE_NODES, dtype=torch.long))
        self.register_buffer("tree_prob", torch.full((MAX_TREE_NODES, 2), 0.5))

    def forward(self, counts: torch.Tensor) -> torch.Tensor:
        return self.linear(counts)

    def lr_probs(self, counts: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward(counts), dim=1)

    def tree_probs(self, counts: torch.Tensor) -> torch.Tensor:
        probs = torch.zeros(counts.shape[0], 2)
        for i in range(counts.shape[0]):
            node = 0
            while self.tree_left[node].item() != -1:
                feature = self.tree_feature[node].item()
                if counts[i, feature].item() <= self.tree_threshold[node].item():
                    node = self.tree_left[node].item()
                else:
                    node = self.tree_right[node].item()
            probs[i] = self.tree_prob[node]
        return probs

    def ensemble_probs(self, counts: torch.Tensor) -> torch.Tensor:
        return (self.lr_probs(counts) + self.tree_probs(counts)) / 2

    @torch.no_grad()
    def predict(self, texts: Iterable[str]) -> List[str]:
        self.eval()
        texts_list = list(texts)
        counts = texts_to_counts(texts_list, self.num_buckets)
        probs = self.ensemble_probs(counts)
        pred_ids = torch.argmax(probs, dim=1).tolist()

        preds = []
        for k in pred_ids:
            preds.append(CLASS_NAMES[k])
        return preds


def get_model() -> NewsClassifier:
    return NewsClassifier()
