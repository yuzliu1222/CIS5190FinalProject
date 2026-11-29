from __future__ import annotations

import hashlib
import re
from typing import Iterable, List, Sequence

import torch
import torch.nn as nn

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

def _simple_tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    tokens = [t for t in text.split() if t]
    return tokens


def _hash_token(token: str, mod: int) -> int:
    h = hashlib.md5(token.encode("utf-8")).hexdigest()
    return int(h, 16) % mod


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
        texts_list = list(texts)
        all_ids: List[int] = []
        offsets: List[int] = []
        running_total = 0
        for t in texts_list:
            offsets.append(running_total)
            tokens = _simple_tokenize(t)
            ids = [_hash_token(tok, self.num_buckets) for tok in tokens] or [0]
            all_ids.extend(ids)
            running_total += len(ids)
        token_ids_t = torch.tensor(all_ids, dtype=torch.long)
        offsets_t = torch.tensor(offsets, dtype=torch.long)
        logits = self.forward(token_ids_t, offsets_t)
        preds = torch.argmax(logits, dim=-1)
        return preds.cpu().tolist()


class NewsClassifier(HashedTextClassifier):

    def __init__(self):
        super().__init__(num_buckets=50000, embed_dim=128, hidden_dim=128, num_classes=2)


def get_model() -> NewsClassifier:
    return NewsClassifier()



