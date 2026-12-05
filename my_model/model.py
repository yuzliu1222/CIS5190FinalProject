from __future__ import annotations

import hashlib
import re
from typing import Iterable, List

import torch
import torch.nn as nn
import torch.nn.functional as F


# some constants
# Class order used everywhere: index 0 = FoxNews, index 1 = NBC.
CLASS_NAMES = ["FoxNews", "NBC"]
# Number of hash buckets = length of the bag-of-words vector (same as the baseline).
NUM_BUCKETS = 50000


def _simple_tokenize(text: str) -> List[str]:
    text = text.lower()
    # replace punctuation with space, keep letters and numbers
    text = re.sub(r"[^a-z0-9]+", " ", text)
    tokens = [t for t in text.split() if t]
    return tokens


def _hash_token(token: str, mod: int) -> int:
    # stable hashing into [0, mod)
    h = hashlib.md5(token.encode("utf-8")).hexdigest()
    return int(h, 16) % mod


def texts_to_bucket_ids(texts, num_buckets=NUM_BUCKETS):
    # Tokenize each text and hash every token to a bucket number.
    id_lists = []
    for text in texts:
        ids = []
        for tok in _simple_tokenize(text):
            ids.append(_hash_token(tok, num_buckets))
        id_lists.append(ids)
    return id_lists


def bucket_ids_to_counts(id_lists, num_buckets=NUM_BUCKETS):
    # Build the bag-of-words count vectors from bucket ids
    counts = torch.zeros(len(id_lists), num_buckets)
    for i in range(len(id_lists)):
        for j in id_lists[i]:
            counts[i, j] += 1
    return counts


def texts_to_counts(texts, num_buckets=NUM_BUCKETS):
    # Texts -> bag-of-words count vectors, shape (N, num_buckets)
    id_lists = texts_to_bucket_ids(texts, num_buckets)
    return bucket_ids_to_counts(id_lists, num_buckets)


class HashedTextClassifier(nn.Module):
    """
    train_baseline.py retrains it on the same dataset
    We use it to compare with our submitted logistic regression model
    """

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
        # token_ids: [N_tokens], offsets: [batch_size]
        x = self.embedding(token_ids, offsets)  # [batch_size, embed_dim]
        logits = self.fc(x)  # [batch_size, num_classes]
        return logits

    @torch.no_grad()
    def predict(self, texts: Iterable[str]) -> List[int]:
        self.eval()
        texts_list = list(texts)
        # Build flattened token id tensor and offsets for EmbeddingBag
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


class NewsClassifier(nn.Module):
    # Submitted model: logistic regression on bag-of-words counts

    def __init__(self):
        super().__init__()
        self.num_buckets = NUM_BUCKETS

        # Logistic regression = one linear layer, 2 outputs (logits)
        self.linear = nn.Linear(NUM_BUCKETS, 2)

    def forward(self, counts):
        # Logistic regression scores (logits), shape (N, 2)
        return self.linear(counts)

    def lr_probs(self, counts):
        # Logistic regression probabilities, shape (N, 2)
        return F.softmax(self.forward(counts), dim=1)

    @torch.no_grad()
    def predict(self, texts):
        self.eval()
        texts_list = list(texts)
        counts = texts_to_counts(texts_list, self.num_buckets)
        probs = self.lr_probs(counts)
        pred_ids = torch.argmax(probs, dim=1).tolist()

        preds = []
        for k in pred_ids:
            preds.append(CLASS_NAMES[k])
        return preds


def get_model():
    return NewsClassifier()
