from __future__ import annotations

import hashlib
import re
from typing import Iterable, List

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Constants shared by the model and the training script
# ---------------------------------------------------------------------------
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
    """Tokenize each text and hash every token to a bucket number.

    Uses the baseline's tokenizer and hashing trick (tested baseline/model.py,
    _simple_tokenize and _hash_token), so no vocabulary has to be stored.

    Args:
        texts: list of N strings (the output of preprocess.prepare_data)
        num_buckets: number of hash buckets

    Returns:
        id_lists: list of N lists; id_lists[i] holds the bucket of each token of text i
    """
    id_lists = []
    for text in texts:
        ids = []
        for tok in _simple_tokenize(text):
            ids.append(_hash_token(tok, num_buckets))
        id_lists.append(ids)
    return id_lists


def bucket_ids_to_counts(id_lists, num_buckets=NUM_BUCKETS):
    """Build the bag-of-words count vectors from bucket ids.

    Entry [i, j] = how many tokens of text i fall into bucket j. This is the
    bag-of-words feature map: "number of occurrences of word in the document"
    (L20_Natural Language Processing Part 2.pdf p.5-6).

    Args:
        id_lists: output of texts_to_bucket_ids
        num_buckets: length of each count vector

    Returns:
        counts: torch.Tensor of shape (N, num_buckets)
    """
    counts = torch.zeros(len(id_lists), num_buckets)
    for i in range(len(id_lists)):
        for j in id_lists[i]:
            counts[i, j] += 1
    return counts


def texts_to_counts(texts, num_buckets=NUM_BUCKETS):
    """Texts -> bag-of-words count vectors, shape (N, num_buckets)."""
    id_lists = texts_to_bucket_ids(texts, num_buckets)
    return bucket_ids_to_counts(id_lists, num_buckets)


class HashedTextClassifier(nn.Module):
    """
    The course baseline model, unchanged.
    It is not the submitted model; train_baseline.py retrains it on the same
    data split so we can compare our model against it.

    Simple neural baseline:
    - Tokenization: regex-based
    - Vocab: hashing trick to a fixed bucket size (no stored vocab needed)
    - Architecture: EmbeddingBag -> ReLU -> Linear(num_classes=2)
    - Predicts class indices (e.g., 0/1)

    This module implements `predict(batch_of_texts)` for leaderboard compatibility.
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
    """Submitted model: logistic regression on bag-of-words counts.

    Logistic regression (L07_Logistic Regression.pdf p.13; for 2 classes we
    use the softmax form, L08_Logistic Regression+Logistic Regression.pdf p.7):
        p(class | x) = softmax(W x + b)
    where x is the bag-of-words count vector of the headline (texts_to_counts).
    Written as one nn.Linear layer, like L10_Neural Networks (ctd).pdf p.29.
    Trained in train_baseline.py with cross-entropy + L2 weight decay.

    Why logistic regression only: test links contain only the headline, with
    every word containing a digit removed (Ed post #187). On these inputs a
    pruned decision tree needed 463 nodes and reached only 79.9% test accuracy,
    and averaging it with LR (83.5%) was worse than LR alone (85.9%).
    """

    def __init__(self):
        super().__init__()
        self.num_buckets = NUM_BUCKETS

        # Logistic regression = one linear layer, 2 outputs (logits)
        self.linear = nn.Linear(NUM_BUCKETS, 2)

    def forward(self, counts):
        """Logistic regression scores (logits), shape (N, 2).

        Like L10 p.29 we return logits, not probabilities: F.cross_entropy
        applies the softmax itself during training.
        """
        return self.linear(counts)

    def lr_probs(self, counts):
        """Logistic regression probabilities, shape (N, 2) (L10 p.31: softmax of the logits)."""
        return F.softmax(self.forward(counts), dim=1)

    @torch.no_grad()
    def predict(self, texts):
        """Called by the leaderboard with a batch of texts from prepare_data.

        Returns the label strings "FoxNews" / "NBC" directly, so the result does
        not depend on the evaluator guessing which number means which outlet.
        """
        self.eval()  # L10 p.31: switch to inference mode before predicting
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
