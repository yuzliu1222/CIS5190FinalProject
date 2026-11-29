from __future__ import annotations

import argparse
import hashlib
import os
import random
import re
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from model import (
    CLASS_NAMES,
    MAX_TREE_NODES,
    NUM_BUCKETS,
    HashedTextClassifier,
    NewsClassifier,
    bucket_ids_to_counts,
    texts_to_bucket_ids,
)
from preprocess import NBC_ID_PATTERN, _slug_to_text, prepare_data, url_to_text

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch.nn.functional as F
from urllib.parse import urlparse
from scipy.sparse import csr_matrix
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import cross_val_score


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _simple_tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    tokens = [t for t in text.split() if t]
    return tokens


def _hash_token(token: str, mod: int) -> int:
    h = hashlib.md5(token.encode("utf-8")).hexdigest()
    return int(h, 16) % mod


def texts_to_bag_inputs(texts: Sequence[str], num_buckets: int) -> Tuple[torch.Tensor, torch.Tensor]:
    all_ids: List[int] = []
    offsets: List[int] = []
    running_total = 0
    for t in texts:
        offsets.append(running_total)
        ids = [_hash_token(tok, num_buckets) for tok in _simple_tokenize(t)] or [0]
        all_ids.extend(ids)
        running_total += len(ids)
    token_ids_t = torch.tensor(all_ids, dtype=torch.long)
    offsets_t = torch.tensor(offsets, dtype=torch.long)
    return token_ids_t, offsets_t


def encode_labels(labels: Sequence[str]) -> Tuple[torch.Tensor, dict]:
    unique = sorted(list({str(l) for l in labels}))
    mapping = {lab: i for i, lab in enumerate(unique)}
    y = torch.tensor([mapping[str(l)] for l in labels], dtype=torch.long)
    return y, mapping


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=-1)
    correct = (preds == targets).float().sum().item()
    return correct / max(1, targets.numel())


def train(
    model: NewsClassifier,
    texts_train: Sequence[str],
    y_train: torch.Tensor,
    texts_val: Sequence[str],
    y_val: torch.Tensor,
    *,
    device: str = "cpu",
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
) -> dict:
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    model.to(device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    num_buckets = model.num_buckets

    n_train = len(texts_train)
    for epoch in range(1, epochs + 1):
        indices = np.random.permutation(n_train)
        epoch_loss = 0.0
        epoch_acc = 0.0
        steps = 0
        for start in range(0, n_train, batch_size):
            end = min(start + batch_size, n_train)
            idx = indices[start:end]
            batch_texts = [texts_train[i] for i in idx]
            batch_y = y_train[idx]

            token_ids, offsets = texts_to_bag_inputs(batch_texts, num_buckets)
            token_ids = token_ids.to(device)
            offsets = offsets.to(device)
            targets = batch_y.to(device)

            optimizer.zero_grad()
            logits = model(token_ids, offsets)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                acc = accuracy_from_logits(logits, targets)

            epoch_loss += loss.item()
            epoch_acc += acc
            steps += 1

        epoch_loss /= max(1, steps)
        epoch_acc /= max(1, steps)

        model.eval()
        with torch.no_grad():
            val_token_ids, val_offsets = texts_to_bag_inputs(texts_val, num_buckets)
            val_logits = model(val_token_ids.to(device), val_offsets.to(device))
            val_loss = criterion(val_logits, y_val.to(device)).item()
            val_acc = accuracy_from_logits(val_logits, y_val.to(device))
        model.train()

        print(f"Epoch {epoch:02d} | train loss {epoch_loss:.4f} acc {epoch_acc:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f}")

        history["train_loss"].append(epoch_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(epoch_acc)
        history["val_acc"].append(val_acc)

    return history



def make_probe_sets(test_urls, test_y):
    politics_urls = []
    shopping_urls = []
    for i in range(len(test_urls)):
        path = urlparse(test_urls[i]).path
        segments = [seg for seg in path.split("/") if seg]
        slug = segments[-1]
        if test_y[i] == 0 and segments[0] in ["politics", "us", "world"]:
            politics_urls.append("/politics/congress/" + slug + "-rcna123456")
        if test_y[i] == 1 and segments[0] == "select":
            slug_no_id = re.sub(NBC_ID_PATTERN, "", slug)
            shopping_urls.append("/lifestyle/" + slug_no_id)

    probes = {}
    probes["NBC politics probe"] = (politics_urls, np.ones(len(politics_urls), dtype=int))
    probes["Fox shopping probe"] = (shopping_urls, np.zeros(len(shopping_urls), dtype=int))
    return probes


def compute_metrics(pred_ids, true_ids):
    pred_ids = np.array(pred_ids)
    true_ids = np.array(true_ids)
    tp = int(np.sum((pred_ids == 1) & (true_ids == 1)))
    fn = int(np.sum((pred_ids == 0) & (true_ids == 1)))
    fp = int(np.sum((pred_ids == 1) & (true_ids == 0)))
    tn = int(np.sum((pred_ids == 0) & (true_ids == 0)))

    metrics = {}
    metrics["accuracy"] = (tp + tn) / max(1, tp + tn + fp + fn)
    metrics["nbc_precision"] = tp / max(1, tp + fp)
    metrics["nbc_recall"] = tp / max(1, tp + fn)
    metrics["fox_precision"] = tn / max(1, tn + fn)
    metrics["fox_recall"] = tn / max(1, tn + fp)
    metrics["TP"] = tp
    metrics["FN"] = fn
    metrics["FP"] = fp
    metrics["TN"] = tn
    return metrics


def predict_probs_in_chunks(model, id_lists, which, chunk_size=500):
    model.eval()
    all_probs = []
    with torch.no_grad():
        for start in range(0, len(id_lists), chunk_size):
            counts = bucket_ids_to_counts(id_lists[start:start + chunk_size])
            if which == "lr":
                probs = model.lr_probs(counts)
            elif which == "tree":
                probs = model.tree_probs(counts)
            else:
                probs = model.ensemble_probs(counts)
            all_probs.append(probs)
    return torch.cat(all_probs, dim=0)


def lr_loss_and_accuracy(model, id_lists, y):
    probs = predict_probs_in_chunks(model, id_lists, "lr")
    y_t = torch.tensor(y, dtype=torch.long)
    loss = F.nll_loss(torch.log(probs + 1e-12), y_t).item()
    acc = (probs.argmax(dim=1) == y_t).float().mean().item()
    return loss, acc


def make_optimizer(model, optimizer_name, lr, weight_decay):
    groups = [{"params": [model.linear.weight], "weight_decay": weight_decay},
              {"params": [model.linear.bias], "weight_decay": 0.0}]
    if optimizer_name == "adamw":
        return torch.optim.AdamW(groups, lr=lr)
    return torch.optim.SGD(groups, lr=lr)


def train_logistic_regression(model, train_ids, y_train, val_ids, y_val,
                              lr, weight_decay, max_epochs, batch_size, patience=3,
                              optimizer_name="sgd"):
    train_y_t = torch.tensor(y_train, dtype=torch.long)

    optimizer = make_optimizer(model, optimizer_name, lr, weight_decay)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_epoch = 0
    best_weight = model.linear.weight.detach().clone()
    best_bias = model.linear.bias.detach().clone()
    epochs_without_improvement = 0

    n_train = len(train_ids)
    for epoch in range(1, max_epochs + 1):
        model.train()
        indices = np.random.permutation(n_train)
        total_loss = 0.0
        correct = 0
        for start in range(0, n_train, batch_size):
            idx = indices[start:start + batch_size]
            batch_ids = []
            for i in idx:
                batch_ids.append(train_ids[i])
            counts = bucket_ids_to_counts(batch_ids)
            targets = train_y_t[idx]

            optimizer.zero_grad()
            logits = model(counts)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(idx)
            correct += (logits.argmax(dim=1) == targets).sum().item()

        train_loss = total_loss / n_train
        train_acc = correct / n_train

        val_loss, val_acc = lr_loss_and_accuracy(model, val_ids, y_val)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_weight = model.linear.weight.detach().clone()
            best_bias = model.linear.bias.detach().clone()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    with torch.no_grad():
        model.linear.weight.copy_(best_weight)
        model.linear.bias.copy_(best_bias)
    return best_epoch, history


def train_logistic_regression_fixed_epochs(model, all_ids, all_y, lr, weight_decay, epochs, batch_size):
    all_y_t = torch.tensor(all_y, dtype=torch.long)
    optimizer = make_optimizer(model, "sgd", lr, weight_decay)
    n = len(all_ids)
    model.train()
    for epoch in range(epochs):
        indices = np.random.permutation(n)
        for start in range(0, n, batch_size):
            idx = indices[start:start + batch_size]
            batch_ids = []
            for i in idx:
                batch_ids.append(all_ids[i])
            counts = bucket_ids_to_counts(batch_ids)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(counts), all_y_t[idx])
            loss.backward()
            optimizer.step()


def build_sparse_counts(id_lists):
    rows = []
    cols = []
    values = []
    for i in range(len(id_lists)):
        for j in id_lists[i]:
            rows.append(i)
            cols.append(j)
            values.append(1.0)
    return csr_matrix((values, (rows, cols)), shape=(len(id_lists), NUM_BUCKETS))


def choose_ccp_alpha(X_train, y_train, max_candidates=40):
    clf = DecisionTreeClassifier(random_state=42)
    ccp_path = clf.cost_complexity_pruning_path(X_train, y_train)
    ccp_alpha_array = ccp_path.ccp_alphas

    if len(ccp_alpha_array) > max_candidates:
        pick = np.linspace(0, len(ccp_alpha_array) - 1, max_candidates).astype(int)
        ccp_alpha_array = ccp_alpha_array[pick]

    max_score = -1
    best_ccp_alpha = 0.0
    for ccp_alpha in ccp_alpha_array:
        clf_test = DecisionTreeClassifier(random_state=42, ccp_alpha=ccp_alpha)
        cv_scores = cross_val_score(clf_test, X_train, y_train, scoring="accuracy", cv=5)
        mean_score = np.mean(cv_scores)
        if mean_score >= max_score:
            max_score = mean_score
            best_ccp_alpha = ccp_alpha
    return best_ccp_alpha, max_score


def copy_tree_into_model(model, tree_clf):
    t = tree_clf.tree_
    n_nodes = t.node_count
    if n_nodes > MAX_TREE_NODES:
        raise RuntimeError(f"Tree has {n_nodes} nodes, more than MAX_TREE_NODES={MAX_TREE_NODES}.")

    with torch.no_grad():
        for k in range(n_nodes):
            model.tree_left[k] = int(t.children_left[k])
            model.tree_right[k] = int(t.children_right[k])
            if t.children_left[k] == -1:
                model.tree_feature[k] = 0
                model.tree_threshold[k] = 0.0
            else:
                model.tree_feature[k] = int(t.feature[k])
                model.tree_threshold[k] = float(t.threshold[k])
            leaf_value = t.value[k][0]
            model.tree_prob[k, 0] = float(leaf_value[0] / leaf_value.sum())
            model.tree_prob[k, 1] = float(leaf_value[1] / leaf_value.sum())


def make_bucket_to_words(texts):
    bucket_to_words = {}
    for text in texts:
        for tok in _simple_tokenize(text):
            b = _hash_token(tok, NUM_BUCKETS)
            if b not in bucket_to_words:
                bucket_to_words[b] = set()
            bucket_to_words[b].add(tok)
    return bucket_to_words


def describe_model(model, tree_clf, bucket_to_words, num_words=10):
    lines = []

    feature_names = []
    for b in range(NUM_BUCKETS):
        if b in bucket_to_words:
            feature_names.append("/".join(sorted(bucket_to_words[b])))
        else:
            feature_names.append("bucket_" + str(b))
    lines.append("Decision tree rules (class 0 = FoxNews, class 1 = NBC):")
    lines.append(export_text(tree_clf, feature_names=feature_names))

    w = model.linear.weight.detach()
    score = (w[1] - w[0]).numpy()
    order = np.argsort(score)
    lines.append(f"Logistic regression: {num_words} words that push most towards FoxNews:")
    for b in order[:num_words]:
        lines.append(f"  {'/'.join(sorted(bucket_to_words.get(b, {'?'}))):25s} {score[b]:+.3f}")
    lines.append(f"Logistic regression: {num_words} words that push most towards NBC:")
    for b in order[::-1][:num_words]:
        lines.append(f"  {'/'.join(sorted(bucket_to_words.get(b, {'?'}))):25s} {score[b]:+.3f}")
    return "\n".join(lines)




def main():
    parser = argparse.ArgumentParser(description="Train LR + pruned decision tree and save model.pt")
    parser.add_argument("--csv", type=str, default="../url_train.csv", help="Path to url_train.csv")
    parser.add_argument("--output", type=str, default="./model.pt", help="Output path to save trained model")
    parser.add_argument("--results-dir", type=str, default="./results", help="Folder for metrics and figures")
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.results_dir, exist_ok=True)

    texts, labels = prepare_data(args.csv)
    raw_urls = list(pd.read_csv(args.csv)["url"])
    if len(texts) == 0:
        raise RuntimeError("No data produced by preprocess. Ensure URLs map to known outlets.")

    keep_texts = []
    keep_urls = []
    keep_labels = []
    for i in range(len(texts)):
        if labels[i] != "":
            keep_texts.append(texts[i])
            keep_urls.append(raw_urls[i])
            keep_labels.append(labels[i])
    texts, raw_urls, labels = keep_texts, keep_urls, keep_labels

    y_all, mapping = encode_labels(labels)
    assert mapping == {"FoxNews": 0, "NBC": 1}, mapping
    y_all = y_all.numpy()
    print("Examples:", len(texts), "| FoxNews:", int(np.sum(y_all == 0)), "| NBC:", int(np.sum(y_all == 1)))

    all_idx = np.arange(len(texts))
    train_idx, rest_idx = train_test_split(all_idx, test_size=0.2, random_state=args.seed, stratify=y_all)
    val_idx, test_idx = train_test_split(rest_idx, test_size=0.5, random_state=args.seed, stratify=y_all[rest_idx])

    def take(items, idx):
        out = []
        for i in idx:
            out.append(items[i])
        return out

    train_texts, val_texts, test_texts = take(texts, train_idx), take(texts, val_idx), take(texts, test_idx)
    train_urls, val_urls, test_urls = take(raw_urls, train_idx), take(raw_urls, val_idx), take(raw_urls, test_idx)
    y_train, y_val, y_test = y_all[train_idx], y_all[val_idx], y_all[test_idx]
    print("Split sizes: train", len(train_idx), "| val", len(val_idx), "| test", len(test_idx))

    val_probes = make_probe_sets(val_urls, y_val)
    probes = make_probe_sets(test_urls, y_test)
    for name in probes:
        print(f"{name}: {len(val_probes[name][0])} made-up links from val, "
              f"{len(probes[name][0])} from test")
    val_probe_ids = {}
    for name in val_probes:
        new_texts = []
        for url in val_probes[name][0]:
            new_texts.append(url_to_text(url))
        val_probe_ids[name] = texts_to_bucket_ids(new_texts)

    eval_sets = {
        "val": (val_urls, y_val),
        "test": (test_urls, y_test),
        "NBC politics probe": probes["NBC politics probe"],
        "Fox shopping probe": probes["Fox shopping probe"],
    }

    train_ids = texts_to_bucket_ids(train_texts)
    val_ids = texts_to_bucket_ids(val_texts)
    eval_ids = {}
    for name in eval_sets:
        new_texts = []
        for url in eval_sets[name][0]:
            new_texts.append(url_to_text(url))
        eval_ids[name] = texts_to_bucket_ids(new_texts)

    results = []

    majority = int(np.bincount(y_train).argmax())
    for name in eval_sets:
        true_y = eval_sets[name][1]
        row = {"model": "Majority class", "set": name}
        row.update(compute_metrics(np.full(len(true_y), majority), true_y))
        results.append(row)

    print("\n=== Baseline network (original code) ===")
    baseline_train_texts = []
    for url in train_urls:
        baseline_train_texts.append(_slug_to_text(urlparse(url).path))
    baseline_val_texts = []
    for url in val_urls:
        baseline_val_texts.append(_slug_to_text(urlparse(url).path))
    baseline_model = HashedTextClassifier(num_buckets=50000, embed_dim=128, hidden_dim=128, num_classes=2)
    baseline_history = train(baseline_model, baseline_train_texts, torch.tensor(y_train),
                             baseline_val_texts, torch.tensor(y_val), epochs=5)
    for name in eval_sets:
        b_texts = []
        for url in eval_sets[name][0]:
            b_texts.append(_slug_to_text(urlparse(url).path))
        preds = baseline_model.predict(b_texts)
        row = {"model": "Baseline NN", "set": name}
        row.update(compute_metrics(preds, eval_sets[name][1]))
        results.append(row)

    print("\n=== Logistic regression: hyperparameter search on the validation set ===")
    lr_grid = [0.1, 0.3, 1.0]
    weight_decay_grid = [0.0, 0.001, 0.01]
    search_rows = []
    best = None
    for lr in lr_grid:
        for wd in weight_decay_grid:
            set_seed(args.seed)
            model = NewsClassifier()
            best_epoch, history = train_logistic_regression(
                model, train_ids, y_train, val_ids, y_val,
                lr=lr, weight_decay=wd, max_epochs=args.max_epochs, batch_size=args.batch_size)
            val_loss, val_acc = lr_loss_and_accuracy(model, val_ids, y_val)

            probe_acc = {}
            for name in val_probes:
                probs = predict_probs_in_chunks(model, val_probe_ids[name], "lr")
                probe_acc[name] = float(np.mean(probs.argmax(dim=1).numpy() == val_probes[name][1]))

            score = (val_acc + probe_acc["NBC politics probe"] + probe_acc["Fox shopping probe"]) / 3

            print(f"lr={lr:<4} weight_decay={wd:<6} best epoch={best_epoch:2d} | val loss {val_loss:.4f} "
                  f"acc {val_acc:.4f} | NBC politics probe {probe_acc['NBC politics probe']:.3f} "
                  f"Fox shopping probe {probe_acc['Fox shopping probe']:.3f} | score {score:.4f}")
            search_rows.append({"lr": lr, "weight_decay": wd, "best_epoch": best_epoch,
                                "val_loss": val_loss, "val_acc": val_acc,
                                "val_nbc_politics_probe": probe_acc["NBC politics probe"],
                                "val_fox_shopping_probe": probe_acc["Fox shopping probe"],
                                "selection_score": score})
            if best is None or score > best["score"] or (score == best["score"] and val_loss < best["val_loss"]):
                best = {"lr": lr, "weight_decay": wd, "best_epoch": best_epoch,
                        "val_acc": val_acc, "val_loss": val_loss, "score": score,
                        "model": model, "history": history}
    pd.DataFrame(search_rows).to_csv(os.path.join(args.results_dir, "lr_search.csv"), index=False)
    print(f"Chosen: lr={best['lr']}, weight_decay={best['weight_decay']}, epochs={best['best_epoch']}")
    eval_model = best["model"]

    print("\n=== Comparison: logistic regression trained with AdamW (first version) ===")
    set_seed(args.seed)
    adamw_model = NewsClassifier()
    adamw_epoch, _ = train_logistic_regression(
        adamw_model, train_ids, y_train, val_ids, y_val, lr=0.01, weight_decay=0.1,
        max_epochs=args.max_epochs, batch_size=args.batch_size, optimizer_name="adamw")
    for name in eval_sets:
        probs = predict_probs_in_chunks(adamw_model, eval_ids[name], "lr")
        row = {"model": "LR with AdamW (not used)", "set": name}
        row.update(compute_metrics(probs.argmax(dim=1).numpy(), eval_sets[name][1]))
        results.append(row)

    print("\n=== Decision tree: choosing ccp_alpha by 5-fold cross-validation ===")
    X_train_sparse = build_sparse_counts(train_ids)
    best_ccp_alpha, cv_acc = choose_ccp_alpha(X_train_sparse, y_train)
    tree_clf = DecisionTreeClassifier(random_state=42, ccp_alpha=best_ccp_alpha)
    tree_clf.fit(X_train_sparse, y_train)
    print(f"Chosen ccp_alpha={best_ccp_alpha:.6f} | mean CV accuracy {cv_acc:.4f} | "
          f"{tree_clf.tree_.node_count} nodes, depth {tree_clf.get_depth()}")
    copy_tree_into_model(eval_model, tree_clf)

    for which, label in [("lr", "Logistic regression"), ("tree", "Pruned tree"), ("ensemble", "LR + tree (final)")]:
        for name in eval_sets:
            probs = predict_probs_in_chunks(eval_model, eval_ids[name], which)
            row = {"model": label, "set": name}
            row.update(compute_metrics(probs.argmax(dim=1).numpy(), eval_sets[name][1]))
            results.append(row)

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(args.results_dir, "metrics.csv"), index=False)
    table = results_df.pivot(index="model", columns="set", values="accuracy")
    table = table[["val", "test", "NBC politics probe", "Fox shopping probe"]]
    table = table.loc[["Majority class", "Baseline NN", "LR with AdamW (not used)",
                       "Logistic regression", "Pruned tree", "LR + tree (final)"]]
    print("\n=== Accuracy (probes: fraction of made-up links labelled correctly) ===")
    print(table.round(4).to_string())
    print("\nConfusion matrix of the final ensemble on the test split (NBC = positive):")
    final_test = results_df[(results_df["model"] == "LR + tree (final)") & (results_df["set"] == "test")].iloc[0]
    print(f"  TP={final_test['TP']} FN={final_test['FN']} FP={final_test['FP']} TN={final_test['TN']} | "
          f"NBC precision {final_test['nbc_precision']:.4f} recall {final_test['nbc_recall']:.4f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    lr_hist = best["history"]
    ax1.plot(range(1, len(baseline_history["train_loss"]) + 1), baseline_history["train_loss"], "--", label="baseline train")
    ax1.plot(range(1, len(baseline_history["val_loss"]) + 1), baseline_history["val_loss"], "--", label="baseline validation")
    ax1.plot(range(1, len(lr_hist["train_loss"]) + 1), lr_hist["train_loss"], label="LR train")
    ax1.plot(range(1, len(lr_hist["val_loss"]) + 1), lr_hist["val_loss"], label="LR validation")
    ax1.axvline(best["best_epoch"], color="gray", linestyle=":", label="LR early-stopping epoch")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("loss"); ax1.set_title("Loss"); ax1.legend()
    ax2.plot(range(1, len(baseline_history["train_acc"]) + 1), baseline_history["train_acc"], "--", label="baseline train")
    ax2.plot(range(1, len(baseline_history["val_acc"]) + 1), baseline_history["val_acc"], "--", label="baseline validation")
    ax2.plot(range(1, len(lr_hist["train_acc"]) + 1), lr_hist["train_acc"], label="LR train")
    ax2.plot(range(1, len(lr_hist["val_acc"]) + 1), lr_hist["val_acc"], label="LR validation")
    ax2.set_xlabel("epoch"); ax2.set_ylabel("accuracy"); ax2.set_title("Accuracy"); ax2.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.results_dir, "learning_curves.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    for model_name in table.index:
        plt.plot(list(table.columns), list(table.loc[model_name]), marker="o", label=model_name)
    plt.ylim(0, 1.05)
    plt.ylabel("accuracy")
    plt.title("Model comparison (probes are made-up links)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(args.results_dir, "model_comparison.png"), dpi=150)
    plt.close()

    print("\n=== Final model: retraining on all", len(texts), "links ===")
    all_ids = texts_to_bucket_ids(texts)
    set_seed(args.seed)
    final_model = NewsClassifier()
    train_logistic_regression_fixed_epochs(final_model, all_ids, y_all, lr=best["lr"],
                                           weight_decay=best["weight_decay"],
                                           epochs=best["best_epoch"], batch_size=args.batch_size)
    final_tree = DecisionTreeClassifier(random_state=42, ccp_alpha=best_ccp_alpha)
    final_tree.fit(build_sparse_counts(all_ids), y_all)
    copy_tree_into_model(final_model, final_tree)

    summary = describe_model(final_model, final_tree, make_bucket_to_words(texts))
    print(summary)
    with open(os.path.join(args.results_dir, "final_model_summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"lr={best['lr']}, weight_decay={best['weight_decay']}, epochs={best['best_epoch']}, "
                f"ccp_alpha={best_ccp_alpha}\n\n")
        f.write(summary)

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    torch.save(final_model.state_dict(), args.output)
    print(f"Saved trained model to {args.output}")


if __name__ == "__main__":
    main()
