from __future__ import annotations

import csv
import html
import os
import re
from typing import List, Tuple
from urllib.parse import urlparse, unquote


NBC_ID_PATTERN = r"-[a-z]*\d{6,}$"


def _slug_to_text(path: str) -> str:
    segments = [seg for seg in path.split("/") if seg]
    if not segments:
        return ""
    tail = segments[-1]
    tail = tail.split("?")[0]
    tail = tail.split("#")[0]
    tail = tail.rsplit(".", 1)[0]
    text = tail.replace("-", " ").replace("_", " ")
    text = unquote(html.unescape(text))
    return text.strip()


def url_to_text(url: str) -> str:
    path = urlparse(url.strip()).path
    slug = path.rstrip("/").rsplit("/", 1)[-1]
    slug = unquote(html.unescape(slug)).lower()
    slug = re.sub(r"\.(html?|php|aspx?)$", "", slug)
    words = re.split(r"[-_\s]+", slug)
    headline = " ".join(word for word in words if not re.search(r"\d", word))
    return re.sub(r"[^a-z]+", " ", headline).strip()


def _label_from_host(netloc: str) -> str:
    host = netloc.lower()
    if "foxnews" in host:
        return "FoxNews"
    if "nbcnews" in host or "nbc.com" in host or "nbc" in host:
        return "NBC"
    return ""


def _process(url: str, texts: List[str], labels: List[str]) -> None:
    parsed = urlparse(url)
    label = _label_from_host(parsed.netloc)

    text = url_to_text(url)
    texts.append(text)
    labels.append(label)


def prepare_data(csv_path: str) -> Tuple[List[str], List[str]]:
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    texts: List[str] = []
    labels: List[str] = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "url" not in (reader.fieldnames or []):
            f.seek(0)
            for row in csv.reader(f):
                if row:
                    _process(row[0], texts, labels)
        else:
            for row in reader:
                _process(row.get("url", "") or "", texts, labels)

    return texts, labels


if __name__ == "__main__":
    input_csv = "../url_train.csv"
    X, y = prepare_data(input_csv)
    for i in range(5):
        print(y[i], "|", X[i])
