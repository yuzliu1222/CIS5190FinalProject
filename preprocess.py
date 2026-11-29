from __future__ import annotations

import csv
import html
import os
import re
from typing import List, Tuple
from urllib.parse import urlparse, unquote

NBC_NEWS_ID = r"-[a-z]{1,4}\d{3,}$"

# Baseline function
def _slug_to_text(path: str) -> str:
    # Take last segments, split on -, _, and decode
    segments = [seg for seg in path.split("/") if seg]
    if not segments:
        return ""
    tail = segments[-1]
    tail = tail.split("?")[0]
    tail = tail.split("#")[0]
    tail = tail.rsplit(".", 1)[0]  # drop extension
    # Replace separators with spaces and unescape
    text = tail.replace("-", " ").replace("_", " ")
    text = unquote(html.unescape(text))
    return text.strip()


def _link_to_text(path: str) -> str:
    segments = [seg for seg in path.split("/") if seg]
    extra_tag = "pathdepth" + str(len(segments))

    if not segments:
        return extra_tag

    # new head line
    tail = segments[-1]
    tail = tail.split("?")[0]
    tail = tail.split("#")[0]
    tail = tail.rsplit(".", 1)[0]  # drop extension

    # make all letters to lower case
    tail = tail.lower()

    # Search for NBC news id (ex: ncsl852081, ncpn146，rcna606883，n605931)
    # 1-4 charaters + 3 or more digits
    # If there is news ID, tag the data with nbcidtag
    if re.search(NBC_NEWS_ID, tail):
        extra_tag = extra_tag + " " + "nbcidtag"
        # remove the news id
        tail = re.sub(NBC_NEWS_ID, "", tail)

    # Convert html escape characters to characters
    tail = unquote(html.unescape(tail))

    # Only keep the letters, and remove any extral speace
    text = re.sub(r"[^a-z]+", " ", tail).strip()

    text = text + " " + extra_tag
    return text.strip()


def _label_from_host(netloc: str) -> str:
    host = netloc.lower()
    if "foxnews" in host:
        return "FoxNews"
    if "nbcnews" in host or "nbc.com" in host or "nbc" in host:
        return "NBC"
    return ""


# Baseline logic, without skip logic
def _process(url: str, texts: List[str], labels: List[str]) -> None:
    parsed = urlparse(url)
    label = _label_from_host(parsed.netloc)
    text = _link_to_text(parsed.path)

    texts.append(text)
    labels.append(label)

def prepare_data(csv_path: str) -> Tuple[List[str], List[str]]:
    """
    Template preprocessing for leaderboard.

    Requirements:
    - Must read the provided data path at `path`.
    - Must return a tuple (X, y):
        X: a list of model-ready inputs (these must match what your model expects in predict(...))
        y: a list of ground-truth labels aligned with X (same length)

    Notes:
    - The evaluation backend will call this function with the shared validation data
    - Ensure the output format (types, shapes) of X matches your model's predict(...) inputs.
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    texts: List[str] = []
    labels: List[str] = []

    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        # If no header named 'url', try to handle a single-column CSV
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
    # Example usage
    input_csv = "url_train.csv"
    X, y = prepare_data(input_csv)