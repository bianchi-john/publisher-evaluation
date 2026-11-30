"""Storage: the released dataset (read-only, `dataset/`) and the user's evaluations (CSV ledgers in `data/`).

Ledgers are append-only CSV files written under a lock; an evaluation of the same article with the same model replaces
the previous one when read (the last row wins). The released dataset never changes, so what is derived from it is
computed once."""
from __future__ import annotations

import csv
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .urls import normalize_url

ARTICLE_FIELDS = ["article_id", "origin", "url", "domain", "title", "words", "evaluated_at", "anonymous_text"]
PREDICTION_FIELDS = ["article_id", "domain", "model", "builtin", "folds", "digest", "raw_score", "evaluated_at"]


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def paper_id(n):
    """Id of an article of the paper in the released files: paper-00000 (never confused with a URL or user-<hash>)."""
    return f"paper-{int(n):05d}"


def read_csv(path):
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Ledger:
    def __init__(self, path, fields):
        self.path, self.fields, self.lock = Path(path), fields, threading.Lock()

    def append(self, rows):
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            new = not self.path.exists()
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore")
                if new:
                    w.writeheader()
                w.writerows(rows)

    def rows(self):
        with self.lock:
            return read_csv(self.path)


class Store:
    def __init__(self, dataset_dir, data_dir):
        self.dataset_dir, self.data_dir = Path(dataset_dir), Path(data_dir)
        self.articles = Ledger(self.data_dir / "articles.csv", ARTICLE_FIELDS)
        self.predictions = Ledger(self.data_dir / "predictions.csv", PREDICTION_FIELDS)
        self.split = {r["domain"]: int(r["fold"]) for r in read_csv(self.dataset_dir / "split.csv")}
        self._released = self._by_url = self._paper_rows = self._groups = None

    # ------------------------------------------------------------------ released dataset (computed once)
    def released(self):
        """Rows of dataset/predictions.csv: article_id, url, domain, fold, score_<family>."""
        if self._released is None:
            self._released = read_csv(self.dataset_dir / "predictions.csv")
        return self._released

    def paper_article(self, url):
        """The id of the paper's article with this (normalized) URL, if any."""
        if self._by_url is None:
            self._by_url = {}
            for r in self.released():
                try:
                    self._by_url[normalize_url(r["url"])] = r["article_id"]
                except Exception:
                    pass
        return self._by_url.get(url)

    def paper_rows(self):
        """article_id -> {article_id, url, domain, origin "paper", title "", scores {model: score}} (do not modify)."""
        if self._paper_rows is None:
            self._paper_rows = {r["article_id"]: {"article_id": r["article_id"], "url": r["url"], "domain": r["domain"],
                                                  "origin": "paper", "title": "",
                                                  "scores": {k[6:]: round(float(v), 2) for k, v in r.items()
                                                             if k.startswith("score_") and v not in ("", None)}}
                                for r in self.released()}
        return self._paper_rows

    def paper_groups(self):
        """(domain, model) -> the out-of-fold scores of the paper's articles of that outlet (do not modify)."""
        if self._groups is None:
            groups = {}
            for r in self.released():
                for k, v in r.items():
                    if k.startswith("score_") and v not in ("", None):
                        groups.setdefault((r["domain"], k[6:]), []).append(float(v))
            self._groups = {key: np.array(v) for key, v in groups.items()}
        return self._groups

    def is_paper_prediction(self, article_id, model):
        """True if the released dataset already has this model's score for this article (the paper's score stands)."""
        row = self.paper_rows().get(article_id)
        return row is not None and model in row["scores"]

    # ------------------------------------------------------------------ user evaluations
    def save(self, article, anonymous_text, results, keep_text):
        t = now()
        self.articles.append([{"article_id": article.article_id, "origin": article.origin, "url": article.url or "",
                               "domain": article.domain, "title": article.title, "words": len(article.text.split()),
                               "evaluated_at": t, "anonymous_text": anonymous_text if keep_text else ""}])
        self.predictions.append([{"article_id": article.article_id, "domain": article.domain, "model": r["model"],
                                  "builtin": "1" if r["builtin"] else "0", "folds": r["folds"], "digest": r["digest"],
                                  "raw_score": f"{r['raw_score']:.6f}", "evaluated_at": t}
                                 for r in results if r["status"] == "ok"])

    def user_articles(self):
        last = {}
        for r in self.articles.rows():
            last[r["article_id"]] = r
        return last

    def user_predictions(self):
        """The user's predictions (last per article and model), without those the released dataset already has."""
        last = {}
        for r in self.predictions.rows():
            last[(r["article_id"], r["model"])] = r
        return [r for r in last.values() if not self.is_paper_prediction(r["article_id"], r["model"])]
