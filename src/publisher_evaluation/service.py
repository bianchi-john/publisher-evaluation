"""The tool's core: models, leakage guard, evaluation of one article, outlet aggregation. Used by the API and the CLI."""
from __future__ import annotations

import dataclasses
import json
import queue
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np

from . import models as M
from .anonymize import Anonymizer
from .article import fetch, from_text
from .errors import AppError
from .store import Store, now
from .urls import normalize_domain

BOOTSTRAP, CI_SEED = 2000, 20261112
MAX_LOADED_MODELS = 5          # ONNX sessions kept in memory (a ModernBERT fold takes about 650 MB of RAM)
SORT_KEYS = {"domain", "url", "origin"}


def outlet_stats(domain, model, paper, user, fold):
    """n, mean, SD and bootstrap 95% CI of the mean of an outlet's article scores (clipped to 0-100)."""
    x = np.clip(np.concatenate([paper, user]), 0, 100)
    row = {"domain": domain, "model": model, "n": len(x), "n_paper": len(paper), "mean": round(float(x.mean()), 2),
           "sd": round(float(x.std(ddof=1)), 2) if len(x) > 1 else None, "ci_low": None, "ci_high": None,
           "paper_fold": fold}
    if len(x) >= 2:
        rng = np.random.default_rng(CI_SEED)
        means = x[rng.integers(0, len(x), (BOOTSTRAP, len(x)))].mean(1)
        row["ci_low"], row["ci_high"] = (round(float(v), 2) for v in np.percentile(means, [2.5, 97.5]))
    return row


class Service:
    def __init__(self, root, data_dir=None, device=None, offline=False, public=False,
                 max_loaded_models=MAX_LOADED_MODELS):
        self.root = Path(root)
        self.models_dir, self.dataset_dir = self.root / "models", self.root / "dataset"
        self.data_dir = Path(data_dir) if data_dir else self.root / "data"
        self.device = device or ("cuda" if M.gpu_memory_gb() >= M.MIN_GPU_GB else "cpu")
        self.offline, self.public, self.max_loaded_models = offline, public, max(1, max_loaded_models)
        self.store = Store(self.dataset_dir, self.data_dir)
        self.probes = [json.loads(x) for x in (self.dataset_dir / "probes.jsonl").read_text().splitlines() if x.strip()]
        self.cache = M.FileCache(self.data_dir / "file_hashes.json")
        self._custom_checked = {}
        self._runners = OrderedDict()
        self._paper_stats = {}
        self.models = []
        self.lock = threading.RLock()
        self.anonymizer = Anonymizer(self.dataset_dir / "anonymizer.json", self.device)
        self.jobs, self.queue = {}, queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()
        self.scan()
        # the paper's outlet statistics (about 3 s) are computed in the background, so the first page view is fast
        threading.Thread(target=self.publishers, daemon=True).start()

    def require_local(self):
        if self.public:
            raise AppError("LOCAL_ONLY", "This is a read-only instance: evaluations and model imports run only on a "
                                         "local installation.")

    # ------------------------------------------------------------------ models
    def scan(self):
        with self.lock:
            builtin = M.scan_builtin(self.models_dir, self.cache)
            custom = M.scan_custom(self.models_dir, self.probes, self.cache, self._custom_checked)
            self.cache.save()
            self.models = builtin + custom
            self._runners.clear()
            return self.models

    def families(self):
        """Built-in families with their fold models (in the paper's order), then the custom models (one entry each)."""
        fam = {}
        order = list(M.FAMILY_LABELS)
        for m in sorted(self.models, key=lambda m: (order.index(m.family) if m.family in order else 99, m.model_id)):
            fam.setdefault(m.family if m.builtin else m.model_id, []).append(m)
        return fam

    def runner(self, model):
        """The runner of a model, loaded once; at most `max_loaded_models` ONNX sessions stay in memory."""
        if model.model_id in self._runners:
            self._runners.move_to_end(model.model_id)
            return self._runners[model.model_id]
        r = self._runners[model.model_id] = M.make_runner(model, self.models_dir, self.device)
        onnx = [k for k, v in self._runners.items() if isinstance(v, M.OnnxRunner)]
        for k in onnx[:max(0, len(onnx) - self.max_loaded_models)]:
            del self._runners[k]
        return r

    # ------------------------------------------------------------------ leakage guard
    def plan(self, domain):
        """For every family/custom model: which models to use on an article of `domain`, or why none (docs/design §4)."""
        fold = self.store.split.get(normalize_domain(domain))
        out = []
        for key, group in self.families().items():
            ready = [m for m in group if m.status == "ready"]
            first = group[0]
            entry = {"model": key, "label": first.label, "builtin": first.builtin,
                     "use": [], "folds": "", "status": "ok", "reason": ""}
            if first.builtin:
                if fold is not None:
                    entry["use"] = [m for m in ready if m.fold == fold]
                    entry["folds"] = str(fold)
                    missing = f"the model of fold {fold} (the only one that never saw this outlet)"
                else:
                    entry["use"] = sorted(ready, key=lambda m: m.fold)
                    entry["folds"] = "1-5"
                    missing = "all five fold models (this outlet is new: the score is their mean)"
                    if len(entry["use"]) != 5:
                        entry["use"] = []
                if not entry["use"]:
                    entry["status"] = "unavailable"
                    reasons = sorted({r for m in group for r in m.reasons})
                    entry["reason"] = "; ".join(reasons) if reasons else f"missing {missing}"
            else:
                m, training = first, first.training
                entry["folds"] = "custom"
                if m.status != "ready":
                    entry["status"], entry["reason"] = "unavailable", "; ".join(m.reasons)
                elif fold is None or training.get("outlets") == "none_of_the_dataset" or training.get("held_out_fold") == fold:
                    entry["use"] = [m]
                else:
                    entry["status"] = "leakage"
                    entry["reason"] = (f"this outlet is in fold {fold} of the paper and the model declares "
                                       + (f"held-out fold {training['held_out_fold']}" if training
                                          else "no training information") + ": it may have been trained on it")
            out.append(entry)
        return out

    # ------------------------------------------------------------------ evaluation
    def check_models(self, models):
        """The models chosen by the user (family keys of built-in models, ids of custom models): None = all."""
        if models is None:
            return None
        models = set(models)
        unknown = models - set(self.families())
        if unknown:
            raise AppError("INVALID_INPUT", f"Unknown models: {', '.join(sorted(unknown))}.")
        if not models:
            raise AppError("INVALID_INPUT", "Choose at least one model.")
        return models

    def score(self, text, domain, models=None):
        """The score of every model (or of the chosen ones), with the leakage guard."""
        results = []
        for entry in self.plan(domain):
            if models is not None and entry["model"] not in models:
                continue
            r = {k: entry[k] for k in ("model", "label", "builtin", "folds", "status", "reason")}
            r.update(raw_score=None, score=None, fold_scores=[], digest="", seconds=0.0)
            if entry["status"] == "ok":
                t = time.time()
                try:
                    with self.lock:
                        vals = self._predict(entry["use"], text)
                    if not np.all(np.isfinite(vals)):
                        raise AppError("MODEL_NOT_RUNNABLE", "the model returned a value that is not a number")
                    raw = float(np.mean(vals))
                    r.update(raw_score=raw, score=float(np.clip(raw, 0, 100)), fold_scores=[float(v) for v in vals],
                             digest=",".join(m.digest[:16] for m in entry["use"]), seconds=round(time.time() - t, 2))
                    if not entry["builtin"] and not -20 <= raw <= 120:
                        r["reason"] = "raw output outside the 0-100 scale; shown clipped"
                except Exception as e:
                    r.update(status="error", reason=f"{type(e).__name__}: {e}")
            results.append(r)
        return results

    def _predict(self, use, text):
        if use[0].kind == "embedding_head":                     # one backbone pass, five heads
            vec = self.runner(use[0]).vectors([text])
            return np.array([self.runner(m).head.predict(vec)[0] for m in use])
        return np.array([self.runner(m)([text])[0] for m in use])

    def evaluate(self, url=None, title=None, text=None, domain=None, keep_text=False, models=None,
                 progress=lambda s: None):
        models = self.check_models(models)
        progress("reading the article")
        article = fetch(url, self.offline) if url else from_text(title, text, domain)
        paper = self.store.paper_article(article.url) if article.url else None
        if paper:                                   # an article of the paper: its id, so it is never counted twice
            article = dataclasses.replace(article, article_id=paper)
        progress("anonymizing (GLiNER)")
        anonymous, replaced = self.anonymizer.anonymize(article.text, article.domain)
        progress("scoring")
        results = self.score(anonymous, article.domain, models)
        self.store.save(article, anonymous, results, keep_text)
        fold = self.store.split.get(article.domain)
        return {"article": {"article_id": article.article_id, "origin": article.origin, "url": article.url,
                            "domain": article.domain, "title": article.title, "words": len(article.text.split()),
                            "known_outlet": fold is not None, "paper_fold": fold, "paper_article": paper},
                "anonymous_text": anonymous, "replacements": [{"original": o, "placeholder": p} for o, p in replaced],
                "results": results, "evaluated_at": now()}

    # ------------------------------------------------------------------ jobs (one at a time: GPU and GLiNER)
    def submit(self, **kwargs):
        self.require_local()
        self.check_models(kwargs.get("models"))                 # refuse a wrong choice before queueing
        if sum(j["state"] in ("queued", "running") for j in self.jobs.values()) >= 20:
            raise AppError("TOO_MANY_REQUESTS", "Too many evaluations waiting; try again later.")
        jid = uuid.uuid4().hex[:12]
        self.jobs[jid] = {"job_id": jid, "state": "queued", "step": "waiting", "created_at": now()}
        self.queue.put((jid, kwargs))
        return self.jobs[jid]

    def _worker(self):
        while True:
            jid, kwargs = self.queue.get()
            job = self.jobs[jid]
            job["state"] = "running"
            try:
                job["result"] = self.evaluate(**kwargs, progress=lambda s: job.__setitem__("step", s))
                job["state"] = "done"
            except AppError as e:
                job.update(state="failed", error=e.as_dict())
            except Exception as e:
                traceback.print_exc()
                job.update(state="failed", error={"code": "INTERNAL_ERROR", "message": f"{type(e).__name__}: {e}",
                                                  "details": {}})
            job["step"] = ""

    # ------------------------------------------------------------------ outlets
    def publishers(self, model=None):
        """Per outlet and model: n, mean, SD, bootstrap 95% CI of the mean (scores clipped to 0-100). The statistics of
        outlets with only the paper's articles are computed once; the others are recomputed with the user's articles."""
        paper = self.store.paper_groups()
        user = {}
        for p in self.store.user_predictions():
            user.setdefault((p["domain"], p["model"]), []).append(float(p["raw_score"]))
        out = []
        for key in set(paper) | set(user):
            if model and key[1] != model:
                continue
            fold = self.store.split.get(key[0])
            if key in user:
                out.append(outlet_stats(*key, paper.get(key, np.array([])), np.array(user[key]), fold))
            else:
                if key not in self._paper_stats:
                    self._paper_stats[key] = outlet_stats(*key, paper[key], np.array([]), fold)
                out.append(self._paper_stats[key])
        return sorted(out, key=lambda r: (r["domain"], r["model"]))

    # ------------------------------------------------------------------ articles
    def _rows(self, only=None):
        """Article rows (the paper's and the user's) with all their scores; `only`: a set of article ids."""
        paper, users = self.store.paper_rows(), self.store.user_articles()
        preds = {}
        for p in self.store.user_predictions():
            if only is None or p["article_id"] in only:
                preds.setdefault(p["article_id"], []).append(p)
        wanted = only if only is not None else paper.keys() | users.keys()
        rows = {aid: paper[aid] for aid in wanted if aid in paper}
        for aid in wanted:
            if aid not in rows and aid in users:
                u = users[aid]
                rows[aid] = {"article_id": aid, "url": u["url"], "domain": u["domain"], "origin": u["origin"],
                             "title": u["title"], "scores": {}}
        for aid, ps in preds.items():
            if aid in rows:
                rows[aid] = row = {**rows[aid], "scores": dict(rows[aid]["scores"])}    # the cached rows stay as they are
                for p in ps:
                    row["scores"][p["model"]] = round(float(p["raw_score"]), 2)
        return rows

    def articles(self, domain=None, q="", origin="", sort="domain", desc=False, offset=0, limit=None):
        """{total, models, rows}: filtered (domain exact, q in domain or URL, origin), sorted, one page."""
        q = (q or "").strip().lower()
        rows = [r for r in self._rows().values()
                if (not domain or r["domain"] == domain) and (not origin or r["origin"] == origin)
                and (not q or q in r["domain"] or q in (r["url"] or "").lower())]
        order = list(M.FAMILY_LABELS)
        models = sorted({m for r in rows for m in r["scores"]}, key=lambda m: (order.index(m) if m in order else 99, m))
        if sort in models:                            # articles without this score last, in both directions
            have = sorted((r for r in rows if sort in r["scores"]), key=lambda r: r["scores"][sort], reverse=desc)
            rows = have + [r for r in rows if sort not in r["scores"]]
        else:
            key = sort if sort in SORT_KEYS else "domain"
            rows.sort(key=lambda r: (r[key] or "", r["article_id"]), reverse=desc)
        return {"total": len(rows), "models": models, "rows": rows[offset:offset + limit] if limit else rows[offset:]}

    def article_detail(self, article_id):
        rows = self._rows(only={article_id})
        if article_id not in rows:
            raise AppError("NOT_FOUND", "No such article.")
        user = self.store.user_articles().get(article_id) or {}
        return {**rows[article_id], "anonymous_text": user.get("anonymous_text", "")}
