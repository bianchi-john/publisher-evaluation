"""Builds the notebooks of attempt 20. A notebook whose code did not change is left untouched (outputs included)."""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def notebook(cells, name):
    for c in cells:                           # the parameter cell (UPPERCASE = value) is tagged for papermill
        if c.cell_type == "code" and c.source.split("\n")[0].split("=")[0].strip().isupper() and "import" not in c.source:
            c.metadata["tags"] = ["parameters"]; break
    for c in cells:
        if c.cell_type == "code":
            compile(c.source, name, "exec")
    old = HERE / name
    if old.exists() and [c.source for c in nbf.read(old, as_version=4).cells
                         if "injected-parameters" not in c.metadata.get("tags", [])] == [c.source for c in cells]:
        print(name, "unchanged"); return
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, old)
    print(name, len(cells), "cells")


SETUP = '''import warnings

import numpy as np
import pandas as pd

import common as C

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 90)
C.OUT.mkdir(parents=True, exist_ok=True)
LOG = C.OUT / "log.txt"
print(C.environment())'''

# ------------------------------------------------------------------------------------------------ 1. scraping
notebook([
    md("""# 1. Scraping

`scraper.py` (run with `run_scraper.sh`) downloaded up to 200 articles per political NewsGuard outlet in October 2026,
in two rounds, saving the raw HTML. **Not re-run here**: this notebook reads what the two rounds produced."""),
    code(SETUP + '''
import json

from cleaning import read_status'''),
    code('''for folder in C.SCRAPING:
    cfg = json.load(open(folder / "config.json")); p = cfg["parametri"]
    print(f"{folder.name}: {cfg['testate']} outlets | max {p['MAX_ARTICOLI']} articles and {p['MAX_TENTATIVI']} URLs per outlet, "
          f"min {p['MIN_PAROLE']} words, {p['PAUSA']} s between requests, {p['TEMPO_TESTATA'] // 60} min per outlet")'''),
    code('''status = read_status(C.SCRAPING)
print(f"outlets tried: {len(status):,}; articles over 100 words: {status.articoli.sum():,}")
status.esito.str.replace(r" \\(.*\\)", "", regex=True).value_counts().rename_axis("outcome").to_frame("outlets")'''),
    code('''status.articoli.describe().round(1).to_frame("articles per outlet").T'''),
], "01_scraping.ipynb")

# ------------------------------------------------------------------------------------------------ 2. cleaning
notebook([
    md("""# 2. Cleaning

Political outlets → text re-extracted from the HTML (trafilatura, precision) → English, 100–1,500 words, from 2025 →
no exact or near duplicates across outlets → at least 10 articles per outlet → one outlet per ownership group →
NewsGuard 2026 score and level (l1 < 40, l2 40–59, l3 60–74, l4 75–99, l5 = 100)."""),
    code('''N_JOBS = 32
NEAR_DUPLICATE = 0.5          # Jaccard of word 5-grams
CANDIDATES = 0.3              # MinHash looks for candidate pairs from this similarity (approximate), then >= NEAR_DUPLICATE
MIN_WORDS, MAX_WORDS = 100, 1500
MIN_ARTICLES = 10
FROM_DATE = "2025-01-01"'''),
    code(SETUP + '''
import hashlib

from joblib import Parallel, delayed

import cleaning as CL

steps = []
def step(name, df):
    steps.append({"step": name, "articles": len(df), "outlets": df.domain.nunique()})
    print(f"{name}: {len(df):,} articles, {df.domain.nunique():,} outlets")'''),
    md("## 2.1 Political outlets and text extraction"),
    code('''ng = CL.read_newsguard(C.NEWSGUARD)
outlets = CL.political_outlets(CL.read_status(C.SCRAPING), ng)
cache = C.OUT / "extracted.csv.gz"
if cache.exists():
    raw = pd.read_csv(cache)
else:
    rows = Parallel(n_jobs=N_JOBS)(delayed(CL.extract_outlet)(d, C.SCRAPING) for d in outlets)
    raw = pd.DataFrame([r for rr in rows for r in rr]); raw.to_csv(cache, index=False)
step("articles of political outlets", raw)
art = raw[raw.text.notna()].reset_index(drop=True)
step("with extracted text", art)'''),
    md("## 2.2 Language, length, date"),
    code('''art["language"] = Parallel(n_jobs=N_JOBS, batch_size=200)(delayed(CL.language)(t) for t in art.text)
art = art[art.language == "en"]
step("English", art)
art["words"] = art.text.str.split().str.len()
art = art[art.words.between(MIN_WORDS, MAX_WORDS)]
step(f"{MIN_WORDS}-{MAX_WORDS:,} words", art)
art["date"] = pd.to_datetime(art.date, errors="coerce")
art = art[art.date >= FROM_DATE].reset_index(drop=True).rename_axis("article_id").reset_index()
step(f"published from {FROM_DATE[:4]}", art)'''),
    md("## 2.3 Duplicates and near duplicates (across all outlets, the oldest copy is kept)"),
    code('''art["norm"] = art.text.map(CL.normalize)
art["fingerprint"] = art.norm.map(lambda s: hashlib.md5(s.encode()).hexdigest())
art = art.sort_values(["date", "article_id"]).drop_duplicates("fingerprint").sort_values("article_id")
step("no exact duplicates", art)
pairs = CL.similar_pairs(art.reset_index(drop=True), CANDIDATES, N_JOBS)
pairs = pairs[pairs.jaccard >= NEAR_DUPLICATE]
print(f"near-duplicate pairs: {len(pairs):,}, of which across outlets: {(pairs.outlet_a != pairs.outlet_b).sum():,}")
art = art[~art.article_id.isin(CL.copies_to_drop(pairs, art.set_index("article_id").date))]
step(f"no near duplicates (Jaccard >= {NEAR_DUPLICATE})", art)'''),
    md("## 2.4 Enough articles, one outlet per ownership group"),
    code('''n = art.groupby("domain").size()
art = art[art.domain.isin(n.index[n >= MIN_ARTICLES])]
step(f"outlets with >= {MIN_ARTICLES} articles", art)
art["group"] = art.domain.map(CL.ownership_groups(sorted(art.domain.unique()), ng))
kept = (art.groupby("domain").agg(group=("group", "first"), n=("article_id", "size")).reset_index()
        .sort_values(["n", "domain"], ascending=[False, True]).groupby("group").head(1).domain)
art = art[art.domain.isin(kept)]
step("one outlet per ownership group", art)'''),
    md("## 2.5 Labels and dataset"),
    code('''art["score"] = art.domain.map(ng.Score).astype(float)
art["label"] = C.level_from_score(art.score)
art["level"] = art.label.map(dict(enumerate(C.LEVELS)))
outlets = art.groupby("domain").agg(score=("score", "first"), label=("label", "first"), level=("level", "first"),
                                    articles=("article_id", "size"))
outlets["orientation"] = outlets.index.map(ng.Orientation).fillna("none")
art[["article_id", "domain", "url", "title", "date", "author", "text", "score", "label", "level"]] \\
    .to_csv(C.OUT / "articles.csv.gz", index=False)
outlets.to_csv(C.OUT / "outlets.csv")
pd.DataFrame(steps).set_index("step")'''),
    code('''pd.DataFrame({"outlets": outlets.level.value_counts(), "articles": art.level.value_counts()}).reindex(C.LEVELS).T'''),
    md("## Check: same dataset as attempt 16 (same rules, same data)"),
    code('''old = C.DATA / "tentativi" / "16_DataPreparation" / "articoli.csv.gz"
if old.exists():
    o = pd.read_csv(old)
    m = art.merge(o, on="article_id", suffixes=("", "_16"))
    print(f"articles {len(art):,} vs {len(o):,}; outlets {art.domain.nunique()} vs {o.domain.nunique()}; same ids: {set(art.article_id) == set(o.article_id)}")
    print({c: f"{(m[c].astype(str) == m[c16].astype(str)).mean():.2%}" for c, c16 in
           [("domain", "domain_16"), ("text", "text_16"), ("score", "score_16"), ("label", "label_16")]})'''),
], "02_cleaning.ipynb")

# ------------------------------------------------------------------------------------------------ 3. anonymization
notebook([
    md("""# 3. Anonymization

Three passes on every title and text (see `anonymization_ner.py`): links and e-mail addresses → `[URL]`, `[EMAIL]`;
the outlet's own name written from its domain → `[OUTLET]`; then a standard named-entity recognizer, GLiNER (zero-shot
NER, `urchade/gliner_large-v2.1`), with the labels "news outlet" → `[OUTLET]` and "journalist" → `[AUTHOR]` (every
outlet and every journalist, not only the publisher). Nothing else changes, no rewriting.
Check: articles that still contain the name of their own outlet."""),
    code('''THRESHOLD = 0.5'''),
    code(SETUP + '''
import anonymization_ner as AX

AX.THRESHOLD = THRESHOLD
art = pd.read_csv(C.OUT / "articles.csv.gz")
art["title"] = art.title.fillna(""); art["text"] = art.text.fillna("")'''),
    md("## Passes 1-2: links, e-mails, the outlet's own name"),
    code('''ruled, counts = AX.rules(art)
print("replacements:", counts)'''),
    md("## Pass 3: GLiNER (news outlets and journalists)"),
    code('''spans = AX.run(ruled, LOG)
print(f"spans: {len(spans):,} in {spans.article_id.nunique():,} articles ({spans.article_id.nunique() / len(art):.1%})")
text = {(a, f): t for f in ["title", "text"] for a, t in zip(ruled.article_id, ruled[f])}
spans["span"] = [text[(a, f)][s:e] for a, f, s, e in zip(spans.article_id, spans.field, spans.start, spans.end)]
for label, g in spans.groupby("label"):
    print(f"{label}: {len(g):,}; most frequent", g.span.value_counts().head(15).index.tolist())'''),
    code('''anon = AX.apply(ruled, spans)
print("spans kept (no placeholder, a capitalized name):"); print(spans.groupby("label").kept.agg(["sum", "size"]).to_string())
for label, g in spans[spans.kept].groupby("label"):
    print(f"{label}: most frequent kept", g.span.value_counts().head(15).index.tolist())
print(f"articles touched by GLiNER: {spans[spans.kept].article_id.nunique() / len(art):.1%}")
before, after = AX.own_name_left(art), AX.own_name_left(anon)
print(f"articles with the name of their own outlet: before {before['own name left'].mean():.1%}, after {after['own name left'].mean():.1%} "
      f"({after['own name left'].sum():,} articles)")
print("outlets with the most leftovers:", after.groupby("domain")["own name left"].sum().sort_values(ascending=False).head(10).to_dict())
anon[["article_id", "domain", "title", "date", "text", "score", "label", "level"]].to_csv(C.OUT / "articles_anonymous.csv.gz", index=False)
after.to_csv(C.OUT / "anonymization_check.csv", index=False)
print("saved", C.OUT / "articles_anonymous.csv.gz")'''),
], "03_anonymization.ipynb")

# ------------------------------------------------------------------------------------------------ 4. split
notebook([
    md("""# 4. Split

One split for both tasks, generated once: outlets sorted by exact score, in blocks of 5 consecutive outlets each one
goes to a different fold (seed `SPLIT_SEED`). It is balanced by score and, since levels are score ranges, by level."""),
    code(SETUP + '''
from models import score_split'''),
    code('''outlets = pd.read_csv(C.OUT / "outlets.csv", index_col="domain")
fold = score_split(outlets.score, C.SPLIT_SEED)
fold.rename("fold").rename_axis("domain").to_csv(C.OUT / "split.csv")
pd.crosstab(fold.rename("fold"), outlets.level)'''),
    code('''outlets.assign(fold=fold).groupby("fold").agg(outlets=("score", "size"), mean_score=("score", "mean"),
                                              sd_score=("score", "std"), articles=("articles", "sum")).round(1)'''),
    code('''old = C.DATA / "tentativi" / "18_PunteggioEsatto" / "split.csv"
if old.exists():
    print("same as the first split of attempt 18:", bool((pd.read_csv(old, index_col=0).split1.reindex(fold.index) == fold).all()))'''),
], "04_split.ipynb")

# ------------------------------------------------------------------------------------------------ 5. text representations (GPU)
notebook([
    md("""# 5. Frozen text representations (GPU)

Every article must fit whole: token counts for every tokenizer, no article above the limit. Then the frozen vectors:
Qwen3-Embedding-8B and its small version Qwen3-Embedding-0.6B (same instruction + article, last token), Mistral-Small-24B
Base (4 bit, mean of the tokens, layers 27 and 40: step 7 chooses between them on the inner folds), and ModernBERT-base
used as it is (mean of its last layer), the frozen counterpart of the ModernBERT trained in step 7."""),
    code('''QWEN = "Qwen/Qwen3-Embedding-8B"
QWEN_SMALL = "Qwen/Qwen3-Embedding-0.6B"
MISTRAL = "mistralai/Mistral-Small-24B-Base-2501"
BERT = "answerdotai/ModernBERT-base"
QWEN_BUDGET = 32768           # tokens per batch
MISTRAL_BUDGET = 8192         # smaller: all hidden states stay in memory
BERT_BUDGET = 32768
GPU_GB = 22'''),
    code(SETUP + '''

import models as MO

art, _ = MO.load()
texts = art.text.fillna("").tolist()
C.EMBEDDINGS.mkdir(parents=True, exist_ok=True)'''),
    code('''rows = []
for name, model, prefix in [("ModernBERT", BERT, ""), ("Qwen3-8B", QWEN, f"Instruct: {MO.QWEN_INSTRUCTION}\\nQuery:"), ("Mistral-24B", MISTRAL, "")]:
    n = MO.count_tokens(texts, model, prefix)
    limit = MO.MAX_TOKENS + (64 if prefix else 0)
    rows.append({"model": name, "median": int(np.median(n)), "99%": int(np.percentile(n, 99)), "max": int(n.max()),
                 "limit": limit, "truncated": int((n > limit).sum())})
tokens = pd.DataFrame(rows).set_index("model"); tokens.to_csv(C.OUT / "token_lengths.csv")
assert tokens.truncated.sum() == 0
tokens'''),
    code('''for name, model in [("Qwen3-8B", QWEN), ("Qwen3-0.6B", QWEN_SMALL)]:
    f = C.EMBEDDINGS / MO.EMBEDDING_FILES[name]
    if not f.exists():
        MO.wait_for_gpu(GPU_GB, LOG)
        np.save(f, MO.qwen_embeddings(texts, model, QWEN_BUDGET, LOG))
files = MO.EMBEDDING_FILES["Mistral-24B"]
if not all((C.EMBEDDINGS / f).exists() for f in files.values()):
    MO.wait_for_gpu(GPU_GB, LOG)
    E = MO.mistral_embeddings(texts, MISTRAL, list(files), MISTRAL_BUDGET, LOG, C.EMBEDDINGS / "mistral_partial.npy")
    for layer, f in files.items():
        np.save(C.EMBEDDINGS / f, E[layer])
    (C.EMBEDDINGS / "mistral_partial.npy").unlink(missing_ok=True)
f = C.EMBEDDINGS / MO.EMBEDDING_FILES["ModernBERT-frozen"]
if not f.exists():
    MO.wait_for_gpu(GPU_GB, LOG)
    np.save(f, MO.encoder_embeddings(texts, BERT, BERT_BUDGET, LOG))
art[["article_id"]].to_csv(C.EMBEDDINGS / "article_order.csv", index=False)
for name, files in MO.EMBEDDING_FILES.items():
    for file in (files.values() if isinstance(files, dict) else [files]):
        E = np.load(C.EMBEDDINGS / file, mmap_mode="r"); print(name, file, E.shape, "finite:", np.isfinite(E).all())'''),
], "05_embeddings.ipynb")

# ------------------------------------------------------------------------------------------------ 6-7. classification and regression
for number, task, what in [(6, "classification", "the 5 NewsGuard levels (logistic regression with balanced classes; "
                            "ModernBERT with balanced cross-entropy)"),
                           (7, "regression", "the exact NewsGuard score 0–100 (ridge; ModernBERT with squared error on "
                            "score/100)")]:
    notebook([
        md(f"""# {number}. {task.capitalize()}

Predict {what}. Same split, same models for both tasks. Linear models: the penalty is chosen with 3 inner folds of the
training outlets{' (for Mistral-24B, the layer too: 27 or 40)' if task == 'regression' else ''}. ModernBERT: 5 epochs, lr 3e-5, effective batch 32, last epoch kept. For every test article the
outputs are saved in `predictions/{task}/<model>/`, and every fold model in `Modelli/20_FromScratch/`."""),
        code(f'''TASK = "{task}"
MODELS = "{'TF-IDF,Qwen3-8B,Mistral-24B' if task == 'classification' else 'TF-IDF,Qwen3-0.6B,Qwen3-8B,Mistral-24B,ModernBERT-frozen'}"     # "ModernBERT" runs on the GPU
N_JOBS = 16'''),
        code(SETUP + '''

import models as MO

art, outlets = MO.load()'''),
        code('''for name in MODELS.split(","):
    for k in range(1, 6):
        if name == "ModernBERT":
            MO.bert_fold(TASK, art, k, "answerdotai/ModernBERT-base", name, LOG)
        else:
            MO.linear_fold(TASK, name, art, k, X=None if name == "TF-IDF" else MO.load_embeddings(name, art),
                           n_jobs=N_JOBS, logfile=LOG)'''),
        code('''for name in MODELS.split(","):
    folder = C.PREDICTIONS / TASK / name
    if name == "ModernBERT":
        print(pd.concat([pd.read_csv(f).assign(fold=f.stem[-1]) for f in sorted(folder.glob("loss_fold*.csv"))])
              .pivot(index="epoch", columns="fold", values="loss").round(4))
    else:
        p = pd.concat([pd.read_csv(f) for f in sorted(folder.glob("penalty_fold*.csv"))])
        print(name, "chosen penalty per fold:", p[p.chosen].set_index("fold").penalty.to_dict())'''),
    ] + ([code('''p = pd.concat([pd.read_csv(f) for f in sorted((C.PREDICTIONS / TASK / "Mistral-24B").glob("penalty_fold*.csv"))])
if "layer" in p:
    print("Mistral-24B, layer chosen on the inner folds:", p[p.chosen].set_index("fold").layer.to_dict())
    display(p.pivot_table(index=["layer", "penalty"], columns="fold", values="inner score").round(3))''')] if task == "regression" else []),
        f"0{number}_{task}.ipynb")

# ------------------------------------------------------------------------------------------------ 8. evaluation
notebook([
    md("""# 8. Evaluation

Per outlet, from the saved article outputs. The two approaches in the same two spaces:

| | levels | score |
|---|---|---|
| classifier | majority level | expected score (probabilities × mean training score of each level) |
| regressor | NewsGuard bounds · training quotas · article vote | mean score · score remapped to training quantiles |
| no text | most frequent level | mean training score |

95% intervals: bootstrap over outlets (fixed seed). Classifier vs regressor: paired, on the same outlets."""),
    code('''MODELS = "TF-IDF,Qwen3-0.6B,Qwen3-8B,Mistral-24B,ModernBERT-frozen,ModernBERT,LLM-zero-shot"
B = 2000'''),
    code(SETUP + '''

import metrics as ME
import models as MO

art, outlets = MO.load()'''),
    code('''VIEWS = {}                                         # (model, approach, view) -> (space, true, predicted)
for name in MODELS.split(","):
    pa = MO.predictions("classification", name)
    if pa is not None:
        T = ME.outlets_classifier(pa, outlets)
        VIEWS.update({(name, "classifier", v): x for v, x in ME.classifier_views(T, outlets).items()})
    pa = MO.predictions("regression", name)
    if pa is not None:
        T = ME.outlets_regressor(pa, outlets)
        VIEWS.update({(name, "regressor", v): x for v, x in ME.regressor_views(T, pa, art).items()})
VIEWS.update({("no text", "baseline", v): x for v, x in ME.baseline_views(outlets).items()})
rows = [{"model": m, "approach": a, "view": v, "space": s, **ME.METRICS[s](y, p)} for (m, a, v), (s, y, p) in VIEWS.items()]
all_metrics = pd.DataFrame(rows); all_metrics.to_csv(C.OUT / "all_metrics.csv", index=False)
print(f"{len(all_metrics)} views; models: {sorted({m for m, _, _ in VIEWS})}")'''),
    code('''all_metrics[all_metrics.space == "levels"].dropna(axis=1, how="all").set_index(["model", "approach", "view"]).round(3)'''),
    code('''all_metrics[all_metrics.space == "score"].dropna(axis=1, how="all").set_index(["model", "approach", "view"]).round(3)'''),
    md("## Intervals"),
    code('''KEYS = {"levels": ["F1 macro", "tolerant (±1 level)", "quadratic kappa", "Spearman", "reliable: accuracy"],
        "score": ["MAE", "Spearman", "within 10 points", "within 20 points", "reliable: accuracy"]}
rows = []
for (m, a, v), (s, y, p) in VIEWS.items():
    ci, value = ME.bootstrap(y, p, s, KEYS[s], B=B), ME.METRICS[s](y, p)
    rows += [{"model": m, "approach": a, "view": v, "space": s, "metric": c, "value": value[c], "low": ci[c][0],
              "high": ci[c][1]} for c in KEYS[s]]
intervals = pd.DataFrame(rows); intervals.to_csv(C.OUT / "intervals.csv", index=False)
print(len(intervals), "intervals")'''),
    md("## Classifier vs regressor (regressor − classifier, same outlets)"),
    code('''PAIRS = {"levels": ("majority level", ["levels: NewsGuard bounds", "levels: training quotas", "levels: article vote"]),
         "score": ("expected score", ["mean score", "remapped score"])}
rows = []
for name in MODELS.split(","):
    for space, (cls_view, reg_views) in PAIRS.items():
        if (name, "classifier", cls_view) not in VIEWS or (name, "regressor", reg_views[0]) not in VIEWS:
            continue
        for reg_view in reg_views:
            for key in KEYS[space]:
                d, (lo, hi) = ME.bootstrap_difference(VIEWS[(name, "regressor", reg_view)], VIEWS[(name, "classifier", cls_view)], key, B=B)
                rows.append({"model": name, "space": space, "regressor view": reg_view, "metric": key,
                             "difference": d, "low": lo, "high": hi, "not chance": not (lo <= 0 <= hi)})
pairs = pd.DataFrame(rows); pairs.to_csv(C.OUT / "classifier_vs_regressor.csv", index=False)
pairs.round(3)'''),
    md("## Probability metrics of the classifiers"),
    code('''pd.DataFrame({name: ME.probability_metrics(ME.outlets_classifier(MO.predictions("classification", name), outlets))
              for name in MODELS.split(",") if MO.predictions("classification", name) is not None}).T.round(3)'''),
], "08_evaluation.ipynb")

# ------------------------------------------------------------------------------------------------ 9. results
notebook([
    md("""# 9. Results at a glance

226 anonymous outlets, one split by score, 5 folds; every number is per outlet with its 95% interval (bootstrap over
outlets). Darker = better (for MAE and errors, lighter = better)."""),
    code('''import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C

pd.set_option("display.width", 220)
all_metrics = pd.read_csv(C.OUT / "all_metrics.csv")
intervals = pd.read_csv(C.OUT / "intervals.csv")
pairs = pd.read_csv(C.OUT / "classifier_vs_regressor.csv")


def table(space, metrics, lower_is_better=()):
    """Model × view, coloured column by column."""
    d = all_metrics[all_metrics.space == space].set_index(["model", "approach", "view"])[metrics]
    st = d.style.format("{:.3f}")
    for c in metrics:
        st = st.background_gradient(cmap="Blues_r" if c in lower_is_better else "Blues", subset=[c])
    return st


def with_intervals(space):
    d = intervals[intervals.space == space]
    d = d.assign(text=[f"{v:.3f} [{a:.3f}; {b:.3f}]" if abs(v) < 2 else f"{v:.1f} [{a:.1f}; {b:.1f}]"
                       for v, a, b in zip(d.value, d.low, d.high)])
    return d.pivot_table(index=["model", "approach", "view"], columns="metric", values="text", aggfunc="first")'''),
    md("## Levels"),
    code('''table("levels", ["F1 macro", "tolerant (±1 level)", "quadratic kappa", "Spearman", "reliable: accuracy", "accuracy",
                 "mean level error"], lower_is_better=["mean level error"])'''),
    code('''with_intervals("levels")'''),
    md("## Score"),
    code('''table("score", ["MAE", "Spearman", "within 10 points", "within 20 points", "reliable: accuracy", "R²", "Lin's CCC"],
      lower_is_better=["MAE"])'''),
    code('''with_intervals("score")'''),
    md("## Classifier or regressor? (regressor − classifier; ✓ = interval without 0; for MAE negative = regressor better)"),
    code('''p = pairs.assign(text=[f"{d:+.3f} [{a:+.3f}; {b:+.3f}]{' ✓' if n else ''}" for d, a, b, n in
                       zip(pairs.difference, pairs.low, pairs.high, pairs["not chance"])])
p.pivot_table(index=["space", "metric", "regressor view"], columns="model", values="text", aggfunc="first")'''),
    md("## In one figure"),
    code('''ROWS = [("levels", ["F1 macro", "tolerant (±1 level)"]), ("score", ["MAE", "Spearman"])]
COLOUR = {"classifier": "#2a78d6", "regressor": "#eb6834", "baseline": "#8a8983"}
n = [intervals[intervals.space == s].groupby(["model", "view"]).ngroups for s, _ in ROWS]
fig, axes = plt.subplots(2, 2, figsize=(13, 0.32 * sum(n) + 2), gridspec_kw={"height_ratios": n})
for r, (space, metrics) in enumerate(ROWS):
    for c, metric in enumerate(metrics):
        ax, d = axes[r, c], intervals[(intervals.space == space) & (intervals.metric == metric)].reset_index(drop=True)
        y = np.arange(len(d))
        ax.errorbar(d.value, y, xerr=[d.value - d.low, d.high - d.value], fmt="none", ecolor="#b5b3ab", lw=1.5, capsize=2)
        ax.scatter(d.value, y, s=40, c=[COLOUR[a] for a in d.approach], zorder=3)
        ax.set_yticks(y, [f"{m} · {v}" for m, v in zip(d.model, d.view)] if c == 0 else [""] * len(y), fontsize=8)
        ax.invert_yaxis(); ax.set_title(f"{space}: {metric}", fontsize=10, loc="left", fontweight="bold")
        ax.grid(axis="x", color="#e1e0d9"); ax.spines[["top", "right"]].set_visible(False)
for a, col in COLOUR.items():
    axes[0, 0].scatter([], [], c=col, label=a)
fig.legend(loc="upper center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 1.03))
plt.tight_layout(); plt.savefig(C.OUT / "results.png", dpi=150, bbox_inches="tight"); plt.show()'''),
    md("## In short"),
    code('''def best(space, metric, lower=False):
    d = all_metrics[(all_metrics.space == space) & (all_metrics.approach != "baseline")]
    r = d.loc[d[metric].idxmin() if lower else d[metric].idxmax()]
    base = all_metrics[(all_metrics.space == space) & (all_metrics.approach == "baseline")][metric].iloc[0]
    return f"- {space}, {metric}: {r.model} ({r.approach}, {r.view}) = {r[metric]:.3f}; without text {base:.3f}"


print("\\n".join([best("levels", "F1 macro"), best("levels", "tolerant (±1 level)"), best("levels", "Spearman"),
                 best("score", "MAE", lower=True), best("score", "Spearman"), best("score", "within 10 points")]))
print(f"classifier/regressor differences that are not chance: {pairs['not chance'].sum()} of {len(pairs)}")'''),
], "09_results.ipynb")

# ------------------------------------------------------------------------------------------------ 10. more strategies on the frozen embeddings
notebook([
    md("""# 10. More strategies on the frozen embeddings (added 6/11)

**Question.** Starting from the same frozen vectors (Qwen3-Embedding-8B, Mistral-Small-24B), can another regressor or
another way of training predict the NewsGuard score better than the ridge of step 7? TF-IDF stays as it is (step 7) and
is the reference; ModernBERT is not touched.

**Fixed before the results** (details in `boost.py`):
- same outlets, same 5 outer folds, same 3 inner folds and inner criterion (Spearman per outlet) as step 7;
- representations: Qwen3-8B, Mistral-24B layer 27 (step 7), layer 40, Qwen ⊕ Mistral, Mistral 27 ⊕ 40;
- methods: ridge (step 7), ridge with every outlet counting the same, with rare scores counting more (LDS), on the
  score quantile; ridge, mixup and RBF kernel ridge on the outlet (mean vector and random bags of articles); RBF kernel
  ridge and a small neural network on the articles; attention over the articles of an outlet (multiple-instance);
  then the mean of Qwen and Mistral and «auto» (the method with the best inner score, fold by fold);
- every setting chosen on the inner folds only; the stretched score uses the training scores only; every outlet is
  predicted from all its articles and from k random articles (20 draws, the same for all, TF-IDF included);
- paired bootstrap over outlets (1,000, seed 7) against TF-IDF and against the ridge of step 7.

**Honest reading.** Many rows are compared: the best row of a table is optimistic. The numbers to quote are those of
«auto», which choose the method without looking at the test outlets.

Run on the server: `run_boost.sh` (one process per representation and method, with a time limit). This notebook only
reads the saved predictions."""),
    code(SETUP + '''
import matplotlib.pyplot as plt

import boost as BO
import boost_eval as BE

art, outlets, rows = BO.load()'''),
    md("## What has been computed"),
    code('''done = BO.collect().groupby(["embedding", "method"]).domain.nunique().unstack()
print("outlets predicted (226 = all 5 folds):"); display(done.reindex(columns=BO.METHODS))
err = BO.OUT / "errors.txt"
print(open(err).read()[-3000:] if err.exists() else "no errors")'''),
    md("## Settings chosen on the inner folds (best inner Spearman, mean over the 5 outer folds)"),
    code('''inner = BE.inner_choices()
inner.pivot_table(index="method", columns="embedding", values="inner Spearman").reindex(BO.METHODS).round(3)'''),
    code('''inner.sort_values(["embedding", "method", "fold"])[["embedding", "method", "fold", "inner Spearman", "chosen"]]'''),
    md("## Results"),
    code('''S = BE.sources(outlets, art, rows)
R = BE.evaluate(S, outlets)
R.to_csv(BO.OUT / "results.csv", index=False)
print(S.source.nunique(), "sources")'''),
    code('''def table(k="all", score="stretched"):
    """✓ = significantly better than TF-IDF; ▲ = significantly better than the ridge of step 7 (same representation;
    Mistral-24B for the averages and auto)."""
    d = R[(R.k == k) & (R.score == score)].copy()
    d["text"] = [f"{v:.3f}" if m in ("Spearman", "Kendall") else f"{v:.1f}" for v, m in zip(d.value, d.measure)]
    d["text"] += np.where(d.get("beats TF-IDF", False) == True, " ✓", "") + np.where(d.get("beats ridge", False) == True, " ▲", "")
    t = d.pivot_table(index="source", columns="measure", values="text", aggfunc="first")[BE.MEASURES]
    order = d[d.measure == "Spearman"].set_index("source").value.sort_values(ascending=False).index
    return t.reindex(order)'''),
    md("### All articles, stretched score"),
    code('''table("all", "stretched")'''),
    md("### All articles, predicted score (not stretched)"),
    code('''table("all", "normal")'''),
    md("### 5 articles per outlet, stretched score"),
    code('''table("5", "stretched")'''),
    md("### 1 article per outlet, stretched score"),
    code('''table("1", "stretched")'''),
    md("## Every source with all articles (stretched)"),
    code('''d = R[(R.k == "all") & (R.score == "stretched")]
fig, axes = plt.subplots(1, 2, figsize=(14, 0.22 * d.source.nunique() + 1.5), sharey=True)
order = d[d.measure == "Spearman"].set_index("source").value.sort_values().index
for ax, m in zip(axes, ["Spearman", "MAE"]):
    x = d[d.measure == m].set_index("source").reindex(order)
    colour = np.where(x["beats TF-IDF"] == True, "#1d4f91", np.where(x.index == "TF-IDF", "#eb6834", "#8a8983"))
    ax.scatter(x.value, range(len(x)), c=colour, s=25)
    tf = x.loc["TF-IDF", "value"]; ax.axvline(tf, color="#eb6834", lw=1, ls="--")
    ax.set_title(f"{m} (blue: better than TF-IDF, significant)", loc="left", fontsize=10, fontweight="bold")
    ax.grid(axis="x", color="#e1e0d9")
axes[0].set_yticks(range(len(order)), order, fontsize=7)
plt.tight_layout(); plt.savefig(BO.OUT / "all_sources.png", dpi=150, bbox_inches="tight"); plt.show()'''),
    md("## Curves: TF-IDF, the ridge of step 7, auto and the three methods with the best inner score"),
    code('''top = inner.groupby(["embedding", "method"])["inner Spearman"].mean().sort_values(ascending=False).head(3)
show = ["TF-IDF", "Qwen3-8B · ridge", "Mistral-24B · ridge", "auto · all"] + [f"{e} · {m}" for e, m in top.index]
X = [1, 2, 3, 5, 10, 20, 50, 160]
fig, axes = plt.subplots(1, 4, figsize=(19, 5))
for ax, m in zip(axes, BE.MEASURES):
    for s in show:
        d = R[(R.source == s) & (R.score == "stretched") & (R.measure == m)].set_index("k").reindex([str(k) for k in BO.K])
        if d.value.isna().all():
            continue
        ax.plot(X, d.value, "o-", ms=3, lw=1.6, label=s)
        win = d["beats TF-IDF"].fillna(False).to_numpy(bool)
        ax.scatter(np.array(X)[win], d.value.to_numpy()[win], s=70, facecolor="none", edgecolor="k", zorder=4)
    ax.set_xscale("log"); ax.set_xticks(X, [str(k) for k in BO.K]); ax.minorticks_off()
    ax.set_title(f"{m} (stretched)", loc="left", fontsize=11, fontweight="bold"); ax.set_xlabel("articles per outlet")
    ax.grid(color="#e1e0d9")
axes[0].legend(fontsize=8, frameon=False)
plt.tight_layout(); plt.savefig(BO.OUT / "curves.png", dpi=150, bbox_inches="tight"); plt.show()'''),
    md("## In short"),
    code('''for k in ["all", "5", "1"]:
    for score in ["stretched", "normal"]:
        d = R[(R.k == k) & (R.score == score)]
        line = []
        for s in ["TF-IDF", "Mistral-24B · ridge", "auto · Mistral-24B", "auto · all"]:
            x = d[d.source == s].set_index("measure").value
            if len(x):
                line.append(f"{s}: ρ {x['Spearman']:.3f}, MAE {x['MAE']:.1f}")
        print(f"k={k:>3}, {score:9}  " + " | ".join(line))
print()
for name in ["TF-IDF", "ridge"]:
    col = f"beats {name}"
    n = R[(R.k == "all") & (R[col] == True)].groupby(["score", "measure"]).size()
    print(f"sources significantly better than {name} with all articles:"); print(n.to_string(), "\\n")'''),
], "10_boost.ipynb")

# ------------------------------------------------------------------------------------------------ 11. meta-articles
notebook([
    md("""# 11. Meta-articles (added 8/11)

**Question.** If every training example is a *meta-article* (the leads of many articles of ONE outlet in one text) and
every outlet has the same number of them, do the main models (TF-IDF, Qwen3-8B, Mistral-24B, ModernBERT) predict the
NewsGuard score better than when they read single articles?

**Fixed before the results** (details in `meta.py`): a meta-article = leads (first 120 words) of articles of the outlet in
random order up to 2,400 words; 10 per outlet, built from the outlet's own articles only, the same way for training and
test outlets. Same outer folds, inner folds and inner criterion as before. Frozen models: ridge and the small neural
network of step 10. ModernBERT: fresh meta-articles every epoch (6 per outlet), mean pooling, Huber loss, lr 3e-5,
at most 10 epochs, epoch chosen on 20% of the training outlets kept apart. Outlet score = mean over its 10 meta-articles.

**Compared with** the same model on whole articles (steps 7 and 10), all articles, on the same 226 outlets; paired
bootstrap over outlets (1,000, seed 7). Note: meta-articles read only the leads (about 2,400 words per meta-article,
24,000 per outlet), single articles are read in full."""),
    code(SETUP + '''
import matplotlib.pyplot as plt

import boost as BO
import boost_eval as BE
import meta as ME

art, outlets, rows = BO.load()
M, mrows = ME.load_meta()
print(f"{len(M):,} meta-articles; articles per meta-article: median {M.articles.median():.0f}; words: median {M.words.median():.0f}")
done = {m: len(list((ME.PRED / m).glob("fold*.csv.gz"))) for m in ME.MODELS}
print("folds saved:", done)
err = ME.OUT / "errors.txt"
print(open(err).read()[-3000:] if err.exists() else "no errors")'''),
    md("## Meta-articles against single articles (all articles / all 10 meta-articles)"),
    code('''idx = np.vstack([np.arange(len(outlets))[None, :], np.random.default_rng(7).integers(0, len(outlets), (BE.B, len(outlets)))])
V = {}
for name in [m for m in ME.MODELS if done[m] == 5]:
    V[(name, "meta")] = BE._one(ME.meta_matrix(name, outlets, "all"), name, "all", outlets, idx)[2]
    V[(name, "articles")] = BE._one(ME.article_matrix(name, outlets, art, rows), name, "all", outlets, idx)[2]
rows_out = []
for (name, how), res in V.items():
    for (score, mes), v in res.items():
        r = {"model": name, "input": how, "score": score, "measure": mes, "value": v[0]}
        other = V.get((name, "articles"))
        if how == "meta" and other is not None:
            d = v - other[(score, mes)]; lo, hi = np.percentile(d[1:], [2.5, 97.5])
            r.update({"meta − articles": d[0], "low": lo, "high": hi,
                      "better": bool(hi < 0) if mes in BE.LOWER else bool(lo > 0), "worse": bool(lo > 0) if mes in BE.LOWER else bool(hi < 0)})
        tf = V.get(("TF-IDF", "articles"))
        if tf is not None and (name, how) != ("TF-IDF", "articles"):
            d = v - tf[(score, mes)]; lo, hi = np.percentile(d[1:], [2.5, 97.5])
            r["beats TF-IDF (articles)"] = bool(hi < 0) if mes in BE.LOWER else bool(lo > 0)
        rows_out.append(r)
T = pd.DataFrame(rows_out); T.to_csv(ME.OUT / "results.csv", index=False)'''),
    code('''def table(score):
    """✓ = meta-articles significantly better than the same model on articles, ✗ = significantly worse."""
    d = T[T.score == score].copy()
    d["text"] = [f"{v:.3f}" if m in ("Spearman", "Kendall") else f"{v:.1f}" for v, m in zip(d.value, d.measure)]
    d["text"] += np.where(d.get("better", False) == True, " ✓", "") + np.where(d.get("worse", False) == True, " ✗", "")
    return d.pivot_table(index=["model", "input"], columns="measure", values="text", aggfunc="first")[BE.MEASURES]


table("stretched")'''),
    code('''table("normal")'''),
    code('''T[(T.input == "meta") & T["meta − articles"].notna()].round(3)[["model", "score", "measure", "meta − articles", "low", "high", "better", "worse"]]'''),
    md("## How many meta-articles are needed (stretched score; 1 meta-article ≈ 20 leads)"),
    code('''rows_k = []
for name in [m for m in ME.MODELS if done[m] == 5]:
    for k in ME.K_META:
        res = BE._one(ME.meta_matrix(name, outlets, k), name, str(k), outlets, idx[:1])[2]
        rows_k.append({"model": name, "meta-articles": str(k), **{m: res[("stretched", m)][0] for m in BE.MEASURES}})
pd.DataFrame(rows_k).pivot_table(index="model", columns="meta-articles", values="Spearman")[[str(k) for k in ME.K_META]].round(3)'''),
    md("## ModernBERT: Spearman on the outlets kept apart, epoch by epoch"),
    code('''curves = [pd.read_csv(f) for f in sorted((ME.PRED / "ModernBERT").glob("curve_fold*.csv"))]
if curves:
    C_ = pd.concat(curves)
    fig, ax = plt.subplots(figsize=(8, 4))
    for f, d in C_.groupby("fold"):
        ax.plot(d.epoch, d["validation Spearman"], "o-", label=f"fold {f}")
    ax.set_xlabel("epoch"); ax.set_ylabel("Spearman (outlets kept apart)"); ax.legend(fontsize=8); ax.grid(color="#e1e0d9")
    plt.show()
    display(C_.pivot_table(index="epoch", columns="fold", values="validation Spearman").round(3))'''),
    md("## Settings chosen on the inner folds"),
    code('''for m in ME.MODELS[:-1]:
    for f in sorted((ME.PRED / m).glob("inner_fold*.csv")):
        d = pd.read_csv(f); print(m, f.stem, d.loc[d.chosen].drop(columns=["chosen"]).to_dict("records"))'''),
    md("## In short"),
    code('''for score in ["stretched", "normal"]:
    d = T[(T.score == score) & (T.measure.isin(["Spearman", "MAE"]))].pivot_table(index="model", columns=["measure", "input"], values="value")
    print(score); print(d.round(3).to_string(), "\\n")
s = T[(T.input == "meta") & T["meta − articles"].notna()]
print("meta better than articles (significant):", s.better.sum(), "| worse:", s.worse.sum(), "| of", len(s))'''),
], "11_meta.ipynb")


# ------------------------------------------------------------------------------------------------ 12. effect of the anonymization
notebook([
    md("""# 12. Does the stronger anonymization change the results?

The pipeline was first run with an anonymization made of six rules (outputs kept in `rules_only/`). Here the
regressors of step 7 on the GLiNER text are compared with the same regressors on the rules text: same outlets, folds,
settings and draws of k articles; paired bootstrap over outlets (1,000, seed 7)."""),
    code(SETUP + '''
import boost as BO
import boost_eval as BE

art, outlets, rows = BO.load()
NEW = C.PREDICTIONS / "regression"
OLD = C.OUT / "rules_only" / "predictions" / "regression"
MODELS = ["TF-IDF", "Qwen3-8B", "Mistral-24B", "ModernBERT"]
done = [m for m in MODELS if len(list((NEW / m).glob("fold*.csv.gz"))) == 5 and len(list((OLD / m).glob("fold*.csv.gz"))) == 5]
print("compared:", done)'''),
    code('''def matrix(folder, name, k):
    p = pd.concat([pd.read_csv(f) for f in sorted((folder / name).glob("fold*.csv.gz"))]).set_index("article_id").prediction
    p = p.reindex(art.article_id).to_numpy()
    draws = [d for f in range(1, 6) for d in BO.test_draws(outlets, rows, f) if d[1] == str(k)]
    t = pd.DataFrame([(d, j, p[b].mean()) for d, _, j, b in draws], columns=["domain", "draw", "prediction"])
    return t.pivot_table(index="draw", columns="domain", values="prediction").reindex(columns=outlets.index).to_numpy()


idx = np.vstack([np.arange(len(outlets))[None, :], np.random.default_rng(7).integers(0, len(outlets), (BE.B, len(outlets)))])
out = []
for m in done:
    for k in ["1", "5", "all"]:
        a = BE._one(matrix(OLD, m, k), m, k, outlets, idx)[2]
        b = BE._one(matrix(NEW, m, k), m, k, outlets, idx)[2]
        for (score, mes), v in b.items():
            d = v - a[(score, mes)]; lo, hi = np.percentile(d[1:], [2.5, 97.5])
            out.append({"model": m, "k": k, "score": score, "measure": mes, "rules": a[(score, mes)][0], "GLiNER": v[0],
                        "difference": d[0], "low": lo, "high": hi,
                        "better": bool(hi < 0) if mes in BE.LOWER else bool(lo > 0), "worse": bool(lo > 0) if mes in BE.LOWER else bool(hi < 0)})
T = pd.DataFrame(out); T.to_csv(C.OUT / "anonymization_effect.csv", index=False)'''),
    code('''def table(k="all", score="stretched"):
    d = T[(T.k == k) & (T.score == score)].copy()
    f = lambda v, m: f"{v:.3f}" if m in ("Spearman", "Kendall") else f"{v:.1f}"
    d["text"] = [f"{f(a, m)} → {f(b, m)}" + (" ✓" if g else " ✗" if w else "") for a, b, m, g, w in
                 zip(d["rules"], d["GLiNER"], d.measure, d.better, d.worse)]
    return d.pivot_table(index="model", columns="measure", values="text", aggfunc="first")[BE.MEASURES].reindex(done)


table("all", "stretched")'''),
    code('''table("all", "normal")'''),
    code('''table("5", "stretched")'''),
    code('''table("1", "stretched")'''),
], "12_anonymization_effect.ipynb")

# ------------------------------------------------------------------------------------------------ 13. zero-shot (GPU)
notebook([
    md("""# 13. Asking a language model directly (zero-shot, GPU)

The baseline for "just ask the model": Mistral-Small-24B **Instruct** (the instruct version of the frozen model of step
7, 4 bit) reads each anonymous article with a description of NewsGuard's nine criteria and answers with the score
(0–100) of the outlet that published it. Nothing is trained; greedy decoding; the outlet score is the mean over its
articles, as for every model (prompt and parsing in `zeroshot.py`). Outputs in `predictions/regression/LLM-zero-shot/`,
so steps 8, 9 and 15 include it like the models of step 7."""),
    code('''LIMIT = 0                     # > 0: only the first LIMIT articles, to test the prompt (nothing is saved)
GPU_GB = 20'''),
    code(SETUP + '''

import models as MO
import zeroshot as ZS

art, outlets = MO.load()
print(ZS.SYSTEM, "\\n\\n" + ZS.USER.format(text="<article>"))'''),
    code('''if LIMIT or not ZS.ANSWERS.exists():                   # the GPU only to ask the model
    MO.wait_for_gpu(GPU_GB, LOG)
res = ZS.run(art, LOG, limit=LIMIT or None)
print(f"{len(res):,} answers; without a number (given the mean training score): {(~res.number).sum()}")
res.answer.value_counts().head(15)'''),
    code('''res.prediction.describe().round(1).to_frame("predicted score per article").T'''),
], "13_zero_shot.ipynb")

# ------------------------------------------------------------------------------------------------ 14. leakage ladder
notebook([
    md("""# 14. How much each protection matters (the leakage ladder)

The ridge models of step 7 (TF-IDF, Qwen3-Embedding-8B, Mistral-Small-24B) under weaker protocols, always tested on
the **same** 25,524 articles of the 226 outlets of the paper, in the same folds:

| rung | training outlets and articles | text | compared with |
|---|---|---|---|
| article split | the 226 outlets, folds of articles (an outlet is on both sides) | anonymous | L4 |
| sisters | the 226 + always the sisters (outlets of the same owner), all their articles, copies included | original | L2 |
| L2 | the 226 (one outlet per ownership group) | original | L4 |
| L3 | the 226 | + links, e-mails, the outlet's own name | L4 |
| L4 | the 226 | + GLiNER (the paper, step 7) | |

The sisters are put in training on purpose, in every fold: every paper outlet of their group is tested with a sister in
training. Being a sister is only a hint that the texts are similar, so the similarity of test and training articles is
measured too (TF-IDF cosine, near copies), with how much the NewsGuard score changes inside an ownership group. The
sisters come back from the step-2 cache with the same functions and constants (checked against the paper's articles);
details in `ladder.py`. Order of the work: the stages, TF-IDF on every rung, the frozen models on the article split
(vectors of step 5), then the new vectors (rules text: 226 outlets; original text: the paper's and the sisters'
articles) on the GPU and the frozen models on the other rungs."""),
    code('''N_JOBS = 16
GPU_GB = 19
QWEN_BUDGET = 16384
MISTRAL_BUDGET = 8192'''),
    code(SETUP + '''

import ladder as LA
import paper as PA

A, by_step = LA.stages(N_JOBS, LOG)
sis, with_sister = LA.sisters(A)
sis_d, with_sister_d = LA.sisters_deduplicated(A)
print(f"paper: {A[A.s2].domain.nunique()} outlets, {A.s2.sum():,} articles | sisters: {len(sis)} outlets, "
      f"{A.domain.isin(sis).sum():,} articles | paper outlets with a sister: {len(with_sister)}")
print(f"sisters after deduplication: {len(sis_d)} outlets, {(A.domain.isin(sis_d) & A.s1).sum():,} articles | "
      f"paper outlets with one: {len(with_sister_d)}")
by_step["last step"].value_counts()'''),
    md("## TF-IDF on every rung, the frozen models on the article split"),
    code('''for rung in LA.RUNGS:
    LA.run(rung, A, ["TF-IDF"], N_JOBS, LOG)
LA.run("article split", A, ["Qwen3-8B", "Mistral-24B"], N_JOBS, LOG)'''),
    md("## New frozen vectors (GPU) and the frozen models on the other rungs"),
    code('''LA.embed("rules", A, LOG, GPU_GB, QWEN_BUDGET, MISTRAL_BUDGET)
LA.run("L3", A, ["Qwen3-8B", "Mistral-24B"], N_JOBS, LOG)
LA.embed("original", A, LOG, GPU_GB, QWEN_BUDGET, MISTRAL_BUDGET)
for rung in ["sisters", "sisters, deduplicated", "L2"]:
    LA.run(rung, A, ["Qwen3-8B", "Mistral-24B"], N_JOBS, LOG)'''),
    md("## Results (the same outlets and test articles for every rung)"),
    code('''art, outlets, rows = PA.load()
L = PA.ladder_results(art, outlets)
L.to_csv(C.OUT / "paper_ladder.csv", index=False)
L.assign(text=[f"{v:.3f}" if m == "Spearman" else f"{v:.1f}" for v, m in zip(L.value, L.measure)]) \\
    .pivot_table(index=["outlets", "rung"], columns=["measure", "model"], values="text", aggfunc="first")'''),
    code('''L[L.p.notna() & (L.measure == "MAE")][["outlets", "n", "rung", "model", "diff", "dlo", "dhi", "p"]].round(3)'''),
    md("""## Similarity of test and training articles, and the NewsGuard score inside an ownership group

For every test article, the highest TF-IDF cosine with a training article without the sisters and with them, and
whether a sister has a near copy of it; then, per outlet, whether the drop of the error follows the similarity."""),
    code('''LA.similarity(A, N_JOBS, LOG)
T, R = PA.sister_similarity(art, outlets)
T.to_csv(C.OUT / "paper_sisters_similarity.csv", index=False)
R.to_csv(C.OUT / "paper_sisters_gain.csv", index=False)
display(T.round(3)); display(R.round(3))'''),
    code('''G = PA.owner_scores()
G.to_csv(C.OUT / "paper_owner_scores.csv", index=False)
G.round(1)'''),
], "14_leakage_ladder.ipynb")

# ------------------------------------------------------------------------------------------------ 15. the numbers of the paper
notebook([
    md("""# 15. The numbers of the paper

From the saved predictions only (`paper.py`): the main table (B = 10,000), the share within t points for every t from
0 to 50 and the curves by number of articles (B = 2,000) for every regressor and three baselines without a model of the
text; paired comparisons with Holm correction (main table and curves against TF-IDF; the claims of the text in one
family); then the robustness analyses: political
orientation (gap at equal score, the gap the compression alone would produce, calibration by group, partial Spearman),
which outlets to examine first (precision and recall from the lowest prediction), who is left out
by the cleaning, and the leakage ladder of step 14."""),
    code(SETUP + '''

import paper as PA

art, outlets, rows = PA.load()
models = PA.available()
print("models:", models)'''),
    md("## Main table"),
    code('''T, V_main = PA.main_table(art, outlets, rows, models=models)
T.to_csv(C.OUT / "paper_main_table.csv", index=False)
T.assign(text=[f"{v:.3f} [{a:.3f}; {b:.3f}]" if m in ("Spearman", "Kendall") else f"{v:.1f} [{a:.1f}; {b:.1f}]"
               for v, a, b, m in zip(T.value, T.low, T.high, T.measure)]) \\
 .pivot_table(index="model", columns="measure", values="text", aggfunc="first")[PA.MEASURES]'''),
    code('''T[T.p.notna()][["model", "measure", "diff", "dlo", "dhi", "p", "p_holm", "sig"]].round(4)'''),
    md("## Within t points, for every t from 0 to 50 (per article and per outlet)"),
    code('''W = PA.tolerance_curve(art, outlets, rows, models=models)
W.to_csv(C.OUT / "paper_tolerance.csv", index=False)
W[W.tolerance.isin([5, 10, 20, 30])].pivot_table(index=["unit", "model"], columns="tolerance", values="share").round(1)'''),
    md("## More measures, for the appendix: R², RMSE, AUC of reliable (score ≥ 60) against the others"),
    code('''M = PA.more_measures(art, outlets, rows, models=models)
M.to_csv(C.OUT / "paper_more_measures.csv", index=False)
print(f"reliable outlets (score >= {PA.ME.RELIABLE}): {(outlets.score >= PA.ME.RELIABLE).mean():.1%}")
M.assign(text=[f"{v:.3f} [{a:.3f}; {b:.3f}]" if m != "RMSE" else f"{v:.1f} [{a:.1f}; {b:.1f}]"
               for v, a, b, m in zip(M.value, M.low, M.high, M.measure)]) \\
 .pivot_table(index="model", columns="measure", values="text", aggfunc="first")'''),
    md("## Curves by number of articles"),
    code('''Cv, V_curves = PA.curves(art, outlets, rows, models=models)
Cv.to_csv(C.OUT / "paper_curves.csv", index=False)
Cv.pivot_table(index="model", columns=["measure", "k"], values="value").round(3)[[("Spearman", k) for k in PA.K] + [("MAE", k) for k in PA.K]]'''),
    code('''Cv[Cv.p.notna()].pivot_table(index="model", columns=["measure", "k"], values="beats_tfidf", aggfunc="first")'''),
    md("## The claims of the text (one Holm family)"),
    code('''Cl = PA.claims(V_main, V_curves, models)
Cl.to_csv(C.OUT / "paper_claims.csv", index=False)
Cl.round(4)'''),
    md("## Where the models err: levels and political orientation"),
    code('''E = PA.errors(art, outlets, rows, models=models)
E.to_csv(C.OUT / "paper_errors.csv", index=False)
E[E.quantity.isin(["signed error", "signed error at equal score", "Spearman inside the group"])] \\
 .pivot_table(index="model", columns=["quantity", "group"], values="value").round(2)'''),
    code('''E[E.group == "all"].pivot_table(index="model", columns="quantity", values="value")'''),
    md("## Per article and per outlet"),
    code('''AO = PA.article_vs_outlet(art, outlets, rows, models=models)
AO.to_csv(C.OUT / "paper_article_vs_outlet.csv", index=False)
AO.set_index(["model", "unit"]).round(3)'''),
    md("## Political orientation"),
    code('''O = PA.orientation(art, outlets, rows, models=models)
O.to_csv(C.OUT / "paper_orientation.csv", index=False)
O.assign(text=[f"{v:+.1f} [{a:+.1f}; {b:+.1f}]" for v, a, b in zip(O.value, O.low, O.high)]) \\
 .pivot_table(index="model", columns="quantity", values="text", aggfunc="first")'''),
    md("## Which outlets to examine first"),
    code('''Tr = PA.triage(art, outlets, rows, models=models)
Tr.to_csv(C.OUT / "paper_triage.csv", index=False)
Tr[Tr.share.isin([10, 20, 30])].pivot_table(index="model", columns=["bound", "measure", "share"], values="value").round(3)'''),
    md("## Who is left out by the cleaning"),
    code('''f = C.OUT / "ladder" / "outlets_by_step.csv"
if f.exists():
    S, tests = PA.selection(pd.read_csv(f, index_col="domain"))
    S.to_csv(C.OUT / "paper_selection.csv", index=False)
    display(S.round(1)); print(tests)
else:
    print("run step 14 first")'''),
    md("## The leakage ladder (step 14)"),
    code('''f = C.OUT / "paper_ladder.csv"
if f.exists():
    L = pd.read_csv(f)
    display(L.pivot_table(index=["outlets", "rung"], columns=["measure", "model"], values="value").round(3))
    for name in ["paper_sisters_similarity", "paper_sisters_gain", "paper_owner_scores"]:
        display(pd.read_csv(C.OUT / f"{name}.csv").round(3))
else:
    print("run step 14 first")'''),
    md("## Other splits of the outlets (step 16)"),
    code('''f = C.OUT / "paper_splits.csv"
if f.exists():
    S = pd.read_csv(f)
    display(S.groupby("model")[["Spearman", "MAE", "Spearman - TF-IDF", "MAE - TF-IDF"]].agg(["mean", "std", "min", "max"]).round(3))
else:
    print("run step 16 first")'''),
], "15_paper_results.ipynb")

# ------------------------------------------------------------------------------------------------ 16. other splits
notebook([
    md("""# 16. Other splits of the outlets (CPU)

How much the results depend on the split: the ridge models of step 7 (TF-IDF, Qwen3-Embedding-8B, Mistral-Small-24B)
again with four more splits of the outlets, made with the procedure of step 4 (folds stratified on the exact score)
and the seeds 2–5; the paper's split is seed 1. Same articles, frozen vectors of step 5 and inner folds as in step 7;
only the predictions are saved (`splits/seed<s>/<model>/`). Details in `splits.py`."""),
    code('''SEEDS = "2,3,4,5"
N_JOBS = 16'''),
    code(SETUP + '''

import models as MO
import splits as SP

art, outlets = MO.load()
assert (MO.score_split(outlets.score, C.SPLIT_SEED) == outlets.fold).all(), "the procedure does not give the paper's split"
print("the procedure gives the paper's split with seed", C.SPLIT_SEED)'''),
    code('''for seed in map(int, SEEDS.split(",")):
    SP.run(seed, art, outlets, n_jobs=N_JOBS, logfile=LOG)'''),
    code('''S = SP.results(outlets)
S.to_csv(C.OUT / "paper_splits.csv", index=False)
display(S.round(3))
S.groupby("model")[["Spearman", "MAE", "Spearman - TF-IDF", "MAE - TF-IDF"]].agg(["mean", "std", "min", "max"]).round(3)'''),
], "16_other_splits.ipynb")

# ------------------------------------------------------------------------------------------------ 17. robustness checks
notebook([
    md("""# 17. Four checks asked by the reviews

1. **Recalibration**: the outlet scores re-mapped by a line fitted inside the training folds (inner folds, the setting
   of step 7); the MAE before and after, and the difference from TF-IDF.
2. **Another population**: the MAE per level re-weighted to the NewsGuard levels of the political outlets that could
   not be collected.
3. **Leftover names**: the comparison without the outlets whose NewsGuard brand name is still in their text.
4. **Name only** (GPU): the frozen vector of the domain name alone, then a ridge over the outlets with the same folds.

Details in `robustness.py`; the table of the paper is `paper_robustness.csv`."""),
    code("""N_JOBS = 16
GPU_GB = 19
B = 10_000
NAME_PROBE = True                 # False: only the three checks on the CPU"""),
    code(SETUP + """

import metrics as ME
import paper as PA
import robustness as RB

art, outlets, rows = PA.load()
y, n = outlets.score.to_numpy(), len(outlets)
idx = PA.resamples(n, B)
draws = PA.draw_index(outlets, rows)
raw = {m: PA.matrix(PA.article_vector(m, art), draws, "all", n)[0] for m in RB.MODELS + ["LLM-zero-shot"]}
med = PA.baselines(outlets)["no text (median)"]
out = []                                   # one row per check, model, version and measure


def add(check, model, version, measure, x, ref=None):
    r = {"check": check, "model": model, "version": version, "measure": measure, "value": x[0],
         "low": np.percentile(x[1:], 2.5), "high": np.percentile(x[1:], 97.5)}
    if ref is not None:
        r.update(PA.compare(x, ref, measure))
    out.append(r)"""),
    md("## 1. Recalibration inside the training folds"),
    code("""cal = {m: RB.recalibrated(m, art, outlets, LOG).to_numpy() for m in raw}
V = {(m, v): ME.resampled_measures(p, y, idx, ["MAE", "Spearman"]) for v, P in [("raw", raw), ("recalibrated", cal)]
     for m, p in P.items()}
add("recalibration", "no text (median)", "raw", "MAE", ME.resampled_measures(med, y, idx, ["MAE"])["MAE"])
for (m, v), res in V.items():
    for mes, x in res.items():
        add("recalibration", m, v, mes, x, V[("TF-IDF", v)][mes] if m != "TF-IDF" else None)
pd.DataFrame(out).query("check == 'recalibration'").round(3)"""),
    md("## 2. The MAE on another population of outlets"),
    code("""P2 = dict(raw, **{"no text (median)": med})
for pop, w in RB.level_weights(pd.read_csv(C.OUT / "paper_selection.csv")).items():
    R = {m: RB.reweighted_mae(p, outlets, w, idx[:2001]) for m, p in P2.items()}
    for m, x in R.items():
        add(f"MAE re-weighted: {pop}", m, "raw", "MAE", x, R["TF-IDF"] if m != "TF-IDF" else None)
pd.DataFrame(out)[lambda d: d.check.str.startswith("MAE re-weighted")].round(2)"""),
    md("## 3. Without the outlets whose brand name is left in the text"),
    code("""leaky = RB.outlets_with_brand(art)
ii = np.where(~outlets.index.isin(leaky))[0]
idx3 = ii[PA.resamples(len(ii), B)]
V3 = {m: ME.resampled_measures(p, y, idx3, ["MAE", "Spearman"]) for m, p in raw.items()}
for m, res in V3.items():
    for mes, x in res.items():
        add(f"without the {len(leaky)} outlets with their brand name", m, "raw", mes, x,
            V3["TF-IDF"][mes] if m != "TF-IDF" else None)
print(len(leaky), "outlets left out")
pd.DataFrame(out).to_csv(C.OUT / "paper_robustness.csv", index=False)      # saved now: the GPU may be busy
pd.DataFrame(out)[lambda d: d.check.str.startswith("without")].round(3)"""),
    md("## 4. Name only: the frozen vector of the domain name, no article (GPU)"),
    code("""if NAME_PROBE:
    for m, X in RB.name_vectors(outlets, LOG, GPU_GB).items():
        for mes, x in ME.resampled_measures(RB.name_only(X, outlets), y, idx, ["MAE", "Spearman"]).items():
            add("name only", m, "raw", mes, x)
    display(pd.DataFrame(out).query("check == 'name only'").round(3))"""),
    code("""R = pd.DataFrame(out)
R.to_csv(C.OUT / "paper_robustness.csv", index=False)
R.round(3)"""),
], "17_robustness.ipynb")

# ------------------------------------------------------------------------------------------------ 18. boilerplate
notebook([
    md("""# 18. Boilerplate: does the prediction come from the lines an outlet repeats?

The anonymization leaves in the text the lines that an outlet repeats in many articles (newsletter invitations, donation
appeals, disclaimers, captions). Following the idea of the explanation methods (look at which parts of the text drive a
prediction), four checks:

1. **Boilerplate**: a line that appears, digits ignored, in at least 3 articles and 5% of the articles of the outlet.
2. **TF-IDF retrained** without boilerplate, and without boilerplate and dates (same folds and inner choice as step 7).
3. **Saved models** (GPU): on 1,000 articles with boilerplate, the predictions on the original and on the cleaned text.
4. **Mistral-24B token by token** (GPU): the prediction is linear in the mean of the token states, so it splits exactly
   into one contribution per token; the part of the boilerplate tokens.

Details in `boilerplate.py`; the numbers of the paper are in `paper_boilerplate.csv`."""),
    code("""N_JOBS = 16
GPU_GB = 19
B = 10_000
GPU = True                        # False: only the checks on the CPU (1 and 2)"""),
    code(SETUP + """

import boilerplate as BP
import metrics as ME
import models as MO
import paper as PA

art, outlets = MO.load()
art["text"] = art.text.fillna("")
y = outlets.score.to_numpy()
idx = PA.resamples(len(outlets), B)
out = []                                   # one row per check, model and measure


def add(check, model, measure, x, ref=None):
    x = np.atleast_1d(np.asarray(x, dtype=float))
    r = {"check": check, "model": model, "measure": measure, "value": x[0]}
    if len(x) > 1:
        r.update(low=np.percentile(x[1:], 2.5), high=np.percentile(x[1:], 97.5))
    if ref is not None:
        r.update(PA.compare(x, ref, measure))
    out.append(r)"""),
    md("## 1. How much boilerplate"),
    code("""bp = BP.find(art)
clean = BP.strip(art, bp)
for k, v in BP.summary(art, bp, clean).items():
    add("boilerplate", "", k, v)
    print(f"{k}: {v:,.3f}" if isinstance(v, float) else f"{k}: {v:,}")
pd.Series(sorted({line for _, line in bp})).sample(15, random_state=C.SEED).to_frame("examples (normalized)")"""),
    md("## 2. TF-IDF retrained without boilerplate"),
    code("""paper = MO.predictions("regression", "TF-IDF").groupby("domain").prediction.mean().reindex(outlets.index).to_numpy()
ref = ME.resampled_measures(paper, y, idx, ["MAE", "Spearman"])
for mes, x in ref.items():
    add("TF-IDF retrained", "as in the paper", mes, x)
for version, texts in [("clean", clean), ("nodates", [BP.DATE.sub(" [DATE] ", t) for t in clean])]:
    p = BP.retrain_tfidf(art, texts, version, N_JOBS, LOG).reindex(outlets.index).to_numpy()
    for mes, x in ME.resampled_measures(p, y, idx, ["MAE", "Spearman"]).items():
        add("TF-IDF retrained", "without boilerplate" + (" and dates" if version == "nodates" else ""), mes, x, ref[mes])
pd.DataFrame(out).to_csv(C.OUT / "paper_boilerplate.csv", index=False)      # saved now: the GPU may be busy
pd.DataFrame(out).query("check == 'TF-IDF retrained'").round(3)"""),
    md("## 3. The saved models on 1,000 articles with boilerplate (GPU)"),
    code("""if GPU:
    S = BP.sample(art, clean)
    P = BP.sample_predictions(S, GPU_GB, LOG)
    add("sample", "", "articles", len(P))
    add("sample", "", "share of words", P.share.mean())
    for m in ["TF-IDF", "Qwen3-8B", "Mistral-24B"]:
        o, c = P[f"{m} original"], P[f"{m} clean"]
        add("sample", m, "MAE original", (o - P.score).abs().mean())
        add("sample", m, "MAE without boilerplate", (c - P.score).abs().mean())
        add("sample", m, "mean absolute change", (c - o).abs().mean())
        add("sample", m, "mean change", (c - o).mean())
        add("sample", m, "Pearson r", np.corrcoef(o, c)[0, 1])
    display(pd.DataFrame(out).query("check == 'sample'").pivot(index="measure", columns="model", values="value").round(3))"""),
    md("## 4. Mistral-24B token by token (GPU)"),
    code("""if GPU:
    T = BP.mistral_tokens(S, bp, 300, GPU_GB, LOG)
    part, pred = T["boilerplate part"], T.prediction
    add("tokens", "Mistral-24B", "articles", len(T))
    add("tokens", "Mistral-24B", "max |rebuilt - saved prediction|", (pred - T.saved).abs().max())
    add("tokens", "Mistral-24B", "share of boilerplate tokens", T["boilerplate tokens"].mean())
    add("tokens", "Mistral-24B", "mean |boilerplate part|", part.abs().mean())
    add("tokens", "Mistral-24B", "sd of the predictions", pred.std())
    add("tokens", "Mistral-24B", "share of the variance (covariance)", np.cov(part, pred)[0, 1] / pred.var())
    add("tokens", "Mistral-24B", "variance of the part / variance", part.var() / pred.var())
    display(pd.DataFrame(out).query("check == 'tokens'").round(3))"""),
    code("""R = pd.DataFrame(out)
R.to_csv(C.OUT / "paper_boilerplate.csv", index=False)
R.round(3)"""),
], "18_boilerplate.ipynb")

# ------------------------------------------------------------------------------------------------ 19. held-out outlets
notebook([
    md("""# 19. Replication on held-out outlets (pre-registered)

The plan is in `PREREGISTRATION_19.md`, committed before this notebook was run: read it first. Two sets of outlets on
which no test result was ever computed: **A**, non-political NewsGuard outlets (main test), and **B**, political outlets
with fewer than 10 articles (in-domain check). The saved fold models of step 7 are applied without any change; the
prediction of an article is the mean of the five fold models, the score of an outlet the mean over its articles.

Primary hypothesis (set A): MAE of Mistral-24B lower than that of TF-IDF (95% interval of the difference below zero).
Details in `heldout.py`; the numbers in `paper_heldout.csv`."""),
    code("""N_JOBS = 32
GPU_GB = 19
B = 10_000"""),
    code(SETUP + """

import cleaning as CL
import heldout as HO
import metrics as ME
import models as MO
import paper as PA

paper_art, outlets = MO.load()                                   # anonymous text of the 226 outlets, with folds
paper_raw = pd.read_csv(C.OUT / "articles.csv.gz")               # original text (for the duplicates)
ng = CL.read_newsguard(C.NEWSGUARD)"""),
    md("## The held-out outlets"),
    code("""A, steps = HO.set_a(paper_raw, N_JOBS, LOG)
display(steps)
Bset = HO.set_b(paper_raw, N_JOBS, LOG)
print(f"A: {A.domain.nunique()} outlets, {len(A):,} articles | B: {Bset.domain.nunique()} outlets, {len(Bset):,} articles")"""),
    code("""anon = HO.anonymize(pd.concat([A, Bset], ignore_index=True), LOG)
control = HO.control_articles(paper_art, outlets.fold)
art = pd.concat([anon[["article_id", "domain", "title", "date", "text", "set"]], control], ignore_index=True)
held = art[art.set != "control"].groupby("domain").agg(set=("set", "first"), articles=("article_id", "size"))
held["score"] = held.index.map(ng.Score).astype(float)
held["orientation"] = held.index.map(ng.Orientation).fillna("none")
held["level"] = C.level_from_score(held.score.to_numpy())
held.to_csv(HO.DIR / "outlets.csv")
display(held.groupby("set").agg(outlets=("score", "size"), articles=("articles", "sum"), mean_score=("score", "mean")).round(1))
pd.crosstab(held.set, held.level)"""),
    md("## Predictions of the frozen models, and the check on the 226 outlets"),
    code("""F = HO.fold_predictions(art, GPU_GB, LOG)
missing = [m for m in HO.MODELS if m not in HO.available(F)]
print("models still missing (tried again at the next run):", missing or "none")
paper_pred = {m: MO.predictions("regression", m).set_index("article_id").prediction for m in HO.available(F)}
check = HO.check_control(F, paper_pred)
print("largest difference from the saved predictions of step 7 (control articles):", check)
assert max(check.values()) < 1.0, "the pipeline does not reproduce step 7: fix it before looking at any result\""""),
    md("## Results (as pre-registered)"),
    code("""S = HO.outlet_scores(F, held)
S["no text (median)"] = outlets.score.median()
S["no text (mean)"] = outlets.score.mean()
S["orientation only"] = held.orientation.map(outlets.groupby("orientation").score.mean()).fillna(outlets.score.mean())
rows = []
for s in ["A", "B"]:
    h = held[held.set == s]
    y, idx = h.score.to_numpy(), PA.resamples(len(h), B)
    V = {m: ME.resampled_measures(S.loc[h.index, m].to_numpy(), y, idx, ["MAE", "Spearman", "within 20"]) for m in S.columns}
    for m, res in V.items():
        for mes, x in res.items():
            r = {"set": s, "outlets": len(h), "model": m, "measure": mes, "value": x[0],
                 "low": np.nanpercentile(x[1:], 2.5), "high": np.nanpercentile(x[1:], 97.5)}
            if m in ["Qwen3-8B", "Mistral-24B", "ModernBERT"] and mes in ("MAE", "Spearman") and "TF-IDF" in V:
                r.update(PA.compare(x, V["TF-IDF"][mes], mes))
            rows.append(r)
R = pd.DataFrame(rows)
for col in ["diff", "dlo", "dhi", "p"]:      # no comparison yet when only TF-IDF is ready
    R[col] = R[col] if col in R else np.nan
primary = (R.set == "A") & (R.model == "Mistral-24B") & (R.measure == "MAE") & R.p.notna()
secondary = R.p.notna() & ~primary
R["p Holm"] = np.nan
R.loc[secondary, "p Holm"] = PA.holm(R.loc[secondary, "p"].to_numpy())
R["complete"] = not missing                  # False: some model missing, the Holm correction is not the final one
R.to_csv(C.OUT / "paper_heldout.csv", index=False)
if primary.any():
    p = R[primary].iloc[0]
    print(f"PRIMARY (set A): MAE Mistral-24B - TF-IDF = {p['diff']:.2f} [{p.dlo:.2f}, {p.dhi:.2f}], p = {p.p:.4f} -> "
          + ("replicated" if p.dhi < 0 else "NOT replicated"))
else:
    print("PRIMARY (set A): not yet available (Mistral-24B or TF-IDF missing)")
R.pivot_table(index=["set", "model"], columns="measure", values="value").round(3)"""),
    code("""R[R.p.notna()][["set", "model", "measure", "value", "diff", "dlo", "dhi", "p", "p Holm"]].round(4)"""),
    md("""## Exploratory (not pre-registered): the orientation

Added on 3/12/2026, after the results above: on the held-out outlets the orientation alone ranks them better than on the
226, so we check how much of each model's ranking is left with the orientation taken out (as in Supplementary S6), and
within each orientation. Mean score per orientation and the correlations, in `paper_heldout_orientation.csv`."""),
    code("""display(held.groupby(["set", "orientation"]).score.agg(["size", "mean", "std"]).round(1))
O = HO.orientation_exploratory(S, held, HO.available(F), B)
O.to_csv(C.OUT / "paper_heldout_orientation.csv", index=False)
O.round(3)"""),
], "19_heldout.ipynb")
