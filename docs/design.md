# Publisher Evaluation — design

A local research tool that reproduces, article by article, the method of the paper *Predicting the reliability of
unseen news outlets from the text of their articles* (journal version, in preparation): the NewsGuard score (0-100) of
a news outlet is estimated as the mean of the scores that a regression model gives to its anonymized articles.

Every number the tool shows is a **model prediction**, not a rating. The NewsGuard scores used to train the models are
licensed and are never shipped, stored or shown.

## 1. What the user can do

| page | what it does |
|---|---|
| Evaluate | give one article (a URL, or a pasted title + text with the outlet's domain) and choose which of the available models to run; see the anonymized text with its placeholders and the score of each chosen model |
| Publishers | every outlet with stored predictions: the outlet score of each model (mean of its articles), the spread of the article scores, a bootstrap interval, the articles behind it |
| Articles | every stored article (released dataset and user evaluations), with all its predictions; CSV export |
| Models | the models found in `models/`: built-in and custom, their status and why; import a custom model |
| About | what the scores mean and what they do not mean |

Command line: `publisher-evaluation serve`, `publisher-evaluation setup` (download the backbones once),
`publisher-evaluation models scan`, `publisher-evaluation evaluate URL|--text FILE --domain D`.

## 2. From an article to a score

1. **Input.** A URL (fetched with checks: public addresses only, size and time limits, redirects checked), or pasted
   text. Pasted text gets the article id `user-<first 16 hex of sha256(domain, title, text)>` and the origin
   `user_text`, so it is never mistaken for a page that was downloaded.
2. **Extraction.** `trafilatura` in precision mode, as in the paper.
3. **Checks.** English (`langdetect`), 100-1,500 words (the range of the training data; outside it the result is
   refused, not extrapolated), and the page must look like one article.
4. **Anonymization**, exactly as the paper's step 3: links and e-mail addresses → `[URL]`, `[EMAIL]`; the outlet's own
   name from its domain → `[OUTLET]`; GLiNER (`urchade/gliner_large-v2.1`) with the labels *news outlet* → `[OUTLET]` and
   *journalist* → `[AUTHOR]`, keeping only spans that are names and do not touch a placeholder. The user sees the
   anonymized text with the placeholders highlighted; the models only ever read this text.
5. **Models.** Each available model gives a score; the model's fold is chosen by the leakage guard (§4).
6. **Outlet.** The outlet score of a model is the mean of the scores of the outlet's stored articles for that model,
   with the standard deviation of the article scores and a 95% bootstrap interval of the mean (at least 2 articles).
   Scores of different models are never pooled.

## 3. Models

All models live in `models/`. The tool scans it at start-up (and on request) and shows every model with a status:
`ready`, `needs_backbone` (download with `setup`), `needs_gpu`, `invalid` (with the reasons).

### 3.1 Built-in models (the paper's), `models/builtin/<family>/fold<k>/`

| family | format | runs on |
|---|---|---|
| `tfidf` | declarative linear model: `model.json` (parameters from a closed list) + `vocabulary.json.gz` + `arrays.npz` (idf, coefficients, intercept); rebuilt by the tool's own code, identical to the paper | CPU |
| `qwen3-embedding-8b` | backbone from Hugging Face (`Qwen/Qwen3-Embedding-8B`, last-token vector with the paper's instruction) + declarative ridge head (`head.npz`: mean, scale, coefficients, intercept) | GPU (about 18 GB free) |
| `mistral-small-24b` | backbone `mistralai/Mistral-Small-24B-Base-2501` in 4 bit, mean of layer 27 + declarative ridge head | GPU (about 18 GB free) |
| `modernbert` | ONNX graph in half precision (`model.onnx`, output already on the 0-100 scale) + `tokenizer.json` | CPU or GPU |

Files above 50 MB are stored as parts (`model.onnx.part000`, …) with a `parts.json` of SHA-256 digests; the tool joins
and checks them the first time. Every file of a model is listed in its `model.json` with its SHA-256; a model whose
files do not match is `invalid`.

Without a GPU, Qwen and Mistral cannot score new articles; their scores on the released dataset are still shown.

### 3.2 Custom models, `models/custom/<name>/` (or a ZIP imported from the Models page)

A custom model must be a **regressor of the 0-100 score** that reads the anonymized text. The only accepted format is
ONNX (no code from the model is ever executed: no pickle, no `trust_remote_code`, no custom operators):

```
models/custom/<name>/
  model.json        manifest (below)
  model.onnx        the graph
  tokenizer.json    only for kind "tokens" (Hugging Face tokenizers format, no code)
```

`model.json`:

```json
{
  "schema": 1,
  "name": "my-regressor",
  "kind": "tokens",                     // "tokens": inputs input_ids, attention_mask (int64 [batch, tokens])
                                        // "text":   input text (string [batch, 1])
  "max_tokens": 4096,                   // kind "tokens" only
  "normalization": "none",              // closed list: "none" | "strip_accents_unicode" | "lowercase"
  "training": {"held_out_fold": 3},     // or {"outlets": "none_of_the_dataset"}: decides the leakage guard
  "license": "...", "description": "..."
}
```

Checks before a custom model becomes `ready` (any failure → `invalid`, with the reason):
1. manifest valid; only the listed files; total size below 2 GB; no symbolic links, no paths outside the folder;
2. the ONNX graph passes `onnx.checker`, uses only operators built into ONNX and onnxruntime (domains `ai.onnx`,
   `ai.onnx.ml`, `com.microsoft`; a custom-operator library is never loaded), no external data files, opset 13-21;
3. exact signature: inputs as declared by `kind`, one output `score` of type float with shape `[batch]` or
   `[batch, 1]`;
4. **probe run** on the 20 probe articles shipped with the tool (synthetic, already anonymized): every output finite,
   between -20 and 120 (otherwise it is not a 0-100 regressor), not all equal, identical when run twice, and identical
   (within 1e-3) when the articles are scored one by one or in a batch; each probe within a time limit.
A `ready` custom model is identified by the SHA-256 of its files; its predictions are stored with that identity, marked
`custom`, clipped to 0-100 for display (the raw value is stored) and never mixed with the built-in models.

## 4. Leakage guard

The models of fold *k* were trained on the outlets of the other four folds. The released `dataset/split.csv` lists the
226 outlets of the paper and their fold (no scores). For an article of a **known outlet** (its normalized domain is in
the split), only the model of that outlet's fold is used; the other folds are never run on it (status `leakage` in the
results when no usable model is left). For an
**unknown outlet**, the score is the mean of the five fold models (each one never saw the outlet).
A custom model that declares `held_out_fold: k` follows the same rule; one that declares `none_of_the_dataset` is used
on every outlet; one that declares nothing is refused on known outlets.

## 5. Data

- `dataset/predictions.csv` (released): one row per article of the paper — `article_id` (`paper-00000`), `url`,
  `domain`, `fold`, and the out-of-fold score of each built-in model. No title, no text, no NewsGuard score or level.
  A URL evaluated by the user that is one of these articles is flagged as such.
- `dataset/split.csv` (released): `domain, fold`.
- `dataset/probes.jsonl` (released): the 20 synthetic probe articles of the custom-model check.
- `data/` (local, git-ignored): CSV ledgers of the user's evaluations (`articles.csv`, `predictions.csv`, append-only,
  the last row wins); the anonymized text is kept only if the user asks. Evaluations run one at a time in a background
  queue (GPU and GLiNER are shared); jobs live in memory.

## 6. Stack

Python 3.12, FastAPI, plain HTML/CSS/JavaScript (no build step, no CDN), CSV storage, `uv`, Docker. Inference with
`onnxruntime` (CPU; CUDA if present), `tokenizers`, `scikit-learn` (declarative TF-IDF), `gliner`; the GPU backbones need
`torch`, `transformers` and `bitsandbytes` (extra `gpu`).
