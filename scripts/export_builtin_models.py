"""Maintainer script: turn the models of the paper's pipeline into the tool's formats, check every fold against the
paper's predictions, and write the released dataset files. Run once, where the pipeline outputs are (the server).

    python scripts/export_builtin_models.py --pipeline ~/John/Tentativo20 \
        --models ~/John/Modelli/20_FromScratch/regression --data ~/John/Dataset/tentativi/20_FromScratch --out .

Writes (relative to --out):
  models/builtin/tfidf/fold<k>/{model.json, vocabulary.json.gz, arrays.npz}
  models/builtin/qwen3-embedding-8b/fold<k>/{model.json, head.npz}
  models/builtin/mistral-small-24b/fold<k>/{model.json, head.npz}
  models/builtin/modernbert/fold<k>/{model.json, tokenizer.json, model.onnx.part*, parts.json}
  dataset/predictions.csv, dataset/split.csv, dataset/anonymizer.json
  docs/checks/export_report.json (every check, with the largest difference from the paper)
No NewsGuard score, level or article text is written."""
import argparse
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from publisher_evaluation.builtin import LinearTfidf  # noqa: E402
from publisher_evaluation.models import sha256_file as sha256  # noqa: E402
from publisher_evaluation.store import paper_id  # noqa: E402

PART = 50 * 1024 * 1024
FAMILIES = {"TF-IDF": "tfidf", "Qwen3-8B": "qwen3-embedding-8b", "Mistral-24B": "mistral-small-24b", "ModernBERT": "modernbert"}


def with_rest(names):
    """The names and the names without a leading "the" (name_pattern looks up both in `common`)."""
    return set(names) | {n[3:] for n in names if n.startswith("the") and len(n) > 3}


def write_manifest(folder, manifest):
    manifest["files"] = {p.name: sha256(p) for p in sorted(folder.iterdir()) if p.name != "model.json"}
    (folder / "model.json").write_text(json.dumps(manifest, indent=2) + "\n")


def split_file(path):
    """path -> path.part000, path.part001, ... (PART bytes each) and parts.json; the original is removed."""
    parts = []
    with open(path, "rb") as f:
        for i, block in enumerate(iter(lambda: f.read(PART), b"")):
            p = path.with_name(f"{path.name}.part{i:03d}")
            p.write_bytes(block)
            parts.append({"file": p.name, "sha256": hashlib.sha256(block).hexdigest(), "bytes": len(block)})
    (path.parent / "parts.json").write_text(json.dumps({"file": path.name, "sha256": sha256(path), "parts": parts}, indent=2) + "\n")
    path.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--families", default="TF-IDF,Qwen3-8B,Mistral-24B,ModernBERT")
    ap.add_argument("--modernbert-check", type=int, default=300, help="articles per fold checked for ModernBERT")
    ap.add_argument("--only-anonymizer", action="store_true", help="rewrite dataset/anonymizer.json only")
    a = ap.parse_args()
    sys.path.insert(0, str(a.pipeline))
    import joblib
    import models as MO
    art, outlets = MO.load()
    report = {}

    def preds(name):
        return MO.predictions("regression", name).set_index("article_id").prediction

    for name in [] if a.only_anonymizer else a.families.split(","):
        fam = FAMILIES[name]
        for k in range(1, 6):
            t = time.time()
            dest = a.out / "models" / "builtin" / fam / f"fold{k}"
            dest.mkdir(parents=True, exist_ok=True)
            te = art[art.fold == k]
            ref = preds(name).reindex(te.article_id).to_numpy()
            base = {"schema": 1, "family": fam, "fold": k, "held_out_fold": k, "output": "score_0_100",
                    "source": "Code/Pipeline (attempt 20), step 7, regression"}
            if name == "TF-IDF":
                b = joblib.load(a.models / name / f"fold{k}.joblib")
                v, m = b["transformer"], b["model"]
                keep = ["ngram_range", "min_df", "max_df", "sublinear_tf", "strip_accents", "lowercase", "token_pattern",
                        "max_features", "norm", "use_idf", "smooth_idf", "analyzer"]
                vocab = sorted(v.vocabulary_, key=v.vocabulary_.get)
                with gzip.open(dest / "vocabulary.json.gz", "wt") as f:
                    json.dump(vocab, f)
                np.savez_compressed(dest / "arrays.npz", idf=v.idf_, coef=m.coef_, intercept=np.atleast_1d(m.intercept_))
                write_manifest(dest, {**base, "kind": "linear_tfidf", "parameters": {k2: v.get_params()[k2] for k2 in keep},
                                      "ridge_alpha": float(b["penalty"])})
                got = LinearTfidf(dest)(te.text.fillna("").tolist())
            elif name in ("Qwen3-8B", "Mistral-24B"):
                b = joblib.load(a.models / name / f"fold{k}.joblib")
                s, m = b["transformer"], b["model"]
                np.savez_compressed(dest / "head.npz", mean=s.mean_, scale=s.scale_, coef=m.coef_, intercept=np.atleast_1d(m.intercept_))
                if name == "Qwen3-8B":
                    backbone = {"repo": "Qwen/Qwen3-Embedding-8B", "dtype": "float16", "pooling": "last_token_l2",
                                "padding_side": "left", "prompt": "Instruct: " + MO.QWEN_INSTRUCTION + "\nQuery:{text}",
                                "max_tokens": MO.MAX_TOKENS + 64}
                else:   # the layer was chosen on the inner folds of step 7 and saved with the model
                    backbone = {"repo": "mistralai/Mistral-Small-24B-Base-2501", "dtype": "float16",
                                "quantization": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
                                                 "bnb_4bit_compute_dtype": "float16", "bnb_4bit_use_double_quant": True},
                                "pooling": "mean_hidden_state", "layer": int(b["layer"]), "padding_side": "right",
                                "prompt": "{text}", "max_tokens": MO.MAX_TOKENS}
                write_manifest(dest, {**base, "kind": "embedding_head", "backbone": backbone, "gpu_gb": 18,
                                      "ridge_alpha": float(b["penalty"])})
                X = MO.load_embeddings(name, art)
                X = (X[int(b["layer"])] if isinstance(X, dict) else X)[np.where(art.fold.to_numpy() == k)[0]]
                h = np.load(dest / "head.npz")
                got = ((X - h["mean"]) / h["scale"]) @ h["coef"] + h["intercept"][0]
            else:
                import onnxruntime as ort
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
                src = a.models / name / f"fold{k}"
                tok = AutoTokenizer.from_pretrained(src)
                net = AutoModelForSequenceClassification.from_pretrained(src, attn_implementation="eager", reference_compile=False).eval()

                class Score(torch.nn.Module):
                    def __init__(self, m):
                        super().__init__(); self.m = m

                    def forward(self, input_ids, attention_mask):
                        return self.m(input_ids=input_ids, attention_mask=attention_mask).logits[:, 0] * 100

                ex = tok(["a b", "c"], return_tensors="pt", padding=True)
                onnx_path = dest / "model.onnx"
                for stale in [*dest.glob("model.onnx.part*"), dest / "parts.json"]:   # parts of an earlier export
                    stale.unlink(missing_ok=True)
                torch.onnx.export(Score(net), (ex["input_ids"], ex["attention_mask"]), str(onnx_path),
                                  input_names=["input_ids", "attention_mask"], output_names=["score"], opset_version=17,
                                  dynamic_axes={"input_ids": {0: "batch", 1: "tokens"}, "attention_mask": {0: "batch", 1: "tokens"},
                                                "score": {0: "batch"}})
                # half precision, as the paper ran it: half the size, same scores (int8 was tried: 8 points off)
                import onnx
                from onnxruntime.transformers.float16 import convert_float_to_float16
                onnx.save(convert_float_to_float16(onnx.load(str(onnx_path)), keep_io_types=True), str(onnx_path))
                (dest / "tokenizer.json").write_text(Path(src / "tokenizer.json").read_text())
                sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                sample = te.sample(n=min(a.modernbert_check, len(te)), random_state=k)
                out = []
                for txt in sample.text.fillna(""):
                    e = tok([txt], return_tensors="np", truncation=True, max_length=MO.MAX_TOKENS)
                    out.append(sess.run(None, {"input_ids": e["input_ids"].astype(np.int64),
                                               "attention_mask": e["attention_mask"].astype(np.int64)})[0][0])
                got, ref = np.array(out), preds(name).reindex(sample.article_id).to_numpy()
                del sess
                full_sha = sha256(onnx_path)
                split_file(onnx_path)
                write_manifest(dest, {**base, "kind": "onnx_tokens", "max_tokens": MO.MAX_TOKENS, "normalization": "none",
                                      "assembled": {"model.onnx": full_sha},
                                      "note": "exported from the fine-tuned checkpoint, weights in float16 (the paper ran it in fp16 on GPU)"})
            d = np.abs(np.asarray(got, float) - ref)
            report[f"{fam}/fold{k}"] = {"articles": int(len(d)), "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                                        "seconds": round(time.time() - t, 1)}
            print(f"{fam} fold {k}: {len(d)} articles, max diff {d.max():.6f}, mean {d.mean():.6f} ({time.time() - t:.0f} s)", flush=True)

    ds = a.out / "dataset"; ds.mkdir(exist_ok=True)
    if not a.only_anonymizer:
        # released dataset: out-of-fold predictions, no text, no NewsGuard score or level
        clean = pd.read_csv(a.data / "articles.csv.gz", usecols=["article_id", "url"])
        rel = art[["article_id", "domain", "fold"]].merge(clean, on="article_id", how="left")
        for name, fam in FAMILIES.items():
            rel[f"score_{fam}"] = preds(name).reindex(rel.article_id).round(4).to_numpy()
        rel["article_id"] = rel.article_id.map(paper_id)
        rel[["article_id", "url", "domain", "fold"] + [f"score_{f}" for f in FAMILIES.values()]].to_csv(ds / "predictions.csv", index=False)
        outlets[["fold"]].reset_index().rename(columns={"index": "domain"}).to_csv(ds / "split.csv", index=False)

    # anonymizer resources: common words (lowercase, > 20 times in the corpus, outside links) and, for the 226 known
    # outlets, the exact decisions of the paper's rules
    import anonymization as AN
    raw = pd.read_csv(a.data / "articles.csv.gz", usecols=["domain", "text"])
    names = {d: AN.outlet_names(d) for d in sorted(raw.domain.unique())}
    common = AN.common_words(names, raw.text, raw.domain)
    lower = AN.lowercase_names(names, common, raw.text, raw.domain)
    import collections
    counts = collections.Counter()
    for t in AN._without_links(raw.text):
        counts.update(w for w in __import__("re").findall(r"[A-Za-z0-9]+", t) if w.islower())
    json.dump({"common_word_count": AN.COMMON_WORD_COUNT,
               "common_words": sorted(w for w, c in counts.items() if c > AN.COMMON_WORD_COUNT),
               "known_outlets": {d: {"names": n, "common": sorted(with_rest(n) & common), "lowercase": sorted(set(n) & lower)}
                                 for d, n in names.items()}},
              open(ds / "anonymizer.json", "w"))
    if a.only_anonymizer:
        print("done:", a.out / "dataset" / "anonymizer.json")
        return
    rp = a.out / "docs" / "checks" / "export_report.json"   # keep the checks of the families not re-exported
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps({**(json.loads(rp.read_text()) if rp.exists() else {}), **report}, indent=2) + "\n")
    print("done:", ds / "predictions.csv", len(rel), "articles")


if __name__ == "__main__":
    main()
