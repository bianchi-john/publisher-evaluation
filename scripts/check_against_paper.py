"""Maintainer check, run where the pipeline data are: does the tool reproduce the paper on a sample of its articles?

1. anonymization: the tool's Anonymizer on the cleaned text == the pipeline's anonymous text (step 3);
2. scores: the tool's built-in runners (TF-IDF, ModernBERT ONNX; CPU) on that text == dataset/predictions.csv.
Usage: python scripts/check_against_paper.py --data ~/John/Dataset/tentativi/20_FromScratch [--n 40] [--device cpu]"""
import argparse
import difflib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    from publisher_evaluation.anonymize import Anonymizer
    from publisher_evaluation.service import Service
    from publisher_evaluation.store import paper_id

    clean = pd.read_csv(a.data / "articles.csv.gz", usecols=["article_id", "domain", "text"])
    anon = pd.read_csv(a.data / "articles_anonymous.csv.gz", usecols=["article_id", "text"]).set_index("article_id").text
    rel = pd.read_csv(ROOT / "dataset" / "predictions.csv").set_index("article_id")
    clean["pid"] = clean.article_id.map(paper_id)
    sample = clean[clean.pid.isin(rel.index)].sample(n=a.n, random_state=20261112)

    an = Anonymizer(ROOT / "dataset" / "anonymizer.json", device=a.device)
    same, report = 0, {"articles": a.n, "differences": []}
    t = time.time()
    texts = []
    for aid, dom, text in zip(sample.article_id, sample.domain, sample.text.fillna("")):
        got, _ = an.anonymize(text, dom)
        texts.append(got)
        if got == anon[aid]:
            same += 1
        else:
            diff = [d for d in difflib.ndiff(anon[aid].split(), got.split()) if d[:1] in "+-"]
            report["differences"].append({"article_id": paper_id(aid), "changed_tokens": len(diff)})
            print("  ", aid, " ".join(diff[:20]))              # text only on screen, never in the report
    report["anonymization_identical"] = same
    print(f"anonymization: {same}/{a.n} identical ({time.time() - t:.0f} s)", flush=True)

    s = Service(ROOT, data_dir=ROOT / "data_check", device=a.device)
    by_fam = {m.model_id: m for m in s.models}
    for fam in ["tfidf", "modernbert"]:
        got = []
        for aid, text in zip(sample.pid, texts):
            m = by_fam[f"{fam}/fold{int(rel.loc[aid, 'fold'])}"]
            got.append(s.runner(m)([text])[0])
        d = np.abs(np.array(got) - rel.loc[sample.pid, f"score_{fam}"].to_numpy())
        same_text = np.array([x == anon[aid] for aid, x in zip(sample.article_id, texts)])
        report[fam] = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                       "max_abs_diff_identical_text": float(d[same_text].max()) if same_text.any() else None}
        print(f"{fam}: max diff {d.max():.4f}, mean {d.mean():.4f}; on identical text max "
              f"{report[fam]['max_abs_diff_identical_text']}", flush=True)
    out = ROOT / "docs" / "checks" / "check_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
