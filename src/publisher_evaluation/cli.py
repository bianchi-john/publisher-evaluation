"""Command line: serve, setup, models scan, evaluate."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .errors import AppError


def root_dir(given):
    if given:
        return Path(given).resolve()
    for p in [Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parents[2]]:
        if (p / "dataset" / "split.csv").exists() and (p / "models").is_dir():
            return p
    sys.exit("Cannot find the tool folder (with dataset/ and models/); use --root.")


def service(a, **kw):
    from .service import Service
    return Service(root_dir(a.root), a.data, a.device, getattr(a, "offline", False),
                   max_loaded_models=a.max_loaded_models, **kw)


def cmd_serve(a):
    import uvicorn
    from .api import create_app
    if a.host not in ("127.0.0.1", "localhost", "::1") and not (a.public or a.allow_remote):
        sys.exit("Listening on a non-local address needs --public (read-only) or --allow-remote (evaluations open to "
                 "anyone who can reach the port: only inside a container or behind your own access control).")
    uvicorn.run(create_app(service(a, public=a.public)), host=a.host, port=a.port, log_level="warning")


def cmd_setup(a):
    from huggingface_hub import snapshot_download
    from .anonymize import GLINER_MODEL
    from .models import backbone_dir
    root = root_dir(a.root)
    print(f"{GLINER_MODEL} (and its DeBERTa tokenizer) -> Hugging Face cache")
    from gliner import GLiNER
    GLiNER.from_pretrained(GLINER_MODEL)
    # the backbones named by the built-in models themselves (models/builtin/*/fold*/model.json)
    manifests = [json.loads(p.read_text()) for p in (root / "models" / "builtin").glob("*/fold*/model.json")]
    repos = sorted({m["backbone"]["repo"] for m in manifests if "backbone" in m})
    for repo in repos if a.gpu_models else []:
        dest = backbone_dir(root / "models", repo)
        print(f"{repo} -> {dest}")
        snapshot_download(repo, local_dir=dest, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt",
                                                                "*.jinja"])
    print("done")


def cmd_scan(a):
    for m in service(a).models:
        print(f"{m.model_id:32s} {m.status:15s} {'; '.join(m.reasons)}")


def cmd_evaluate(a):
    s = service(a)
    if a.text:
        text = Path(a.text).read_text(encoding="utf-8")
        kw = dict(text=text, title=a.title or "", domain=a.domain)
    else:
        kw = dict(url=a.url)
    t = time.time()
    try:
        models = [m.strip() for m in a.models.split(",") if m.strip()] if a.models else None
        out = s.evaluate(**kw, keep_text=a.keep_text, models=models, progress=lambda x: print(f"... {x}", file=sys.stderr))
    except AppError as e:
        sys.exit(f"{e.code}: {e.message}")
    if a.json:
        print(json.dumps(out, indent=2))
        return
    art = out["article"]
    print(f"\n{art['article_id']}  ({art['domain']}, {art['words']} words, "
          f"{'outlet of the paper, fold ' + str(art['paper_fold']) if art['known_outlet'] else 'new outlet'})")
    print(f"{len(out['replacements'])} names replaced by GLiNER\n")
    for r in out["results"]:
        score = f"{r['score']:6.1f}" if r["score"] is not None else "     -"
        print(f"  {r['label']:30s} {score}   folds {r['folds']:7s} {r['status']} {r['reason']}")
    print(f"\n({time.time() - t:.1f} s; predictions of models, not ratings)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="publisher-evaluation", description=__doc__)
    ap.add_argument("--root", help="tool folder (with models/ and dataset/)")
    ap.add_argument("--data", help="folder of the user's evaluations (default: <root>/data)")
    ap.add_argument("--device", choices=["cpu", "cuda"], help="default: cuda if a GPU has at least 4 GB free")
    ap.add_argument("--max-loaded-models", type=int, default=5,
                    help="ONNX models kept in memory (a ModernBERT fold takes about 650 MB of RAM; default 5)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("serve", help="start the web interface")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--public", action="store_true", help="read-only: no evaluations, no model import")
    p.add_argument("--offline", action="store_true", help="never download pages")
    p.add_argument("--allow-remote", action="store_true", help="evaluations on a non-local address (containers)")
    p.set_defaults(func=cmd_serve)
    p = sub.add_parser("setup", help="download GLiNER (and with --gpu-models the Qwen and Mistral backbones)")
    p.add_argument("--gpu-models", action="store_true")
    p.set_defaults(func=cmd_setup)
    p = sub.add_parser("models", help="models")
    p.add_argument("action", choices=["scan"])
    p.set_defaults(func=cmd_scan)
    p = sub.add_parser("evaluate", help="evaluate one article")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("url", nargs="?")
    g.add_argument("--text", help="file with the article text")
    p.add_argument("--title")
    p.add_argument("--domain", help="outlet domain (required with --text)")
    p.add_argument("--keep-text", action="store_true", help="store the anonymized text in data/")
    p.add_argument("--models", help="comma-separated models to run, e.g. tfidf,modernbert (default: all available)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_evaluate)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
