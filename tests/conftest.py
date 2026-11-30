"""Helpers: a tiny tool folder and tiny ONNX models, good and bad, to test the checks without the real models."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def tokenizer_json(path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    words = sorted({w.strip(".,[]").lower() for line in (ROOT / "dataset" / "probes.jsonl").read_text().splitlines()
                    for w in json.loads(line)["text"].split()})
    vocab = {"[PAD]": 0, "[UNK]": 1, **{w: i + 2 for i, w in enumerate(words)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(path))


def onnx_tokens(path, variant="good", opset=17):
    """score = f(input_ids, attention_mask). Variants: good, huge, constant, unmasked (batch-dependent),
    custom_domain, extra_input."""
    import onnx
    from onnx import TensorProto, helper as h
    ids = h.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "tokens"])
    mask = h.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch", "tokens"])
    out = h.make_tensor_value_info("score", TensorProto.FLOAT, ["batch"])
    c = lambda name, v: h.make_tensor(name, TensorProto.FLOAT, [], [v])
    nodes = [h.make_node("Cast", ["input_ids"], ["idf"], to=TensorProto.FLOAT),
             h.make_node("Cast", ["attention_mask"], ["mf"], to=TensorProto.FLOAT),
             h.make_node("Mul", ["idf", "mf"], ["x"]),
             h.make_node("ReduceSum", ["x", "axes"], ["s"], keepdims=0),
             h.make_node("ReduceSum", ["mf", "axes"], ["n"], keepdims=0),
             h.make_node("Div", ["s", "n"], ["avg"]) if variant != "unmasked"     # unmasked: padding counts
             else h.make_node("ReduceMean", ["idf"], ["avg"], axes=[1], keepdims=0),
             h.make_node("Div", ["avg", "k"], ["z"]),
             h.make_node("Tanh", ["z"], ["t"]),
             h.make_node("Mul", ["t", "scale"], ["u"]),
             h.make_node("Add", ["u", "fifty"], ["score"])]
    init = [c("k", 100.0), c("scale", {"huge": 1e4, "constant": 0.0}.get(variant, 40.0)), c("fifty", 50.0),
            h.make_tensor("axes", TensorProto.INT64, [1], [1])]
    inputs = [ids, mask]
    if variant == "extra_input":
        inputs.append(h.make_tensor_value_info("token_type_ids", TensorProto.INT64, ["batch", "tokens"]))
    if variant == "custom_domain":
        nodes.append(h.make_node("Gelu", ["score"], ["unused"], domain="com.example"))
    graph = h.make_graph(nodes, "probe", inputs, [out], init)
    opsets = [h.make_opsetid("", opset)] + ([h.make_opsetid("com.example", 1)] if variant == "custom_domain" else [])
    model = h.make_model(graph, opset_imports=opsets)
    model.ir_version = 8
    onnx.save(model, str(path))


def custom_model(folder, variant="good", manifest=None, extra_files=()):
    folder = Path(folder)
    folder.mkdir(parents=True)
    onnx_tokens(folder / "model.onnx", variant)
    tokenizer_json(folder / "tokenizer.json")
    m = {"schema": 1, "name": folder.name, "kind": "tokens", "max_tokens": 512, "normalization": "none",
         "training": {"outlets": "none_of_the_dataset"}, "description": f"test model ({variant})"}
    m.update(manifest or {})
    (folder / "model.json").write_text(json.dumps(m))
    for name in extra_files:
        (folder / name).write_text("x")
    return folder


@pytest.fixture
def probes():
    return [json.loads(x) for x in (ROOT / "dataset" / "probes.jsonl").read_text().splitlines()]


@pytest.fixture
def tool(tmp_path):
    """A tool folder with the released probes, a tiny split and released predictions, and no built-in models."""
    root = tmp_path / "tool"
    (root / "dataset").mkdir(parents=True)
    (root / "models" / "custom").mkdir(parents=True)
    shutil.copy(ROOT / "dataset" / "probes.jsonl", root / "dataset")
    (root / "dataset" / "split.csv").write_text("domain,fold\nknown.com,3\nother.org,1\n")
    rows = ["article_id,url,domain,fold,score_tfidf,score_modernbert"]
    rng = np.random.default_rng(0)
    for i in range(12):
        d, f = ("known.com", 3) if i < 8 else ("other.org", 1)
        rows.append(f"https://{d}/a{i},https://{d}/a{i},{d},{f},{rng.uniform(20, 90):.4f},{rng.uniform(20, 90):.4f}")
    (root / "dataset" / "predictions.csv").write_text("\n".join(rows) + "\n")
    (root / "dataset" / "anonymizer.json").write_text(json.dumps({
        "common_word_count": 20, "common_words": ["daily", "news", "times", "post", "blaze"],
        "known_outlets": {"known.com": {"names": ["known"], "common": [], "lowercase": []}}}))
    return root
