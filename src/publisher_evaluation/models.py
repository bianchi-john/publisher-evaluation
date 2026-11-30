"""Models: find them in `models/`, check them, run them. See docs/design.md §3.

Built-in models (`models/builtin/<family>/fold<k>/`) are the paper's; custom models (`models/custom/<name>/`) must be
0-100 regressors in ONNX and pass strict checks, including a probe run on `dataset/probes.jsonl`. No code from a model
file is ever executed: no pickle, no `trust_remote_code`, no custom ONNX operators."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .builtin import EmbeddingHead, LinearTfidf, ModelFileError
from .errors import AppError

# the built-in families, in the paper's order, with their names: the one source for the API, the CLI and the web page
FAMILY_LABELS = {"tfidf": "TF-IDF", "qwen3-embedding-8b": "Qwen3-Embedding-8B", "mistral-small-24b": "Mistral-Small-24B",
                 "modernbert": "ModernBERT"}
CUSTOM_FILES = {"model.json", "model.onnx", "tokenizer.json", "README.md", "LICENSE"}
CUSTOM_KINDS = {"tokens", "text"}
NORMALIZATIONS = {"none", "strip_accents_unicode", "lowercase"}
ONNX_DOMAINS = {"", "ai.onnx", "ai.onnx.ml", "com.microsoft"}   # com.microsoft: onnxruntime's built-in contrib ops
OPSET_RANGE = (13, 21)
MAX_CUSTOM_BYTES = 2 * 1024 ** 3
PROBE_RANGE = (-20.0, 120.0)
PROBE_SECONDS = 30.0
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,62}$")


def sha256_file(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize(texts, how):
    if how == "strip_accents_unicode":
        from sklearn.feature_extraction.text import strip_accents_unicode
        return [strip_accents_unicode(t) for t in texts]
    if how == "lowercase":
        return [t.lower() for t in texts]
    return list(texts)


@dataclass
class Model:
    model_id: str                 # "tfidf/fold1", or "custom/<name>"
    family: str
    label: str
    fold: int | None
    kind: str                     # linear_tfidf | embedding_head | onnx_tokens | onnx_text
    builtin: bool
    path: Path
    manifest: dict
    status: str = "ready"         # ready | needs_backbone | needs_gpu | invalid
    reasons: list = field(default_factory=list)
    digest: str = ""

    @property
    def training(self) -> dict:
        if self.builtin:
            return {"held_out_fold": self.fold}
        return self.manifest.get("training") or {}

    def public(self) -> dict:
        return {"model_id": self.model_id, "family": self.family, "label": self.label, "fold": self.fold,
                "kind": self.kind, "builtin": self.builtin, "status": self.status, "reasons": self.reasons,
                "digest": self.digest[:16], "training": self.training, "description": self.manifest.get("description", "")}


# --------------------------------------------------------------------------------------- files and parts
class FileCache:
    """SHA-256 of files, reused while size and modification time do not change (data/file_hashes.json)."""

    def __init__(self, path):
        self.path = Path(path)
        try:
            self.cache = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.cache = {}

    def sha(self, file):
        st = file.stat()
        key = str(file.resolve())
        hit = self.cache.get(key)
        if hit and hit[0] == st.st_size and hit[1] == st.st_mtime_ns:
            return hit[2]
        digest = sha256_file(file)
        self.cache[key] = [st.st_size, st.st_mtime_ns, digest]
        return digest

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.cache))


def assemble(folder, cache):
    """Join `<file>.partNNN` into `<file>` if missing or changed, checking every part and the whole file."""
    p = folder / "parts.json"
    if not p.exists():
        return
    spec = json.loads(p.read_text())
    target = folder / spec["file"]
    if target.exists() and cache.sha(target) == spec["sha256"]:
        return
    tmp = target.with_suffix(target.suffix + ".tmp")
    with open(tmp, "wb") as out:
        for part in spec["parts"]:
            data = (folder / part["file"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != part["sha256"]:
                tmp.unlink(missing_ok=True)
                raise ModelFileError(f"part {part['file']} is damaged (SHA-256 does not match)")
            out.write(data)
    if sha256_file(tmp) != spec["sha256"]:
        tmp.unlink(missing_ok=True)
        raise ModelFileError(f"{spec['file']} rebuilt from its parts does not match its SHA-256")
    tmp.replace(target)


# --------------------------------------------------------------------------------------- built-in
def backbone_dir(models_dir, repo):
    return Path(models_dir) / "backbones" / repo.replace("/", "__")


MIN_GPU_GB = 4      # below this the GPU is not used at all (GLiNER, ONNX models)


def gpu_memory_gb():
    """Free memory of the first CUDA GPU, now (0 without one)."""
    try:
        import torch
        if not torch.cuda.is_available():
            return 0.0
        free, _ = torch.cuda.mem_get_info()
        return free / 2 ** 30
    except Exception:
        return 0.0


def scan_builtin(models_dir, cache):
    out, free_gb = [], None
    for manifest_path in sorted(Path(models_dir, "builtin").glob("*/fold*/model.json")):
        folder = manifest_path.parent
        m = json.loads(manifest_path.read_text())
        model = Model(f"{m['family']}/fold{m['fold']}", m["family"], FAMILY_LABELS.get(m["family"], m["family"]),
                      int(m["fold"]), m["kind"], True, folder, m)
        try:
            assemble(folder, cache)
            for name, digest in m.get("files", {}).items():
                if not (folder / name).exists() or cache.sha(folder / name) != digest:
                    raise ModelFileError(f"{name} is missing or changed")
            for name, digest in m.get("assembled", {}).items():
                if cache.sha(folder / name) != digest:
                    raise ModelFileError(f"{name} does not match")
            model.digest = hashlib.sha256(json.dumps(m.get("files", {}), sort_keys=True).encode()).hexdigest()
            if m["kind"] == "embedding_head":
                free_gb = gpu_memory_gb() if free_gb is None else free_gb
                if free_gb < m.get("gpu_gb", 16):
                    model.status, model.reasons = "needs_gpu", [f"needs a CUDA GPU with about {m.get('gpu_gb', 16)} GB "
                                                                "free (its scores on the paper's articles are shown)"]
                elif not (backbone_dir(models_dir, m["backbone"]["repo"]) / "config.json").exists():
                    model.status, model.reasons = "needs_backbone", [f"download {m['backbone']['repo']} with "
                                                                     "`publisher-evaluation setup --gpu-models`"]
        except (ModelFileError, OSError, KeyError, ValueError) as e:
            model.status, model.reasons = "invalid", [str(e)]
        out.append(model)
    return out


# --------------------------------------------------------------------------------------- custom
def read_manifest(raw):
    """A custom model.json: a JSON object, or ModelFileError."""
    try:
        m = json.loads(raw)
    except ValueError as e:
        raise ModelFileError(f"model.json is not JSON ({e})")
    if not isinstance(m, dict):
        raise ModelFileError("model.json must be a JSON object")
    return m


def check_custom(folder, probes):
    """All the checks of docs/design.md §3.2. Returns (manifest, reasons); no reasons = ready."""
    folder = Path(folder)
    reasons = []
    try:
        m = read_manifest((folder / "model.json").read_bytes())
    except ModelFileError as e:
        return {}, [str(e)]
    except OSError as e:
        return {}, [f"model.json cannot be read ({e})"]
    files = list(folder.iterdir())
    for f in files:
        if f.is_symlink() or f.name not in CUSTOM_FILES or f.is_dir():
            reasons.append(f"file not allowed: {f.name}")
    if sum(f.stat().st_size for f in files if f.is_file()) > MAX_CUSTOM_BYTES:
        reasons.append("the model is larger than 2 GB")
    if m.get("schema") != 1:
        reasons.append("schema must be 1")
    if not isinstance(m.get("name"), str) or not NAME_RE.match(m["name"]):
        reasons.append("name must be 2-63 lowercase letters, digits, '.', '_' or '-'")
    elif m["name"] != folder.name:
        reasons.append(f"name must be the folder name ({folder.name})")
    kind = m.get("kind")
    if kind not in CUSTOM_KINDS:
        reasons.append("kind must be 'tokens' or 'text'")
    if m.get("normalization", "none") not in NORMALIZATIONS:
        reasons.append(f"normalization must be one of {sorted(NORMALIZATIONS)}")
    training = m.get("training", {})
    if not (training == {} or (set(training) == {"held_out_fold"} and training["held_out_fold"] in (1, 2, 3, 4, 5))
            or training == {"outlets": "none_of_the_dataset"}):
        reasons.append("training must be {}, {\"held_out_fold\": 1-5} or {\"outlets\": \"none_of_the_dataset\"}")
    if kind == "tokens":
        if not (folder / "tokenizer.json").exists():
            reasons.append("kind 'tokens' needs tokenizer.json")
        if not isinstance(m.get("max_tokens"), int) or not 8 <= m["max_tokens"] <= 32768:
            reasons.append("max_tokens must be an integer between 8 and 32768")
    if not (folder / "model.onnx").exists():
        reasons.append("model.onnx missing")
    if reasons:
        return m, reasons
    reasons += check_onnx_graph(folder / "model.onnx", kind)
    if reasons:
        return m, reasons
    try:
        runner = make_runner(Model("custom/" + m["name"], "custom", m["name"], None, "onnx_" + kind, False, folder, m))
        reasons += probe(runner, probes)
    except Exception as e:  # any failure while loading or running is a reason, never a crash
        reasons.append(f"the model could not be run: {type(e).__name__}: {e}")
    return m, reasons


def check_onnx_graph(path, kind):
    import onnx
    reasons = []
    try:
        g = onnx.load(str(path), load_external_data=False)
        onnx.checker.check_model(g)
    except Exception as e:
        return [f"not a valid ONNX model ({type(e).__name__}: {e})"]
    for t in g.graph.initializer:
        if t.data_location == onnx.TensorProto.EXTERNAL:
            return ["the model uses external data files"]
    domains = {n.domain for n in g.graph.node} | {o.domain for o in g.opset_import}
    if not domains <= ONNX_DOMAINS:
        reasons.append(f"custom operator domains are not allowed: {sorted(domains - ONNX_DOMAINS)}")
    opset = next((o.version for o in g.opset_import if o.domain in ("", "ai.onnx")), 0)
    if not OPSET_RANGE[0] <= opset <= OPSET_RANGE[1]:
        reasons.append(f"opset {opset} outside {OPSET_RANGE[0]}-{OPSET_RANGE[1]}")
    inputs = {i.name: i.type.tensor_type for i in g.graph.input if i.name not in {t.name for t in g.graph.initializer}}
    want = {"text": {"text": onnx.TensorProto.STRING}, "tokens": {"input_ids": onnx.TensorProto.INT64,
                                                                     "attention_mask": onnx.TensorProto.INT64}}[kind]
    if set(inputs) != set(want):
        reasons.append(f"inputs must be exactly {sorted(want)}, found {sorted(inputs)}")
    else:
        for name, elem in want.items():
            if inputs[name].elem_type != elem:
                reasons.append(f"input {name} has the wrong type")
    outs = list(g.graph.output)
    if len(outs) != 1 or outs[0].name != "score":
        reasons.append(f"there must be exactly one output named 'score', found {[o.name for o in outs]}")
    elif outs[0].type.tensor_type.elem_type not in (onnx.TensorProto.FLOAT, onnx.TensorProto.DOUBLE):
        reasons.append("the output 'score' must be float")
    return reasons


def probe(runner, probes):
    """The probe run: finite, in range, not constant, repeatable, batch-consistent, fast enough."""
    texts = [p["text"] for p in probes]
    t = time.time()
    single = np.array([runner([x])[0] for x in texts], dtype=float)
    if (time.time() - t) / len(texts) > PROBE_SECONDS:
        return [f"too slow: more than {PROBE_SECONDS:.0f} s per probe article"]
    reasons = []
    if not np.all(np.isfinite(single)):
        return ["some scores are not finite numbers"]
    if single.min() < PROBE_RANGE[0] or single.max() > PROBE_RANGE[1]:
        reasons.append(f"scores between {single.min():.1f} and {single.max():.1f}: not a 0-100 regressor")
    if np.ptp(single) < 1e-6:
        reasons.append("the same score for every probe article")
    again = np.array([runner([x])[0] for x in texts[:5]], dtype=float)
    if not np.allclose(again, single[:5], atol=1e-6):
        reasons.append("the scores change when the same article is scored again")
    batch = np.asarray(runner(texts), dtype=float)
    if batch.shape != single.shape or not np.allclose(batch, single, atol=1e-3):
        reasons.append("scores in a batch differ from scores one by one")
    return reasons


def scan_custom(models_dir, probes, cache, known):
    """Custom models: checked once per content (cached by digest)."""
    out = []
    for folder in sorted(Path(models_dir, "custom").iterdir()) if Path(models_dir, "custom").exists() else []:
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        try:                                     # links are never followed (they make the model invalid)
            files = sorted(f for f in folder.iterdir() if f.is_file() and not f.is_symlink())
            digest = hashlib.sha256("".join(f"{f.name}:{cache.sha(f)};" for f in files).encode()).hexdigest()
        except OSError as e:
            out.append(Model(f"custom/{folder.name}", "custom", folder.name, None, "onnx_?", False, folder, {},
                             "invalid", [f"the folder cannot be read: {e}"]))
            continue
        if digest in known:
            manifest, reasons = known[digest]
        else:
            manifest, reasons = check_custom(folder, probes)
            known[digest] = (manifest, reasons)
        name = manifest.get("name", folder.name) if isinstance(manifest, dict) else folder.name
        out.append(Model(f"custom/{name}", "custom", name, None, "onnx_" + str(manifest.get("kind")), False, folder,
                         manifest, "invalid" if reasons else "ready", reasons, digest))
    return out


def import_zip(zip_path, models_dir):
    """Unpack a custom model ZIP into models/custom/<name>/ (flat, only allowed files); checks come at the next scan."""
    with zipfile.ZipFile(zip_path) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
        base = {Path(n).name for n in names}
        if len(base) != len(names) or not base <= CUSTOM_FILES or "model.json" not in base:
            raise AppError("MODEL_INVALID", f"the ZIP must contain only {sorted(CUSTOM_FILES)}, flat, with model.json")
        if sum(i.file_size for i in z.infolist()) > MAX_CUSTOM_BYTES:
            raise AppError("MODEL_INVALID", "the model is larger than 2 GB")
        try:
            manifest = read_manifest(z.read(next(n for n in names if Path(n).name == "model.json")))
        except ModelFileError as e:
            raise AppError("MODEL_INVALID", str(e))
        name = manifest.get("name", "")
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise AppError("MODEL_INVALID", "invalid name in model.json")
        dest = Path(models_dir, "custom", name)
        if dest.exists():
            raise AppError("MODEL_INVALID", f"a custom model named {name} already exists")
        dest.mkdir(parents=True)
        for n in names:
            with z.open(n) as src, open(dest / Path(n).name, "wb") as out:
                shutil.copyfileobj(src, out)
    return name


# --------------------------------------------------------------------------------------- running
class OnnxRunner:
    def __init__(self, model, device="cpu"):
        import onnxruntime as ort
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(model.path / "model.onnx"), sess_options=opts, providers=providers)
        self.kind = model.kind
        self.norm = model.manifest.get("normalization", "none")
        if self.kind == "onnx_tokens":
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(str(model.path / "tokenizer.json"))
            self.tok.enable_truncation(int(model.manifest["max_tokens"]))
            self.tok.no_padding()

    def __call__(self, texts):
        texts = normalize(texts, self.norm)
        if self.kind == "onnx_text":
            out = self.session.run(["score"], {"text": np.array(texts, dtype=object).reshape(-1, 1)})[0]
            return np.asarray(out, dtype=float).reshape(-1)
        enc = [self.tok.encode(t) for t in texts]
        length = max(len(e.ids) for e in enc)
        ids = np.zeros((len(enc), length), dtype=np.int64)
        mask = np.zeros_like(ids)
        pad = self.tok.token_to_id("[PAD]") or 0
        ids[:] = pad
        for i, e in enumerate(enc):
            ids[i, :len(e.ids)] = e.ids
            mask[i, :len(e.ids)] = 1
        out = self.session.run(["score"], {"input_ids": ids, "attention_mask": mask})[0]
        return np.asarray(out, dtype=float).reshape(-1)


class BackboneRunner:
    """Qwen3-Embedding-8B / Mistral-Small-24B (local copy, GPU) + the declarative ridge head of one fold."""
    _loaded = {}

    def __init__(self, model, models_dir):
        self.head = EmbeddingHead(model.path)
        self.spec = model.manifest["backbone"]
        self.dir = backbone_dir(models_dir, self.spec["repo"])

    def _backbone(self):
        key = str(self.dir)
        if key not in BackboneRunner._loaded:
            import torch
            from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            BackboneRunner._loaded.clear()                       # one backbone in memory at a time
            torch.cuda.empty_cache()
            tok = AutoTokenizer.from_pretrained(self.dir, padding_side=self.spec["padding_side"], local_files_only=True)
            tok.pad_token = tok.pad_token or tok.eos_token
            if "quantization" in self.spec:
                q = dict(self.spec["quantization"]); q["bnb_4bit_compute_dtype"] = torch.float16
                net = AutoModelForCausalLM.from_pretrained(self.dir, quantization_config=BitsAndBytesConfig(**q),
                                                           torch_dtype=torch.float16, device_map={"": 0},
                                                           local_files_only=True).eval()
            else:
                net = AutoModel.from_pretrained(self.dir, torch_dtype=torch.float16, local_files_only=True).cuda().eval()
            BackboneRunner._loaded[key] = (tok, net)
        return BackboneRunner._loaded[key]

    def vectors(self, texts):
        import torch
        import torch.nn.functional as F
        tok, net = self._backbone()
        out = []
        with torch.no_grad():
            for t in texts:
                enc = tok([self.spec["prompt"].replace("{text}", t)], return_tensors="pt", truncation=True,
                          max_length=self.spec["max_tokens"]).to("cuda")
                if self.spec["pooling"] == "last_token_l2":
                    h = net(**enc).last_hidden_state[:, -1].float()
                    out.append(F.normalize(h, p=2, dim=1).cpu().numpy()[0])
                else:
                    hs = net.model(**enc, output_hidden_states=True).hidden_states[self.spec["layer"]].float()
                    m = enc["attention_mask"].unsqueeze(-1).float()
                    out.append(((hs * m).sum(1) / m.sum(1)).cpu().numpy()[0])
        return np.array(out)

    def __call__(self, texts):
        return self.head.predict(self.vectors(texts))


def make_runner(model, models_dir=None, device="cpu"):
    if model.kind == "linear_tfidf":
        return LinearTfidf(model.path)
    if model.kind in ("onnx_tokens", "onnx_text"):
        return OnnxRunner(model, device)
    if model.kind == "embedding_head":
        return BackboneRunner(model, models_dir)
    raise ModelFileError(f"unknown model kind {model.kind}")
