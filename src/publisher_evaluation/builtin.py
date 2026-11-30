"""The linear models of the paper in a declarative format: no pickle, no code from the model files.

- LinearTfidf: TF-IDF (scikit-learn's TfidfVectorizer rebuilt from a closed list of parameters, the vocabulary and the
  idf values) + ridge coefficients. Identical to the paper's predictions.
- EmbeddingHead: standardization + ridge on a frozen backbone vector (Qwen3-Embedding-8B or Mistral-Small-24B)."""
import gzip
import json
from pathlib import Path

import numpy as np

# the only TfidfVectorizer parameters a model file may set, with their allowed types / values
TFIDF_PARAMETERS = {
    "ngram_range": list, "min_df": (int, float), "max_df": (int, float), "sublinear_tf": bool,
    "strip_accents": (type(None), str), "lowercase": bool, "token_pattern": str, "max_features": (type(None), int),
    "norm": (type(None), str), "use_idf": bool, "smooth_idf": bool, "analyzer": str,
}
ALLOWED_VALUES = {"strip_accents": {None, "unicode", "ascii"}, "norm": {None, "l1", "l2"}, "analyzer": {"word"}}


class ModelFileError(ValueError):
    """A model folder that does not follow the format."""


def _check_parameters(params):
    for key, value in params.items():
        if key not in TFIDF_PARAMETERS:
            raise ModelFileError(f"TF-IDF parameter not allowed: {key}")
        if not isinstance(value, TFIDF_PARAMETERS[key]):
            raise ModelFileError(f"TF-IDF parameter {key} has type {type(value).__name__}")
        if key in ALLOWED_VALUES and value not in ALLOWED_VALUES[key]:
            raise ModelFileError(f"TF-IDF parameter {key} = {value!r} not allowed")


class LinearTfidf:
    """TF-IDF + ridge from `model.json`, `vocabulary.json.gz`, `arrays.npz` (idf, coef, intercept)."""

    def __init__(self, folder):
        from sklearn.feature_extraction.text import TfidfVectorizer
        folder = Path(folder)
        manifest = json.loads((folder / "model.json").read_text())
        params = dict(manifest["parameters"])
        _check_parameters(params)
        params["ngram_range"] = tuple(params["ngram_range"])
        with gzip.open(folder / "vocabulary.json.gz", "rt") as f:
            vocabulary = json.load(f)
        arrays = np.load(folder / "arrays.npz", allow_pickle=False)
        if not (len(vocabulary) == len(arrays["idf"]) == len(arrays["coef"])):
            raise ModelFileError("vocabulary, idf and coefficients have different lengths")
        self.vectorizer = TfidfVectorizer(**params)
        self.vectorizer.vocabulary_ = {w: i for i, w in enumerate(vocabulary)}
        self.vectorizer.idf_ = arrays["idf"]
        self.coef = arrays["coef"].astype(np.float64)
        self.intercept = float(arrays["intercept"][0])

    def __call__(self, texts):
        return np.asarray(self.vectorizer.transform(list(texts)) @ self.coef + self.intercept, dtype=float)


class EmbeddingHead:
    """Standardization + ridge on backbone vectors, from `head.npz` (mean, scale, coef, intercept)."""

    def __init__(self, folder):
        h = np.load(Path(folder) / "head.npz", allow_pickle=False)
        self.mean, self.scale, self.coef = h["mean"], h["scale"], h["coef"]
        self.intercept = float(h["intercept"][0])
        if not (self.mean.shape == self.scale.shape == self.coef.shape):
            raise ModelFileError("head arrays have different shapes")

    def predict(self, vectors):
        X = np.asarray(vectors, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.coef.shape[0]:
            raise ModelFileError(f"backbone vectors have shape {X.shape}, the head expects {self.coef.shape[0]} features")
        return ((X - self.mean) / self.scale) @ self.coef + self.intercept
