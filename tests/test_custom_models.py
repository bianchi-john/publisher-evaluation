"""The custom-model checks (docs/design.md §3.2): a good regressor passes, every kind of bad one is refused."""
import zipfile

import pytest

from publisher_evaluation import models as M
from publisher_evaluation.errors import AppError

from conftest import custom_model


def check(folder, probes):
    return M.check_custom(folder, probes)[1]


def test_good_regressor_is_ready(tmp_path, probes):
    assert check(custom_model(tmp_path / "good-one"), probes) == []


@pytest.mark.parametrize("variant, expected", [
    ("huge", "not a 0-100 regressor"),
    ("constant", "the same score for every probe"),
    ("unmasked", "in a batch differ"),
    ("custom_domain", "custom operator domains"),
    ("extra_input", "inputs must be exactly"),
])
def test_bad_graphs_are_refused(tmp_path, probes, variant, expected):
    reasons = check(custom_model(tmp_path / f"bad-{variant.replace('_', '-')}", variant), probes)
    assert any(expected in r for r in reasons), reasons


@pytest.mark.parametrize("manifest, expected", [
    ({"schema": 2}, "schema must be 1"),
    ({"name": "Bad Name!"}, "name must be"),
    ({"name": "other-name"}, "the folder name"),
    ({"kind": "pickle"}, "kind must be"),
    ({"normalization": "custom_python"}, "normalization must be"),
    ({"training": {"held_out_fold": 7}}, "training must be"),
    ({"training": {"outlets": "some"}}, "training must be"),
    ({"max_tokens": 10 ** 6}, "max_tokens"),
])
def test_bad_manifests_are_refused(tmp_path, probes, manifest, expected):
    reasons = check(custom_model(tmp_path / "m-x", manifest=manifest), probes)
    assert any(expected in r for r in reasons), reasons


@pytest.mark.parametrize("content", ["[]", "\"a string\"", "not json"])
def test_manifest_must_be_an_object(tmp_path, probes, content):
    f = custom_model(tmp_path / "m-bad")
    (f / "model.json").write_text(content)
    manifest, reasons = M.check_custom(f, probes)
    assert manifest == {} and len(reasons) == 1
    z = tmp_path / "bad.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("model.json", content)
    with pytest.raises(AppError):
        M.import_zip(z, tmp_path / "models")


def test_extra_files_and_symlinks_are_refused(tmp_path, probes):
    reasons = check(custom_model(tmp_path / "m-extra", extra_files=["run.py"]), probes)
    assert any("file not allowed: run.py" in r for r in reasons)
    f = custom_model(tmp_path / "m-link")
    (f / "README.md").symlink_to("/etc/hostname")
    assert any("file not allowed: README.md" in r for r in check(f, probes))


def test_import_zip(tmp_path, probes):
    src = custom_model(tmp_path / "src" / "zipped")
    z = tmp_path / "m.zip"
    with zipfile.ZipFile(z, "w") as f:
        for p in src.iterdir():
            f.write(p, p.name)
    models = tmp_path / "models"
    assert M.import_zip(z, models) == "zipped"
    assert check(models / "custom" / "zipped", probes) == []
    with pytest.raises(AppError):                                      # same name twice
        M.import_zip(z, models)
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as f:
        f.writestr("model.json", '{"name": "evil"}')
        f.writestr("../../evil.py", "print(1)")
    with pytest.raises(AppError):
        M.import_zip(bad, models)


def test_parts_are_checked(tmp_path):
    import hashlib
    import json
    data = b"abc" * 1000
    (tmp_path / "f.bin.part000").write_bytes(data[:1500])
    (tmp_path / "f.bin.part001").write_bytes(data[1500:])
    spec = {"file": "f.bin", "sha256": hashlib.sha256(data).hexdigest(),
            "parts": [{"file": f"f.bin.part00{i}", "sha256": hashlib.sha256(d).hexdigest()}
                      for i, d in enumerate([data[:1500], data[1500:]])]}
    (tmp_path / "parts.json").write_text(json.dumps(spec))
    cache = M.FileCache(tmp_path / "h.json")
    M.assemble(tmp_path, cache)
    assert (tmp_path / "f.bin").read_bytes() == data
    (tmp_path / "f.bin").unlink()
    (tmp_path / "f.bin.part001").write_bytes(b"x" + data[1501:])
    with pytest.raises(M.ModelFileError):
        M.assemble(tmp_path, cache)
    assert not (tmp_path / "f.bin").exists()


def test_sklearn_text_model(tmp_path, probes):
    """A scikit-learn TF-IDF + ridge converted with skl2onnx (kind "text") passes the checks."""
    try:
        from skl2onnx import to_onnx
        from skl2onnx.common.data_types import FloatTensorType, StringTensorType
    except ImportError:
        return
    import json
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    docs = [p["text"] for p in probes]
    pipe = make_pipeline(TfidfVectorizer(), Ridge()).fit(docs, np.linspace(10, 90, len(docs)))
    onx = to_onnx(pipe, initial_types=[("text", StringTensorType([None, 1]))],
                  final_types=[("score", FloatTensorType([None, 1]))], target_opset=17)
    folder = tmp_path / "sk-tfidf"
    folder.mkdir()
    (folder / "model.onnx").write_bytes(onx.SerializeToString())
    (folder / "model.json").write_text(json.dumps({"schema": 1, "name": "sk-tfidf", "kind": "text",
                                                   "training": {"outlets": "none_of_the_dataset"}}))
    manifest, reasons = M.check_custom(folder, probes)
    assert reasons == []
    got = M.make_runner(M.Model("custom/sk-tfidf", "custom", "sk-tfidf", None, "onnx_text", False, folder, manifest))(docs)
    assert np.allclose(got, pipe.predict(docs), atol=1e-3)
