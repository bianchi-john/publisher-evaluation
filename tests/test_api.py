"""The HTTP API on a tiny tool folder (no GLiNER: evaluations are not run here)."""
import io
import zipfile

from fastapi.testclient import TestClient

from publisher_evaluation.api import create_app
from publisher_evaluation.service import Service

from conftest import custom_model


def client(tool, public=False):
    return TestClient(create_app(Service(tool, data_dir=tool / "data", device="cpu", public=public)))


def test_read_endpoints(tool):
    c = client(tool)
    assert c.get("/").status_code == 200 and "Publisher Evaluation" in c.get("/").text
    st = c.get("/api/status").json()
    assert st["paper_outlets"] == 2 and st["paper_articles"] == 12 and st["public"] is False
    pubs = c.get("/api/publishers").json()
    assert {(p["domain"], p["model"]) for p in pubs} == {(d, m) for d in ("known.com", "other.org") for m in ("tfidf", "modernbert")}
    arts = c.get("/api/articles", params={"domain": "other.org"}).json()
    assert arts["total"] == 4 and all(a["origin"] == "paper" for a in arts["rows"])
    page = c.get("/api/articles", params={"limit": 5, "offset": 10}).json()
    assert page["total"] == 12 and len(page["rows"]) == 2
    assert c.get("/api/articles", params={"limit": 5000}).status_code == 422
    assert [f["key"] for f in st["families"]] == ["tfidf", "qwen3-embedding-8b", "mistral-small-24b", "modernbert"]
    csv = c.get("/api/export/articles.csv").text.splitlines()
    assert csv[0].startswith("article_id,origin,url,domain,score_") and len(csv) == 13
    assert c.get("/api/articles/nope").status_code == 404
    assert c.get("/api/jobs/nope").json()["code"] == "NOT_FOUND"


def test_import_and_plan(tool, tmp_path):
    c = client(tool)
    src = custom_model(tmp_path / "zipme", manifest={"training": {"held_out_fold": 3}})
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for p in src.iterdir():
            z.write(p, p.name)
    r = c.post("/api/models/import", files={"file": ("m.zip", buf.getvalue(), "application/zip")})
    assert r.status_code == 200 and r.json()["status"] == "ready", r.json()
    plan = {e["model"]: e for e in c.get("/api/plan", params={"domain": "other.org"}).json()}
    assert plan["custom/zipme"]["status"] == "leakage"
    plan = {e["model"]: e for e in c.get("/api/plan", params={"domain": "known.com"}).json()}
    assert plan["custom/zipme"]["status"] == "ok" and plan["custom/zipme"]["models"] == ["custom/zipme"]


def test_bad_requests_and_public_mode(tool):
    c = client(tool)
    assert c.post("/api/evaluate", json={}).json()["code"] == "INVALID_INPUT"
    p = client(tool, public=True)
    assert p.post("/api/evaluate", json={"url": "https://example.com/a"}).status_code == 403
    assert p.post("/api/models/scan").status_code == 403
    assert p.get("/api/publishers").status_code == 200


def test_evaluate_refuses_unknown_models(tool):
    r = client(tool).post("/api/evaluate", json={"text": "x", "domain": "a.com", "models": ["tfidf", "nope"]})
    assert r.status_code == 422 and "nope" in r.json()["message"]
