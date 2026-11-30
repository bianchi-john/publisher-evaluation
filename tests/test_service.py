"""Leakage guard, scoring with custom models, storage and outlet aggregation (no GLiNER, no built-in models)."""
import numpy as np

from publisher_evaluation.service import Service

from conftest import custom_model


def service(tool):
    return Service(tool, data_dir=tool / "data", device="cpu")


def test_guard_custom_models(tool):
    custom_model(tool / "models" / "custom" / "anywhere")
    custom_model(tool / "models" / "custom" / "fold3", manifest={"training": {"held_out_fold": 3}})
    custom_model(tool / "models" / "custom" / "unknown", manifest={"training": {}})
    s = service(tool)
    assert {m.model_id: m.status for m in s.models} == {"custom/anywhere": "ready", "custom/fold3": "ready",
                                                         "custom/unknown": "ready"}
    status = lambda d: {e["model"]: e["status"] for e in s.plan(d)}
    assert status("known.com") == {"custom/anywhere": "ok", "custom/fold3": "ok", "custom/unknown": "leakage"}
    assert status("www.other.org") == {"custom/anywhere": "ok", "custom/fold3": "leakage", "custom/unknown": "leakage"}
    assert status("brand-new.net") == {"custom/anywhere": "ok", "custom/fold3": "ok", "custom/unknown": "ok"}


def test_score_store_and_aggregate(tool, probes):
    custom_model(tool / "models" / "custom" / "anywhere")
    s = service(tool)
    res = s.score(probes[0]["text"], "brand-new.net")
    assert res[0]["status"] == "ok" and 0 <= res[0]["score"] <= 100

    class A:  # what article.from_text returns
        article_id, origin, url, domain, title, text = "user-1", "user_text", None, "brand-new.net", "t", probes[0]["text"]
    s.store.save(A, "anon", res, keep_text=False)
    A.article_id, A.text = "user-2", probes[1]["text"]
    s.store.save(A, "anon", s.score(A.text, A.domain), keep_text=True)
    pubs = {(p["domain"], p["model"]): p for p in s.publishers()}
    new = pubs[("brand-new.net", "custom/anywhere")]
    assert new["n"] == 2 and new["n_paper"] == 0 and new["ci_low"] <= new["mean"] <= new["ci_high"]
    paper = pubs[("known.com", "tfidf")]
    assert paper["n"] == 8 and paper["n_paper"] == 8 and paper["paper_fold"] == 3
    arts = {a["article_id"]: a for a in s.articles()["rows"]}
    assert arts["user-1"]["origin"] == "user_text" and "custom/anywhere" in arts["user-1"]["scores"]
    assert s.article_detail("user-1")["anonymous_text"] == "" and s.article_detail("user-2")["anonymous_text"] == "anon"


def test_bootstrap_interval_is_reproducible(tool):
    s = service(tool)
    a, b = s.publishers("tfidf"), s.publishers("tfidf")
    assert a == b
    row = next(r for r in a if r["domain"] == "known.com")
    x = np.array([r["scores"]["tfidf"] for r in s.store.paper_rows().values() if r["domain"] == "known.com"])
    assert abs(row["mean"] - x.mean()) < 0.01


def test_public_mode_refuses_evaluations(tool):
    import pytest
    from publisher_evaluation.errors import AppError
    s = Service(tool, data_dir=tool / "data", device="cpu", public=True)
    with pytest.raises(AppError) as e:
        s.submit(text="x", domain="a.com")
    assert e.value.code == "LOCAL_ONLY"


def test_articles_paged_sorted_and_cached_rows_untouched(tool, probes):
    custom_model(tool / "models" / "custom" / "anywhere")
    s = service(tool)
    res = s.articles(sort="tfidf", desc=True, limit=5)
    assert res["total"] == 12 and len(res["rows"]) == 5 and res["models"] == ["tfidf", "modernbert"]
    scores = [r["scores"]["tfidf"] for r in res["rows"]]
    assert scores == sorted(scores, reverse=True)
    assert s.articles(q="other", limit=100)["total"] == 4 and s.articles(origin="user_text")["total"] == 0
    # a custom score of an article of the paper is added to that article, never to the cached rows
    s.store.predictions.append([{"article_id": "https://known.com/a0", "domain": "known.com", "model": "custom/anywhere",
                                 "builtin": "0", "folds": "custom", "digest": "", "raw_score": "55.0", "evaluated_at": ""},
                                {"article_id": "https://known.com/a0", "domain": "known.com", "model": "tfidf",
                                 "builtin": "1", "folds": "3", "digest": "", "raw_score": "1.0", "evaluated_at": ""}])
    d = s.article_detail("https://known.com/a0")
    assert d["scores"]["custom/anywhere"] == 55.0 and d["scores"]["tfidf"] != 1.0      # the paper's score stands
    assert "custom/anywhere" not in s.store.paper_rows()["https://known.com/a0"]["scores"]
    pubs = {(p["domain"], p["model"]): p for p in s.publishers()}
    assert pubs[("known.com", "custom/anywhere")]["n"] == 1 and pubs[("known.com", "tfidf")]["n"] == 8


def test_paper_url_gets_the_paper_id(tool, monkeypatch):
    import publisher_evaluation.service as S
    from publisher_evaluation.article import Article
    s = service(tool)
    text = "The council approved the budget. " * 30
    monkeypatch.setattr(S, "fetch", lambda url, offline: Article(url, "url", url, "known.com", "t", text))
    monkeypatch.setattr(s.anonymizer, "anonymize", lambda t, d: (t, []))
    out = s.evaluate(url="https://known.com/a1")
    assert out["article"]["article_id"] == "https://known.com/a1" == out["article"]["paper_article"]


def test_loaded_onnx_models_are_capped(tool):
    for name in ("m-one", "m-two", "m-three"):
        custom_model(tool / "models" / "custom" / name)
    s = Service(tool, data_dir=tool / "data", device="cpu", max_loaded_models=2)
    for m in s.models:
        s.runner(m)
    assert list(s._runners) == [m.model_id for m in s.models[-2:]]          # the two used last
    s.runner(s.models[-2])                                                   # used again: now the most recent
    s.runner(s.models[0])
    assert list(s._runners) == [s.models[-2].model_id, s.models[0].model_id]


def test_only_the_chosen_models_run(tool, probes):
    import pytest
    from publisher_evaluation.errors import AppError
    custom_model(tool / "models" / "custom" / "m-one")
    custom_model(tool / "models" / "custom" / "m-two")
    s = service(tool)
    res = s.score(probes[0]["text"], "brand-new.net", s.check_models(["custom/m-two"]))
    assert [r["model"] for r in res] == ["custom/m-two"] and res[0]["status"] == "ok"
    assert len(s.score(probes[0]["text"], "brand-new.net", s.check_models(None))) == 2
    for wrong in (["nope"], []):
        with pytest.raises(AppError) as e:
            s.submit(text="x", domain="a.com", models=wrong)
        assert e.value.code == "INVALID_INPUT"
