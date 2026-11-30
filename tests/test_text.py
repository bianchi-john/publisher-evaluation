"""Article checks, the anonymization rules (without GLiNER) and the declarative TF-IDF."""
import gzip
import json

import numpy as np
import pytest

from publisher_evaluation.anonymize import Anonymizer, keep_span
from publisher_evaluation.page_kind import refuse_non_article_text
from publisher_evaluation.urls import normalize_domain
from publisher_evaluation.article import check_text, from_text
from publisher_evaluation.builtin import LinearTfidf, ModelFileError
from publisher_evaluation.errors import AppError

LONG = " ".join(["The council approved the budget after a long debate on transport and housing."] * 12)


def test_length_and_language():
    check_text(LONG)
    with pytest.raises(AppError) as e:
        check_text("Too short.")
    assert e.value.code == "LENGTH_OUT_OF_RANGE"
    with pytest.raises(AppError) as e:
        check_text(LONG + " word" * 1500)
    assert e.value.code == "LENGTH_OUT_OF_RANGE"
    with pytest.raises(AppError) as e:
        check_text(" ".join(["Il consiglio comunale ha approvato il bilancio dopo un lungo dibattito."] * 12))
    assert e.value.code == "NON_ENGLISH"


def test_user_text_id():
    a = from_text("Title", LONG, "https://www.Example.com/x")
    b = from_text("Title", LONG, "example.com")
    assert a.article_id == b.article_id and a.article_id.startswith("user-") and a.origin == "user_text" and a.url is None
    assert from_text("Other", LONG, "example.com").article_id != a.article_id
    with pytest.raises(AppError):
        from_text("t", LONG, "")


def test_rules(tool):
    an = Anonymizer(tool / "dataset" / "anonymizer.json")
    t = an.rules("Write to tips@known.com or see https://known.com/x. The Known reported; known-news.org too. "
                 "Daily life.", "www.known.com")
    assert "[EMAIL]" in t and "[URL]" in t and "[OUTLET] reported" in t and "Known" not in t
    # a new outlet whose name is a common word: only the capitalized form is replaced
    t = an.rules("The Daily said the daily figures were wrong.", "thedaily.com")
    assert t == "[OUTLET] said the daily figures were wrong."
    assert normalize_domain("HTTPS://www.Example.com/a") == "example.com"


def test_keep_span():
    text = "said John Smith and he said [OUTLET] Media"
    assert keep_span(text, 5, 15)                 # John Smith
    assert not keep_span(text, 20, 22)            # he
    assert not keep_span(text, 28, 42)            # "[OUTLET] Media": touches a placeholder
    assert keep_span(text, 37, 42)                # "Media" alone is a name (as in the pipeline)


def test_linear_tfidf_matches_sklearn(tmp_path):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    docs = [f"article {i} about {'taxes' if i % 2 else 'crime'} and the [OUTLET] report {i % 7}" for i in range(60)]
    y = np.arange(60) % 100
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode")
    X = v.fit_transform(docs)
    m = Ridge(alpha=1.0).fit(X, y)
    vocab = sorted(v.vocabulary_, key=v.vocabulary_.get)
    with gzip.open(tmp_path / "vocabulary.json.gz", "wt") as f:
        json.dump(vocab, f)
    np.savez_compressed(tmp_path / "arrays.npz", idf=v.idf_, coef=m.coef_, intercept=np.atleast_1d(m.intercept_))
    params = {k: v.get_params()[k] for k in ["ngram_range", "min_df", "max_df", "sublinear_tf", "strip_accents",
                                             "lowercase", "token_pattern", "max_features", "norm", "use_idf",
                                             "smooth_idf", "analyzer"]}
    (tmp_path / "model.json").write_text(json.dumps({"kind": "linear_tfidf", "parameters": params}))
    got = LinearTfidf(tmp_path)(docs)
    assert np.allclose(got, m.predict(X), atol=1e-9)
    params["analyzer"] = "callable"
    (tmp_path / "model.json").write_text(json.dumps({"kind": "linear_tfidf", "parameters": params}))
    with pytest.raises(ModelFileError):
        LinearTfidf(tmp_path)


def test_front_page_is_refused_article_is_not():
    """trafilatura puts one paragraph per line: a list of headlines is not prose, paragraphs of sentences are."""
    article = "\n".join(["Title of the article"] + [f"Paragraph {i}: " + "the council discussed the budget " * 4 + "today."
                                                      for i in range(6)])
    refuse_non_article_text("https://example.com/2026/a-b-c", b"<html></html>", article)
    front = "\n".join(f"Headline number {i} about politics today" for i in range(60))
    with pytest.raises(AppError) as e:
        refuse_non_article_text("https://example.com/", b"<html></html>", front)
    assert e.value.code == "NOT_AN_ARTICLE"
