"""Topic classifier + diverse selection tests using real category sets (no network)."""

from __future__ import annotations

from synth_mqm import topics

# Real enwiki category/description snapshots for the docs used in the v1 dataset (checked 2026-12-16).
FIXTURES = {
    "Audiology": {
        "title": "Audiology", "description": "Branch of science that studies hearing, balance, and related disorders",
        "categories": ["Acoustics", "Audiology", "Auditory system", "Hearing", "Medical specialties", "Otology", "Rehabilitation team"],
    },
    "Marginal cost": {
        "title": "Marginal cost", "description": "Cost added by producing one additional unit of a product or service",
        "categories": ["Costs", "Marginal concepts"],
    },
    "Bernardo O'Higgins National Park": {
        "title": "Bernardo O'Higgins National Park", "description": "National park in the Aysén and Magallanes regions of Chile",
        "categories": ["1969 establishments in Chile", "1969 in Chilean law", "IUCN Category II", "Magellanic subpolar forests",
                       "National parks of Chile", "Protected areas established in 1969", "Protected areas of Aysén Region",
                       "Protected areas of Magallanes Region"],
    },
    "Timothy Snyder": {
        "title": "Timothy Snyder", "description": "American historian (born 1969)",
        "categories": ["1969 births", "20th-century Quakers", "21st-century American historians",
                       "21st-century American male non-fiction writers", "American historians of the Holocaust", "American Quakers",
                       "Living people", "Historians of communism", "American male non-fiction writers"],
    },
    "Johan Harstad": {
        "title": "Johan Harstad", "description": "Norwegian author",
        "categories": ["1979 births", "21st-century Norwegian male novelists", "21st-century Norwegian novelists",
                       "Dobloug Prize winners", "Living people", "Norwegian dramatists and playwrights", "Writers from Stavanger"],
    },
}


def test_classifier_golden_topics():
    expected = {
        "Audiology": "Medicine & Health",
        "Marginal cost": "Business & economics",
        "Bernardo O'Higgins National Park": "Geography & environment",
        "Timothy Snyder": "History",
        "Johan Harstad": "Literature & writing",
    }
    for title, exp in expected.items():
        f = FIXTURES[title]
        cls = topics.classify_topics(f["title"], f["description"], f["categories"])
        assert cls["primary_topic"] == exp, (title, cls)
        assert cls["topics"][0]["topic"] == exp
        assert cls["topics"][0]["score"] > 0


def test_select_diverse_docs_one_per_topic(monkeypatch):
    docs = []
    for i, title in enumerate(FIXTURES):
        docs.append({
            "doc_id": f"doc{i}", "source_lang": "en", "target_lang": "is",
            "meta": {"sourceTitle": title, "targetTitle": title, "sourceURL": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"},
            "stats": {"source_words": 600 + i * 10}, "target_text": "x", "source_text": "y",
        })

    def fake_fetch(title, **kwargs):
        t = title.replace("_", " ")
        if t == "Not In Fixtures":
            raise topics.WikiPermanentError(f"page not found: {t!r}")
        if t not in FIXTURES:
            raise AssertionError(f"unexpected title {t!r}")
        return dict(FIXTURES[t], lang="en")

    monkeypatch.setattr(topics, "fetch_wikipedia_metadata", fake_fetch)
    monkeypatch.setattr(topics.time, "sleep", lambda *_: None)

    selected, info = topics.select_diverse_docs(docs, topics=topics.DEFAULT_TOPICS, cache_dir=None)
    assert info["unfilled_topics"] == []
    assert [d["topic"] for d in selected] == topics.DEFAULT_TOPICS
    assert [(d["meta"]["sourceTitle"], d["topic"]) for d in selected] == [
        ("Audiology", "Medicine & Health"),
        ("Marginal cost", "Business & economics"),
        ("Bernardo O'Higgins National Park", "Geography & environment"),
        ("Timothy Snyder", "History"),
        ("Johan Harstad", "Literature & writing"),
    ]
    # every selected doc has wiki metadata attached
    for d in selected:
        assert d["wiki"]["categories"] and d["wiki"]["primary_topic"] == d["topic"]

    # explicit doc_ids path still attaches topics but bypasses topic selection
    sel2, info2 = topics.select_diverse_docs(docs, topics=None, doc_ids=["doc0", "doc1"], cache_dir=None)
    assert [d["doc_id"] for d in sel2] == ["doc0", "doc1"]
    assert info2["mode"] == "doc_ids"

    # doc_ids only fetches metadata for the chosen documents (an unselected bad article cannot abort)
    extra = dict(docs[0], doc_id="doc_bad", meta={"sourceTitle": "Not In Fixtures", "targetTitle": "X"})
    sel3, _ = topics.select_diverse_docs(docs + [extra], topics=None, doc_ids=["doc0", "doc_bad"], cache_dir=None)
    assert [d["doc_id"] for d in sel3] == ["doc0", "doc_bad"]
    # missing article metadata degrades to topic Other with the error recorded, not a crashed build
    assert sel3[1]["topic"] == "Other" and "Not In Fixtures" in (sel3[1]["wiki"].get("error") or "")

    # duplicate requested topics are collapsed and capped by n_docs
    sel4, info4 = topics.select_diverse_docs(docs, topics=["History", "History"], n_docs=1, cache_dir=None)
    assert len(sel4) == 1 and info4["requested_topics"] == ["History"]

    # unknown topic -> ValueError
    import pytest
    with pytest.raises(ValueError):
        topics.select_diverse_docs(docs, topics=["Nonexistent topic"], cache_dir=None)
