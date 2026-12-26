"""Offline tests for the base-corpus pilot runner (mock MediaWiki, progress logging, checkpoints,
validator negative tests, and the checked-in pilot100 / master pilot configs).

No network access and no LLM calls: a fake ``requests``-like session serves langlinks + page
extracts; ``wikipages._sleep`` is patched to a no-op so retries/rate limiting are instant.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import requests

from synth_mqm import base_corpus as bc
from synth_mqm import wikipages
from synth_mqm.perturb import word_count

REPO_ROOT = Path(__file__).resolve().parents[1]
LANGS = ["en", "fr", "de", "pt", "es", "zh", "ja", "ru"]


# ------------------------------------------------------------------------------------------------
# Fake MediaWiki session
# ------------------------------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.headers: dict[str, str] = {}

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeWikiSession:
    """Serves ``prop=langlinks`` and ``prop=extracts|revisions`` from in-memory fixtures."""

    def __init__(
        self,
        langlinks: dict[str, dict[str, str]],
        pages: dict[tuple[str, str], dict[str, Any]],
        *,
        resolved: dict[str, str] | None = None,
        fail_from_call: int | None = None,
    ):
        self.langlinks = langlinks
        self.pages = pages
        self.resolved = resolved or {}
        self.fail_from_call = fail_from_call
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.headers: dict[str, str] = {}

    def get(self, url: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> FakeResponse:
        del timeout
        params = dict(params or {})
        self.calls.append((url, params))
        if self.fail_from_call is not None and len(self.calls) >= self.fail_from_call:
            raise requests.ConnectionError("simulated network failure")
        match = re.match(r"https://([a-z]+)\.wikipedia\.org/w/api\.php", url)
        assert match, url
        lang = match.group(1)
        title = str(params.get("titles"))
        prop = params.get("prop")
        if prop == "langlinks":
            requested_titles = title.split("|")
            if len(requested_titles) == 1:
                if title not in self.langlinks:
                    return FakeResponse({"query": {"pages": [{"title": title, "missing": True}]}})
                resolved = self.resolved.get(title, title)
                links = [{"lang": lg, "title": t} for lg, t in self.langlinks[title].items()]
                return FakeResponse({"query": {"pages": [{"title": resolved, "pageid": 100, "langlinks": links}]}})
            pages: list[dict[str, Any]] = []
            redirects: list[dict[str, str]] = []
            seen_resolved: set[str] = set()
            for req in requested_titles:
                if req not in self.langlinks:
                    pages.append({"title": req, "missing": True})
                    continue
                resolved = self.resolved.get(req, req)
                if resolved in seen_resolved:
                    continue
                seen_resolved.add(resolved)
                links = [{"lang": lg, "title": t} for lg, t in self.langlinks[req].items()]
                pages.append({"title": resolved, "pageid": 100, "langlinks": links})
                if resolved != req:
                    redirects.append({"from": req, "to": resolved})
            query: dict[str, Any] = {"pages": pages}
            if redirects:
                query["redirects"] = redirects
            return FakeResponse({"query": query})
        if prop == "extracts|revisions":
            page = self.pages.get((lang, title))
            if page is None or page.get("missing"):
                return FakeResponse({"query": {"pages": [{"title": title, "missing": True}]}})
            return FakeResponse({
                "query": {
                    "pages": [{
                        "title": page.get("resolved_title", title),
                        "pageid": page.get("pageid", 1000),
                        "extract": page.get("extract", ""),
                        "revisions": [{
                            "revid": page.get("revision_id", 5000),
                            "timestamp": page.get("timestamp", "2026-12-20T00:00:00Z"),
                        }],
                    }],
                },
            })
        raise AssertionError(f"unexpected MediaWiki request: {url} {params}")


def _text(title: str, lang: str, words: int = 140) -> str:
    fillers = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    marker = f"{title}_{lang}".replace(" ", "_")
    tokens = [marker] + [fillers[i % len(fillers)] for i in range(max(0, words - 1))]
    return " ".join(tokens) + "."


def make_wiki(
    topics: dict[str, list[str]],
    *,
    missing_langlink: dict[str, str] | None = None,
    short_pages: dict[str, tuple[str, int]] | None = None,
    resolved: dict[str, str] | None = None,
    words: int = 140,
    fail_from_call: int | None = None,
) -> FakeWikiSession:
    missing_langlink = missing_langlink or {}
    short_pages = short_pages or {}
    resolved = resolved or {}
    langlinks: dict[str, dict[str, str]] = {}
    pages: dict[tuple[str, str], dict[str, Any]] = {}
    rev = 700000
    for titles in topics.values():
        for title in titles:
            resolved_title = resolved.get(title, title)
            ll = {lg: (resolved_title if lg == "en" else f"{resolved_title} [{lg}]") for lg in LANGS}
            if title in missing_langlink:
                ll.pop(missing_langlink[title], None)
            langlinks[title] = ll
            page_titles = {lg: (resolved_title if lg == "en" else f"{resolved_title} [{lg}]") for lg in LANGS}
            for lg, page_title in page_titles.items():
                rev += 1
                word_n = words
                if title in short_pages and short_pages[title][0] == lg:
                    word_n = short_pages[title][1]
                pages[(lg, page_title)] = {
                    "extract": _text(resolved_title, lg, word_n), "revision_id": rev,
                    "timestamp": "2026-12-20T00:00:00Z", "pageid": rev, "resolved_title": page_title,
                }
    return FakeWikiSession(langlinks, pages, resolved=resolved, fail_from_call=fail_from_call)


def make_cfg(topics: dict[str, list[str]], *, per_topic: int, langs: list[str] | None = None, **acq: Any) -> dict[str, Any]:
    langs = list(langs or LANGS)
    raw: dict[str, Any] = {
        "name": "unit-pilot",
        "seed": 13,
        "languages": langs,
        "target_anchors": per_topic * len(topics),
        "per_topic": per_topic,
        "topics": topics,
        "acquisition": {
            "source": "wikipedia_pages", "fetch_missing": True, "min_words": 100, "max_words": 26000,
            "min_interval_sec": 0.0, "user_agent": "synth-mqm-test/0.1", **acq,
        },
        "paths": {
            "output_dir": "out/pilot", "raw_cache_dir": "cache/raw", "log_dir": "cache/logs",
            "checkpoint_dir": "cache/ckpt",
        },
        "logging": {"heartbeat_sec": 15.0},
        "seed_source": {"type": "test_fixture", "reference": "offline fake MediaWiki pages"},
    }
    return bc.validate_base_config(raw)


def _run(cfg: dict[str, Any], root: Path, session: Any, **kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("start_ticker", False)
    kwargs.setdefault("echo", False)
    return bc.run_base_corpus(cfg, root=root, session=session, **kwargs)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wikipages, "_sleep", lambda _seconds: None)


# ------------------------------------------------------------------------------------------------
# Config / plan / paths
# ------------------------------------------------------------------------------------------------


def test_checked_in_pilot100_config_and_plan():
    cfg = bc.load_base_config(Path(__file__).parent / "fixtures" / "legacy_configs" / "pilot100.json")
    assert cfg["name"] == "pilot100"
    assert cfg["languages"] == LANGS
    assert cfg["target_anchors"] == 100
    assert cfg["per_topic"] == 10
    assert cfg["acquisition"]["min_words"] == 100
    assert cfg["acquisition"]["max_words"] == 26000
    assert 0 < cfg["logging"]["heartbeat_sec"] <= 30
    assert cfg["seed_source"]["type"] == "curated_topic_balanced_pool"
    topics = cfg["topics"]
    assert len(topics) == 10
    assert all(len(v) == 20 for v in topics.values())
    all_titles = [t for v in topics.values() for t in v]
    assert len(all_titles) == 200 and len(set(all_titles)) == 200
    quotas = bc.topic_quotas(cfg)
    assert sum(quotas.values()) == 100 and all(q == 10 for q in quotas.values())
    plan, duplicates = bc.build_candidate_plan(cfg)
    assert duplicates == []
    assert len(plan) == 200
    assert len({c["title"] for c in plan}) == 200
    assert [c["candidate_index"] for c in plan] == list(range(1, 201))
    # round-robin: first 10 candidates cover all 10 topics once
    assert len({c["topic"] for c in plan[:10]}) == 10
    assert [c["round"] for c in plan[:12]] == [1] * 10 + [2, 2]
    assert len(bc.compute_pool_hash(cfg, plan)) == 64
    # default paths of the pilot config
    paths = bc.resolve_paths(cfg)
    assert paths["output_dir"] == (REPO_ROOT / "data" / "base_corpus" / "pilot100").resolve()
    assert paths["progress_file"].name == "progress.jsonl"
    assert paths["console_log"].name == "console.log"
    assert paths["stage_dir"].name == "stages"


def test_config_plan_dedupes_duplicates_and_derives_balanced_quotas():
    raw = {
        "name": "dedupe",
        "languages": ["en", "fr"],
        "target_anchors": 5,
        "topics": {"A": ["One", "Two", "One"], "B": ["Three", "One", "Four", "Five"], "C": ["Six"]},
    }
    cfg = bc.validate_base_config(raw)
    quotas = bc.topic_quotas(cfg)
    assert quotas == {"A": 2, "B": 2, "C": 1}
    plan, dupes = bc.build_candidate_plan(cfg)
    assert [(d["topic"], d["title"], d["first_topic"]) for d in dupes] == [("A", "One", "A"), ("B", "One", "A")]
    # round-robin: round 1 = One, Three, Six; round 2 = Two, Four; round 3 = Five
    assert [c["title"] for c in plan] == ["One", "Three", "Six", "Two", "Four", "Five"]
    assert len(plan) == 6
    assert sum(c["topic_quota"] for c in plan if c["round"] == 1) == 5


def test_config_validation_errors(tmp_path: Path):
    base: dict[str, Any] = {
        "name": "x", "languages": ["en", "fr"], "target_anchors": 2, "per_topic": 1,
        "topics": {"A": ["One"], "B": ["Two"]},
    }
    with pytest.raises(ValueError, match="at least|include 'en'"):
        bc.validate_base_config({**base, "languages": ["fr", "de"]})
    with pytest.raises(ValueError, match="duplicate language"):
        bc.validate_base_config({**base, "languages": ["en", "fr", "fr"]})
    with pytest.raises(ValueError, match="per_topic"):
        bc.validate_base_config({**base, "per_topic": 2})
    with pytest.raises(ValueError, match="target_anchors"):
        bc.validate_base_config({**base, "target_anchors": 0})
    with pytest.raises(ValueError, match="heartbeat_sec"):
        bc.validate_base_config({**base, "logging": {"heartbeat_sec": 60}})
    with pytest.raises(ValueError, match="heartbeat_sec"):
        bc.validate_base_config({**base, "logging": {"heartbeat_sec": 0}})
    with pytest.raises(ValueError, match="unknown acquisition"):
        bc.validate_base_config({**base, "acquisition": {"bogus": True}})
    with pytest.raises(ValueError, match="max_words"):
        bc.validate_base_config({**base, "acquisition": {"min_words": 100, "max_words": 50}})
    with pytest.raises(ValueError, match="source"):
        bc.validate_base_config({**base, "acquisition": {"source": "cx"}})
    with pytest.raises(ValueError, match="batched_langlinks"):
        bc.validate_base_config({**base, "acquisition": {"batched_langlinks": "yes"}})
    with pytest.raises(ValueError, match="non-empty"):
        bc.validate_base_config({**base, "topics": {"A": []}})
    dup_path = tmp_path / "dup.json"
    dup_path.write_text('{"name": "a", "name": "b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        bc.load_base_config(dup_path)
    with pytest.raises(ValueError, match="not found"):
        bc.load_base_config(tmp_path / "missing.json")


def test_resolve_paths_overrides(tmp_path: Path):
    cfg = make_cfg({"A": ["One"]}, per_topic=1)
    p = bc.resolve_paths(
        cfg, root=tmp_path, log_dir=tmp_path / "custom-logs",
        progress_file=tmp_path / "p.jsonl", output_dir="rel-out",
    )
    assert p["output_dir"] == (Path.cwd() / "rel-out").resolve()
    assert p["log_dir"] == (tmp_path / "custom-logs").resolve()
    assert p["progress_file"] == (tmp_path / "p.jsonl").resolve()
    assert p["console_log"] == (tmp_path / "custom-logs" / "console.log").resolve()
    assert p["stage_dir"] == (tmp_path / "custom-logs" / "stages").resolve()
    assert p["raw_cache_dir"] == (tmp_path / "cache" / "raw").resolve()
    assert p["checkpoint_dir"] == (tmp_path / "cache" / "ckpt").resolve()


def test_compute_eta():
    assert bc.compute_eta(10.0, 0, 100) is None
    assert bc.compute_eta(10.0, 100, 100) == 0.0
    assert bc.compute_eta(20.0, 10, 100) == 180.0
    assert bc.compute_eta(20.0, 7, 100) == round(20.0 / 7 * 93, 1)


# ------------------------------------------------------------------------------------------------
# Progress logging
# ------------------------------------------------------------------------------------------------


def test_progress_jsonl_console_stages_and_heartbeat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # A dummy secret in the environment must never appear in logs (the logger never reads env).
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-must-not-leak")
    prog_path = tmp_path / "logs" / "progress.jsonl"
    console_path = tmp_path / "logs" / "console.log"
    stage_dir = tmp_path / "logs" / "stages"
    stream = io.StringIO()
    prog = bc.PilotProgress(
        jsonl_path=prog_path, console_log_path=console_path, stage_dir=stage_dir,
        echo=True, stream=stream, heartbeat_sec=0.05, start_ticker=True, run_id="run-test",
    )
    try:
        prog.emit("init", "session_start", target=4, cost_usd=0.0, llm_calls=0, budget_usd=0.0)
        prog.emit(
            "acquire", "candidate_accept", anchor_index=1, anchor_target=4, doc_index=8, doc_target=32,
            accepted=1, target=4, percent=25.0, eta_sec=12.5, failures=0, topic="History", title="Coffee",
            elapsed_sec=0.0,
        )
        # Idle longer than the heartbeat interval -> ticker writes a heartbeat with copied fields.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            recs = _read_jsonl(prog_path)
            if any(r["event"] == "heartbeat" for r in recs):
                break
            time.sleep(0.02)
        prog.emit("acquire", "candidate_reject", anchor_index=2, title="Café", reasons={"ja": "missing_langlink"})
    finally:
        prog.close()

    recs = _read_jsonl(prog_path)
    events = [r["event"] for r in recs]
    assert events[0] == "session_start" and "candidate_accept" in events and "heartbeat" in events
    assert "candidate_reject" in events
    for rec in recs:
        assert rec["schema_version"] == bc.PROGRESS_SCHEMA_VERSION
        assert rec["run_id"] == "run-test"
        assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", rec["ts"])
        assert "stage" in rec and "event" in rec and isinstance(rec["elapsed_sec"], (int, float))
    accept = next(r for r in recs if r["event"] == "candidate_accept")
    assert accept["stage"] == "acquire"
    for key in ("anchor_index", "anchor_target", "doc_index", "doc_target", "accepted", "target", "percent", "eta_sec", "failures"):
        assert key in accept
    hb = next(r for r in recs if r["event"] == "heartbeat")
    assert hb["stage"] == "acquire" and hb["last_event"] in ("candidate_accept", "candidate_reject")
    assert hb["since_last_event_sec"] >= 0.04
    assert hb.get("accepted") == 1 and hb.get("doc_index") == 8 and hb.get("percent") == 25.0

    console_lines = console_path.read_text(encoding="utf-8").splitlines()
    assert len(console_lines) == len(recs)
    assert console_lines == stream.getvalue().splitlines()
    assert re.match(
        r"^\[\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z\] \[\+\d+\.\ds\] \[acquire\] candidate_accept ",
        console_lines[1],
    )
    assert "anchor_index=1" in console_lines[1] and "percent=25" in console_lines[1] and "eta_sec=12.5" in console_lines[1]
    assert "failures=0" in console_lines[1]
    # heartbeat line is echoed too
    assert any("] [acquire] heartbeat: still running" in line for line in console_lines)
    # per-stage JSONL logs
    stage_files = sorted(p.name for p in stage_dir.iterdir())
    assert stage_files == ["acquire.jsonl", "init.jsonl"]
    assert len(_read_jsonl(stage_dir / "acquire.jsonl")) == 3
    assert len(_read_jsonl(stage_dir / "init.jsonl")) == 1
    # no secrets anywhere
    blob = prog_path.read_text(encoding="utf-8") + console_path.read_text(encoding="utf-8") + stream.getvalue()
    assert "sk-test-secret" not in blob and "OPENAI_API_KEY" not in blob


def test_console_ascii_safe_for_legacy_stream(tmp_path: Path):
    class AsciiStream(io.StringIO):
        encoding = "ascii"

    stream = AsciiStream()
    prog = bc.PilotProgress(jsonl_path=tmp_path / "p.jsonl", echo=True, stream=stream, heartbeat_sec=0.0, start_ticker=False)
    prog.emit("acquire", "candidate_accept", title="Galápagos — 日本")
    prog.close()
    assert "Gal\\xe1pagos \\u2014 \\u65e5\\u672c" in stream.getvalue()
    rec = _read_jsonl(tmp_path / "p.jsonl")[0]
    assert rec["title"] == "Galápagos — 日本"  # JSONL keeps UTF-8


# ------------------------------------------------------------------------------------------------
# Full mocked pipeline, resume, interruption, duplicates, validator
# ------------------------------------------------------------------------------------------------

TOPICS = {
    "Topic A": ["Alpha One", "Alpha Two", "Alpha Three"],
    "Topic B": ["Beta One", "Beta Two", "Beta Three"],
}


def _full_cfg(**acq: Any) -> dict[str, Any]:
    return make_cfg(TOPICS, per_topic=2, **acq)


def _full_wiki(**kwargs: Any) -> FakeWikiSession:
    return make_wiki(TOPICS, missing_langlink={"Alpha One": "ja"}, short_pages={"Beta One": ("de", 2)}, **kwargs)


def test_full_pipeline_offline_mock_outputs_and_logs(tmp_path: Path):
    cfg = _full_cfg()
    wiki = _full_wiki()
    stream = io.StringIO()
    res = _run(cfg, tmp_path, wiki, echo=True, stream=stream)
    assert res["status"] == "complete" and res["complete"] is True
    assert res["validation"]["ok"] is True, res["validation"]["errors"]
    assert res["anchors"] == 4 and res["documents"] == 32
    assert res["attempts"] == 6 and res["rejected"] == 2 and res["failures"] == 0
    assert res["attempts_this_run"] == 6 and res["checkpoint_hits"] == 0 and res["checkpoint_saves"] == 6
    assert res["remaining_needed_by_topic"] == {"Topic A": 0, "Topic B": 0}
    assert res["unattempted_candidates"] == 0

    out = tmp_path / "out" / "pilot"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == bc.SCHEMA_VERSION
    assert manifest["status"] == "complete" and manifest["complete"] is True
    assert manifest["llm_calls"] == 0 and manifest["paid_api_calls"] == 0 and manifest["cost_usd"] == 0.0
    assert manifest["target"]["anchors"] == 4 and manifest["target"]["documents"] == 32
    assert manifest["counts"]["anchors"] == 4 and manifest["counts"]["documents"] == 32
    assert manifest["counts"]["by_language"]["ja"]["docs"] == 4
    assert set(manifest["counts"]["by_language"]) == set(LANGS)
    assert {t: v["anchors"] for t, v in manifest["counts"]["by_topic"].items()} == {"Topic A": 2, "Topic B": 2}
    assert manifest["attrition"]["attempted"] == 6 and manifest["attrition"]["accepted"] == 4
    assert manifest["attrition"]["rejected"] == 2 and manifest["attrition"]["errors"] == 0
    assert manifest["attrition"]["by_reason"] == {"missing_langlink": 1, "too_short": 1}
    assert manifest["selection"]["accepted_by_topic"] == {"Topic A": 2, "Topic B": 2}
    assert manifest["selection"]["unfilled_topics"] == []
    assert manifest["selection"]["remaining_needed_by_topic"] == {"Topic A": 0, "Topic B": 0}
    assert [r["title"] for r in manifest["rejected"]] == ["Alpha One", "Beta One"]
    assert manifest["rejected"][0]["reasons"] == {"ja": "missing_langlink"}
    assert manifest["rejected"][1]["reasons"] == {"de": "too_short:2<100"}
    assert [a["source_title"] for a in manifest["selection"]["selected_anchors"]] == [
        "Alpha Two", "Beta Two", "Alpha Three", "Beta Three",
    ]
    assert manifest["acquisition"]["stats_this_run"]["http_requests"] == len(wiki.calls)
    assert manifest["acquisition"]["stats_this_run"]["http_errors"] == 0
    assert manifest["files"]["anchors.jsonl"]["rows"] == 4
    assert manifest["files"]["documents.jsonl"]["rows"] == 32
    assert set(manifest["files"]) == {"anchors.jsonl", "documents.jsonl", "README.md", "REPORT.md", "LICENSE-DATA.md"}
    assert manifest["validation"]["ok"] is True
    assert manifest["paths"]["output_dir"] == "out/pilot"
    assert manifest["run"]["resumed"] is False

    # rows: 8 languages per anchor, unique ids/titles, attribution, stats, filters
    docs = _read_jsonl(out / "documents.jsonl")
    anchors = _read_jsonl(out / "anchors.jsonl")
    assert len(docs) == 32 and len(anchors) == 4
    assert [d["doc_index"] for d in docs] == list(range(1, 33))
    assert len({d["doc_id"] for d in docs}) == 32
    for anchor in anchors:
        assert anchor["languages"] == LANGS and anchor["missing_languages"] == []
        assert len(anchor["doc_ids"]) == 8 and anchor["license"] == bc.LICENSE_NAME
        assert anchor["en_url"].startswith("https://en.wikipedia.org/wiki/")
        assert isinstance(anchor["en_revision_id"], int) and anchor["en_revision_id"] > 0
        anchor_docs = [d for d in docs if d["anchor_id"] == anchor["anchor_id"]]
        assert sorted(d["lang"] for d in anchor_docs) == sorted(LANGS)
    for lang in LANGS:
        lang_docs = [d for d in docs if d["lang"] == lang]
        assert len(lang_docs) == 4
        assert len({d["title"] for d in lang_docs}) == 4
    for doc in docs:
        assert set(doc) == set(bc.DOC_FIELDS)
        assert doc["stats"]["words"] == word_count(doc["text"]) >= 100
        assert doc["stats"]["chars"] == len(doc["text"])
        assert doc["url"].startswith(f"https://{doc['lang']}.wikipedia.org/wiki/")
        assert isinstance(doc["revision_id"], int) and doc["revision_id"] > 0
        assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", doc["timestamp"])
        assert doc["is_anchor_lang"] is (doc["lang"] == "en")
        assert doc["license"] == bc.LICENSE_NAME
        # no perturbed / LLM fields or annotations
        assert "annotations" not in doc and "perturbation" not in doc and "errors" not in doc
    # no perturbed/LLM artifacts
    assert sorted(p.name for p in out.iterdir()) == [
        "LICENSE-DATA.md", "README.md", "REPORT.md", "anchors.jsonl", "documents.jsonl", "manifest.json",
    ]
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "Status:** `complete`" in report and "Alpha One" in report and "missing_langlink" in report
    assert "run_base_corpus" in readme and "progress.jsonl" in readme
    assert "not an input to `main.py`" in readme
    assert manifest["files"]["documents.jsonl"]["sha256"] in report

    # progress logs + per-stage logs
    logs = tmp_path / "cache" / "logs"
    recs = _read_jsonl(logs / "progress.jsonl")
    events = [r["event"] for r in recs]
    for ev in ("session_start", "stage_start", "candidate_start", "lang_done", "candidate_accept", "candidate_reject",
               "stage_done", "run_complete"):
        assert ev in events, ev
    assert events.count("candidate_start") == 6
    # Alpha One: 1 skipped missing-langlink event; Beta One: en, fr, de (short-circuits at de);
    # 4 accepted candidates x 8 languages.
    assert events.count("lang_done") == 1 + 3 + 4 * 8
    assert events.count("candidate_accept") == 4 and events.count("candidate_reject") == 2
    for rec in recs:
        assert "ts" in rec and "stage" in rec and "elapsed_sec" in rec and "run_id" in rec
    accept_recs = [r for r in recs if r["event"] == "candidate_accept"]
    assert [r["anchor_index"] for r in accept_recs] == [1, 2, 3, 4]
    assert [r["doc_index"] for r in accept_recs] == [8, 16, 24, 32]
    assert accept_recs[-1]["percent"] == 100.0 and accept_recs[-1]["percent_docs"] == 100.0
    assert accept_recs[-1]["eta_sec"] == 0.0 and accept_recs[-1]["accepted"] == 4
    assert [r["title"] for r in recs if r["event"] == "candidate_reject"] == ["Alpha One", "Beta One"]
    assert accept_recs[1]["eta_sec"] is not None
    # lang_done fields
    lang_recs = [r for r in recs if r["event"] == "lang_done"]
    assert {r["lang"] for r in lang_recs} == set(LANGS)
    assert all("candidate_index" in r and "anchor_index" in r and "doc_index" in r and "lang_index" in r for r in lang_recs)
    skipped = [r for r in lang_recs if r.get("skipped")]
    assert len(skipped) == 1 and skipped[0]["lang"] == "ja" and skipped[0]["reason"] == "missing_langlink"
    failed = [r for r in lang_recs if r["outcome"] == "rejected" and not r.get("skipped")]
    assert len(failed) == 1 and failed[0]["lang"] == "de" and failed[0]["reason"] == "too_short:2<100"
    assert all(r["outcome"] == "ok" for r in lang_recs if r["outcome"] == "ok")
    # per-stage logs
    stages = sorted(p.stem for p in (logs / "stages").glob("*.jsonl"))
    assert stages == ["acquire", "done", "init", "validate", "write"]  # batched_langlinks defaults to False
    assert (logs / "console.log").read_text(encoding="utf-8").splitlines() == stream.getvalue().splitlines()
    final = recs[-1]
    assert final["event"] == "run_complete" and final["status"] == "complete"
    assert final["manifest_sha256"] == res["manifest_sha256"]
    assert final["cost_usd"] == 0.0 and final["llm_calls"] == 0 and final["paid_api_calls"] == 0
    assert final["accepted"] == 4 and final["docs"] == 32
    # cache/checkpoint dirs populated
    assert len(list((tmp_path / "cache" / "ckpt").rglob("*.json"))) == 6
    assert (tmp_path / "cache" / "raw" / "_langlinks").is_dir()


def test_resume_reuses_checkpoints_and_is_byte_stable(tmp_path: Path):
    cfg = _full_cfg()
    wiki1 = _full_wiki()
    _run(cfg, tmp_path, wiki1)
    out = tmp_path / "out" / "pilot"
    docs1 = _read_jsonl(out / "documents.jsonl")
    anchors1 = _read_jsonl(out / "anchors.jsonl")
    calls_after_first = len(wiki1.calls)
    progress_path = tmp_path / "cache" / "logs" / "progress.jsonl"
    sessions_after_first = len(_read_jsonl(progress_path))

    wiki2 = _full_wiki()
    res2 = _run(cfg, tmp_path, wiki2)
    assert res2["status"] == "complete" and res2["validation"]["ok"] is True
    assert res2["checkpoint_hits"] == 6 and res2["attempts_this_run"] == 0 and res2["checkpoint_saves"] == 0
    assert wiki2.calls == []  # no HTTP at all on resume
    assert len(wiki1.calls) == calls_after_first
    docs2 = _read_jsonl(out / "documents.jsonl")
    anchors2 = _read_jsonl(out / "anchors.jsonl")
    assert docs2 == docs1 and anchors2 == anchors1
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["run"]["resumed"] is True
    assert manifest["run"]["checkpoint_hits_this_run"] == 6 and manifest["run"]["attempts_this_run"] == 0
    assert manifest["acquisition"]["stats_this_run"]["http_requests"] == 0
    assert manifest["acquisition"]["totals"]["attempted"] == 6
    new_recs = _read_jsonl(progress_path)[sessions_after_first:]
    assert new_recs[0]["event"] == "session_start"
    replayed = [r for r in new_recs if r["event"] in ("candidate_accept", "candidate_reject")]
    assert len(replayed) == 6 and all(r["checkpoint_hit"] is True for r in replayed)
    assert not any(r["event"] == "candidate_start" for r in new_recs)

    # --refresh-pages bypasses checkpoints (and raw cache), re-fetching every candidate
    wiki3 = _full_wiki()
    res3 = _run(cfg, tmp_path, wiki3, refresh=True)
    assert res3["status"] == "complete" and res3["checkpoint_hits"] == 0
    assert res3["attempts_this_run"] == 6 and len(wiki3.calls) > 0
    assert [d["doc_id"] for d in _read_jsonl(out / "documents.jsonl")] == [d["doc_id"] for d in docs1]


def test_interrupted_run_is_resume_safe(tmp_path: Path):
    cfg = _full_cfg()
    # Calls: 1 Alpha One langlinks (missing ja -> rejected); 2 Beta One langlinks; 3 en, 4 fr,
    # 5 de (too short -> rejected, short-circuit); 6 Alpha Two langlinks; 7 en, 8 fr, 9 de, 10 pt;
    # 11 es.. retries fail during Alpha Two's es page.
    failing = _full_wiki(fail_from_call=11)
    res_bad = _run(cfg, tmp_path, failing)
    assert res_bad["status"] == "error" and res_bad["complete"] is False
    assert res_bad["failures"] == 1 and res_bad["rejected"] == 2 and res_bad["anchors"] == 0
    assert res_bad["validation"]["ok"] is True  # structural checks pass with require_complete=False
    out = tmp_path / "out" / "pilot"
    manifest_bad = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_bad["status"] == "error" and manifest_bad["complete"] is False
    assert manifest_bad["failures"][0]["title"] == "Alpha Two"
    assert manifest_bad["selection"]["remaining_needed_by_topic"] == {"Topic A": 2, "Topic B": 2}
    assert len(manifest_bad["selection"]["unattempted_candidates"]) == 3
    assert manifest_bad["validation"]["ok"] is True
    # default validator requires completeness -> must reject the incomplete folder
    strict = bc.validate_base_corpus(out, require_complete=True)
    assert strict["ok"] is False and any("corpus_complete" in e for e in strict["errors"])
    loose = bc.validate_base_corpus(out, require_complete=False)
    assert loose["ok"] is True, loose["errors"]
    # transient error candidate was NOT checkpointed
    ckpts = list((tmp_path / "cache" / "ckpt").rglob("*.json"))
    assert len(ckpts) == 2
    recs_bad = _read_jsonl(tmp_path / "cache" / "logs" / "progress.jsonl")
    assert any(r["event"] == "candidate_error" for r in recs_bad)
    assert recs_bad[-1]["event"] == "run_error"

    wiki_ok = _full_wiki()
    res_ok = _run(cfg, tmp_path, wiki_ok)
    assert res_ok["status"] == "complete" and res_ok["validation"]["ok"] is True
    assert res_ok["checkpoint_hits"] == 2 and res_ok["attempts_this_run"] == 4
    assert res_ok["anchors"] == 4 and res_ok["documents"] == 32
    manifest_ok = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_ok["run"]["resumed"] is True
    assert manifest_ok["attrition"]["rejected"] == 2 and manifest_ok["failures"] == []
    assert manifest_ok["selection"]["remaining_needed_by_topic"] == {"Topic A": 0, "Topic B": 0}
    # compare with a clean run in a separate root
    clean_root = tmp_path / "clean"
    res_clean = _run(cfg, clean_root, _full_wiki())
    assert res_clean["status"] == "complete"
    docs_resumed = _read_jsonl(out / "documents.jsonl")
    docs_clean = _read_jsonl(clean_root / "out" / "pilot" / "documents.jsonl")

    def key(d: dict[str, Any]) -> tuple[Any, ...]:
        return (d["doc_id"], d["anchor_index"], d["doc_index"], d["title"], d["revision_id"], d["text"], d["stats"])

    assert [key(d) for d in docs_resumed] == [key(d) for d in docs_clean]
    assert _read_jsonl(out / "anchors.jsonl") == _read_jsonl(clean_root / "out" / "pilot" / "anchors.jsonl")


def test_duplicate_resolved_title_is_rejected(tmp_path: Path):
    topics = {"Only": ["First Article", "Alias Article", "Third Article"]}
    cfg = make_cfg(topics, per_topic=2)
    wiki = make_wiki(
        topics, resolved={"Alias Article": "First Article"},
        # Alias langlinks resolve to First Article's pages/titles
    )
    # make_wiki keyed Alias's pages under its resolved title and langlinks for Alias were built
    # from the resolved title, so the second candidate passes page validation and is rejected by
    # the duplicate-title guard in the runner.
    # round 1: First accepted, Alias rejected (duplicate), Third accepted -> quota 2 reached.
    res = _run(cfg, tmp_path, wiki)
    assert res["status"] == "complete" and res["validation"]["ok"] is True
    assert res["anchors"] == 2 and res["rejected"] == 1
    manifest = json.loads((tmp_path / "out" / "pilot" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["rejected"][0]["title"] == "Alias Article"
    assert manifest["rejected"][0]["reasons"] == {"en": "duplicate_resolved_title"}
    assert [a["source_title"] for a in manifest["selection"]["selected_anchors"]] == ["First Article", "Third Article"]
    assert manifest["selection"]["unattempted_candidates"] == []


def test_exhausted_pool_marks_incomplete_without_fake_docs(tmp_path: Path):
    topics = {"Only": ["Short One"]}
    cfg = make_cfg(topics, per_topic=2)
    wiki = make_wiki(topics, short_pages={"Short One": ("fr", 5)})
    res = _run(cfg, tmp_path, wiki)
    assert res["status"] == "incomplete" and res["complete"] is False
    assert res["anchors"] == 0 and res["documents"] == 0 and res["rejected"] == 1
    assert res["remaining_needed_by_topic"] == {"Only": 2}
    out = tmp_path / "out" / "pilot"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["selection"]["unfilled_topics"] == ["Only"]
    assert manifest["rejected"][0]["reasons"] == {"fr": "too_short:5<100"}
    assert _read_jsonl(out / "documents.jsonl") == [] and _read_jsonl(out / "anchors.jsonl") == []
    assert bc.validate_base_corpus(out, require_complete=False)["ok"] is True
    assert bc.validate_base_corpus(out, require_complete=True)["ok"] is False


def test_missing_en_page_and_missing_langlink_rejections(tmp_path: Path):
    topics = {"T": ["Ghost Page", "No Russian"]}
    cfg = make_cfg(topics, per_topic=1)
    wiki = make_wiki(topics, missing_langlink={"No Russian": "ru"})
    # make "Ghost Page" missing on enwiki by removing its langlinks entry
    del wiki.langlinks["Ghost Page"]
    res = _run(cfg, tmp_path, wiki)
    assert res["status"] == "incomplete" and res["rejected"] == 2 and res["anchors"] == 0
    manifest = json.loads((tmp_path / "out" / "pilot" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["rejected"][0]["reasons"] == {"en": "missing_en_page"}
    assert manifest["rejected"][1]["reasons"] == {"ru": "missing_langlink"}
    assert manifest["failures"] == []


def test_validator_detects_tampering(tmp_path: Path):
    cfg = _full_cfg()
    res = _run(cfg, tmp_path, _full_wiki())
    assert res["validation"]["ok"] is True
    good = tmp_path / "out" / "pilot"

    def fresh(name: str) -> Path:
        dst = tmp_path / "tamper" / name
        shutil.copytree(good, dst)
        return dst

    # 1. unexpected perturbed/LLM file
    d = fresh("extra_file")
    (d / "candidates.jsonl").write_text('{"candidate_kind": "perturbed"}\n', encoding="utf-8")
    r = bc.validate_base_corpus(d)
    assert not r["ok"] and any("no_unexpected_files" in e for e in r["errors"])

    # 2. document text edited without updating manifest -> hash + stats errors
    d = fresh("text_edit")
    docs = _read_jsonl(d / "documents.jsonl")
    docs[0]["text"] += " tampered"
    (d / "documents.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in docs), encoding="utf-8")
    r = bc.validate_base_corpus(d)
    assert not r["ok"]
    assert any("file:documents.jsonl" in e for e in r["errors"])
    assert any("document_fields" in e for e in r["errors"])

    # 3. extra perturbed field in a document row
    d = fresh("extra_field")
    docs = _read_jsonl(d / "documents.jsonl")
    docs[0]["perturbation"] = "char_typo"
    (d / "documents.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in docs), encoding="utf-8")
    r = bc.validate_base_corpus(d)
    assert not r["ok"] and any("document_fields" in e and "perturbation" in e for e in r["errors"])
    assert any("file:documents.jsonl" in e for e in r["errors"])

    # 4. missing one language document
    d = fresh("missing_lang")
    docs = _read_jsonl(d / "documents.jsonl")
    docs = [x for x in docs if not (x["anchor_id"] == docs[0]["anchor_id"] and x["lang"] == "ja")]
    (d / "documents.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in docs), encoding="utf-8")
    r = bc.validate_base_corpus(d)
    assert not r["ok"] and any("all_languages_per_anchor" in e for e in r["errors"])

    # 5. manifest claims LLM calls / nonzero cost
    d = fresh("llm_cost")
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    m["llm_calls"] = 3
    m["cost_usd"] = 0.5
    (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    r = bc.validate_base_corpus(d)
    assert not r["ok"] and any("no_llm_calls" in e for e in r["errors"]) and any("zero_cost" in e for e in r["errors"])

    # 6. manifest counts tampered
    d = fresh("counts")
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    m["counts"]["by_language"]["ja"]["words_total"] += 1
    m["counts"]["anchors"] = 5
    (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    r = bc.validate_base_corpus(d)
    assert not r["ok"]
    assert any("by_language_stats" in e for e in r["errors"]) and any("counts_anchors" in e for e in r["errors"])

    # 7. complete flag / status inconsistency
    d = fresh("incomplete_flag")
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    m["complete"] = False
    (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    r = bc.validate_base_corpus(d)
    assert not r["ok"] and any("status_matches_complete" in e for e in r["errors"])

    # 8. manifest deleted
    d = fresh("no_manifest")
    (d / "manifest.json").unlink()
    r = bc.validate_base_corpus(d)
    assert not r["ok"] and any("manifest.json missing" in e for e in r["errors"])

    # 9. the untouched copy still validates
    assert bc.validate_base_corpus(fresh("pristine"))["ok"] is True


def test_validator_cli_json(tmp_path: Path):
    cfg = _full_cfg()
    res = _run(cfg, tmp_path, _full_wiki())
    out = tmp_path / "out" / "pilot"
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "validate_base_corpus.py"), str(out), "--json"],
        capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["summary"]["anchors"] == 4 and payload["summary"]["documents"] == 32
    assert payload["summary"]["manifest_sha256"] == res["manifest_sha256"]
    bad_copy = tmp_path / "bad"
    shutil.copytree(out, bad_copy)
    (bad_copy / "triplets.jsonl").write_text("{}\n", encoding="utf-8")
    proc2 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "validate_base_corpus.py"), str(bad_copy)],
        capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert proc2.returncode == 1 and "VALIDATION FAILED" in proc2.stdout


# ------------------------------------------------------------------------------------------------
# Batched langlinks prefetch (multi-title MediaWiki query, continuation/redirects, fallback)
# ------------------------------------------------------------------------------------------------


class _ContinuationFake:
    """Multi-title langlinks fixture with synthetic continuation and a redirect."""

    def __init__(self, titles: list[str]):
        self.titles = titles
        self.resolved = {titles[1]: titles[0]}
        self.missing = {titles[2]}
        self.calls: list[dict[str, Any]] = []
        self._chunk: list[str] | None = None
        self._part = 0
        self.headers: dict[str, str] = {}

    def _page(self, idx: int, title: str, langs: list[str], redirects: list[dict[str, str]]) -> dict[str, Any]:
        if title in self.missing:
            return {"title": title, "missing": True}
        resolved = self.resolved.get(title, title)
        if resolved != title:
            redirects.append({"from": title, "to": resolved})
        links = [{"lang": lg, "title": f"{resolved} [{lg}]"} for lg in langs]
        return {"title": resolved, "pageid": 900 + idx, "langlinks": links}

    def get(self, url: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> FakeResponse:
        del timeout
        params = dict(params or {})
        assert params.get("prop") == "langlinks" and params.get("lllimit") == "max" and params.get("redirects") == "1"
        self.calls.append(params)
        titles = str(params["titles"]).split("|")
        if "llcontinue" not in params:
            self._chunk = titles
            self._part = 0
        else:
            assert self._chunk == titles
            self._part += 1
        redirects: list[dict[str, str]] = []
        if len(titles) == 50:  # first chunk: split into three continuation responses
            if self._part == 0:
                pages = [self._page(i, t, LANGS[:3] if i == 0 else LANGS, redirects) for i, t in enumerate(titles[:20])]
                return FakeResponse({"query": {"pages": pages, "redirects": redirects}, "continue": {"llcontinue": "c1", "continue": "||"}})
            if self._part == 1:
                pages = [self._page(i, t, LANGS, redirects) for i, t in enumerate(titles[20:40], start=20)]
                return FakeResponse({"query": {"pages": pages, "redirects": redirects}, "continue": {"llcontinue": "c2", "continue": "||"}})
            # final part repeats the first page with its remaining langlinks (tests part merging)
            pages = [self._page(0, titles[0], LANGS[3:], redirects)]
            pages += [self._page(i, t, LANGS, redirects) for i, t in enumerate(titles[40:50], start=40)]
            return FakeResponse({"query": {"pages": pages, "redirects": redirects}})
        pages = [self._page(i, t, LANGS, redirects) for i, t in enumerate(titles)]
        return FakeResponse({"query": {"pages": pages, "redirects": redirects}})


def test_prefetch_langlinks_batches_redirects_continuation_and_cache(tmp_path: Path):
    titles = [f"Topic article {i:02d}" for i in range(55)]
    fake = _ContinuationFake(titles)
    raw_root = tmp_path / "raw"
    stats = {"http_requests": 0, "rate_limit_429": 0, "http_errors": 0, "langlinks_fetched": 0, "langlinks_cache_hits": 0, "pages_fetched": 0, "pages_cache_hits": 0}
    events: list[tuple[str, dict[str, Any]]] = []
    res = bc.prefetch_langlinks(
        titles, session=fake, limiter=None, raw_root=raw_root, stats=stats, batch_size=50,
        on_event=lambda ev, payload: events.append((ev, payload)),
    )
    assert res == {"pending": 55, "skipped_cached": 0, "written": 55, "batches": 2, "batch_size": 50}
    assert len(fake.calls) == 4  # 3 continuation responses for the 50-title chunk + 1 for the 5-title chunk
    assert stats["http_requests"] == 4 and stats["langlinks_fetched"] == 55
    assert [e[1]["batch_index"] for e in events] == [1, 2]
    assert events[0][1]["requests"] == 3 and events[0][1]["titles_batch"] == 50
    assert events[1][1]["titles_batch"] == 5 and events[1][1]["written"] == 55
    # second call / third call chunk included the original params
    assert fake.calls[0]["titles"] == "|".join(titles[:50])
    assert "llcontinue" not in fake.calls[0] and fake.calls[1].get("llcontinue") == "c1" and fake.calls[2].get("llcontinue") == "c2"
    assert fake.calls[3]["titles"] == "|".join(titles[50:])
    assert "llcontinue" not in fake.calls[3]

    def read(title: str) -> dict[str, Any]:
        return json.loads((raw_root / "_langlinks" / wikipages._safe_filename(title)).read_text(encoding="utf-8"))

    p0 = read(titles[0])
    assert p0["en_title"] == titles[0] and p0["resolved_en_title"] == titles[0] and p0["missing"] is False
    assert p0["langlinks"] == {lg: f"{titles[0]} [{lg}]" for lg in LANGS}  # merged partial parts
    assert p0["pageid"] == 900
    p1 = read(titles[1])
    assert p1["en_title"] == titles[1] and p1["resolved_en_title"] == titles[0] and p1["missing"] is False
    assert p1["langlinks"] == p0["langlinks"]  # redirect followed to the target page
    p2 = read(titles[2])
    assert p2["missing"] is True and p2["langlinks"] == {} and p2["pageid"] is None
    p54 = read(titles[54])
    assert p54["missing"] is False and p54["langlinks"] == {lg: f"{titles[54]} [{lg}]" for lg in LANGS}
    assert p54["retrieved_at"].endswith("Z")

    # idempotent: cached titles are skipped without HTTP
    calls_before = len(fake.calls)
    res2 = bc.prefetch_langlinks(titles, session=fake, limiter=None, raw_root=raw_root, stats=stats, batch_size=50)
    assert res2 == {"pending": 0, "skipped_cached": 55, "written": 0, "batches": 0, "batch_size": 50}
    assert len(fake.calls) == calls_before
    # refresh=True re-fetches everything
    res3 = bc.prefetch_langlinks(titles, session=fake, limiter=None, raw_root=raw_root, stats=stats, batch_size=50, refresh=True)
    assert res3["pending"] == 55 and res3["written"] == 55 and res3["batches"] == 2
    assert len(fake.calls) == calls_before + 4


def test_batched_langlinks_runner_matches_single_page_run(tmp_path: Path):
    single_root = tmp_path / "single"
    batched_root = tmp_path / "batched"
    res_single = _run(_full_cfg(), single_root, _full_wiki())
    wiki_b = _full_wiki()
    res_batched = _run(_full_cfg(batched_langlinks=True), batched_root, wiki_b)
    assert res_single["status"] == "complete" and res_batched["status"] == "complete"
    assert res_single["validation"]["ok"] is True and res_batched["validation"]["ok"] is True

    def doc_key(d: dict[str, Any]) -> tuple[Any, ...]:
        return (d["doc_id"], d["anchor_index"], d["doc_index"], d["title"], d["revision_id"], d["text"], d["stats"], d["url"])

    docs_single = _read_jsonl(single_root / "out" / "pilot" / "documents.jsonl")
    docs_batched = _read_jsonl(batched_root / "out" / "pilot" / "documents.jsonl")
    assert [doc_key(d) for d in docs_single] == [doc_key(d) for d in docs_batched]
    assert _read_jsonl(single_root / "out" / "pilot" / "anchors.jsonl") == _read_jsonl(batched_root / "out" / "pilot" / "anchors.jsonl")

    # first request of the batched run is a single multi-title langlinks query for the whole pool
    assert wiki_b.calls[0][1]["prop"] == "langlinks" and "|" in str(wiki_b.calls[0][1]["titles"])
    assert len(str(wiki_b.calls[0][1]["titles"]).split("|")) == 6
    langlink_calls = [c for c in wiki_b.calls if c[1].get("prop") == "langlinks"]
    assert len(langlink_calls) == 1
    # single-page run resolves langlinks per candidate + short-circuits rejected candidates
    wiki_s = _full_wiki()
    _run(_full_cfg(), tmp_path / "single2", wiki_s)
    assert len([c for c in wiki_s.calls if c[1].get("prop") == "langlinks"]) == 6

    manifest_b = json.loads((batched_root / "out" / "pilot" / "manifest.json").read_text(encoding="utf-8"))
    manifest_s = json.loads((single_root / "out" / "pilot" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_b["acquisition"]["batched_langlinks"] is True
    assert manifest_b["acquisition"]["langlinks_prefetch"] == {
        "pending": 6, "skipped_cached": 0, "written": 6, "batches": 1, "batch_size": 50,
    }
    assert manifest_b["acquisition"]["stats_this_run"]["langlinks_fetched"] == 6
    assert manifest_s["acquisition"]["batched_langlinks"] is False
    assert manifest_s["acquisition"]["langlinks_prefetch"] is None
    assert manifest_b["selection"]["selected_anchors"] == manifest_s["selection"]["selected_anchors"]
    assert manifest_b["rejected"][0]["reasons"] == manifest_s["rejected"][0]["reasons"]

    recs = _read_jsonl(batched_root / "cache" / "logs" / "progress.jsonl")
    prefetch_events = [r["event"] for r in recs if r["stage"] == "prefetch"]
    assert prefetch_events == ["stage_start", "batch_done", "stage_done"]
    assert any(r["event"] == "batch_done" and r["written"] == 6 and r["percent"] == 100.0 for r in recs)
    assert (batched_root / "cache" / "logs" / "stages" / "prefetch.jsonl").is_file()
    assert not (single_root / "cache" / "logs" / "stages" / "prefetch.jsonl").exists()
    recs_single = _read_jsonl(single_root / "cache" / "logs" / "progress.jsonl")
    assert not any(r["stage"] == "prefetch" for r in recs_single)


def test_batched_langlinks_failure_falls_back_to_per_candidate(tmp_path: Path):
    class NoBatchSession(FakeWikiSession):
        def get(self, url: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> FakeResponse:
            if params and "|" in str(params.get("titles", "")):
                raise requests.ConnectionError("batch endpoint unavailable")
            return super().get(url, params, timeout)

    topics = {"Only": ["Article One", "Article Two"]}
    base_wiki = make_wiki(topics)
    wiki = NoBatchSession(base_wiki.langlinks, base_wiki.pages)
    cfg = make_cfg(topics, per_topic=2, batched_langlinks=True)
    res = _run(cfg, tmp_path, wiki)
    assert res["status"] == "complete" and res["validation"]["ok"] is True
    assert res["anchors"] == 2 and res["documents"] == 16
    assert all("|" not in str(c[1].get("titles", "")) for c in wiki.calls if c[1].get("prop") == "langlinks")
    recs = _read_jsonl(tmp_path / "cache" / "logs" / "progress.jsonl")
    assert any(r["stage"] == "prefetch" and r["event"] == "stage_failed" for r in recs)
    manifest = json.loads((tmp_path / "out" / "pilot" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["acquisition"]["langlinks_prefetch"] is None
    assert manifest["acquisition"]["stats_this_run"]["http_errors"] >= 1
    assert manifest["acquisition"]["stats_this_run"]["langlinks_fetched"] == 2  # per-candidate retries succeeded


