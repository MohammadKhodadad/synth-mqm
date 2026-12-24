"""Offline tests for the generic config-driven pipeline orchestrator (``main.py``).

No network / live OpenAI / live Argos calls: a fake MediaWiki session feeds the real base-corpus
stage, a fake prompt-v2 LLM backend (optionally with a response cache + per-call cost) feeds the
LLM stage behind the real ``BudgetGuard``, and the shared fake Argos translator feeds the RTT
stage.  The checked-in master config is exercised as a config-parsing example only; no real
acquisition/LLM/RTT run is started.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_llm_prompt_v2 import _V2FakeBackend  # noqa: E402
from test_pilot_base import FakeWikiSession  # noqa: E402
from test_rtt_perturbation import FakeRttTranslator  # noqa: E402

from synth_mqm import base_corpus, orchestrator, triplets, wikipages  # noqa: E402
from synth_mqm.llm import ChatResponse  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
TINY_LANGS = ["en", "fr", "de"]
TITLES = ["Article One", "Article Two"]
DET_OPS = ["punct_delete", "sentence_delete", "sentence_duplicate", "num_swap", "ne_swap", "word_drop"]
LLM_OPS_2 = ["negation", "num_swap"]


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wikipages, "_sleep", lambda _seconds: None)


# ------------------------------------------------------------------------------------------------
# Fake fixtures (base pages, LLM backend, tiny config)
# ------------------------------------------------------------------------------------------------


def _prose(title: str, lang: str, n_paragraphs: int = 6) -> str:
    paras: list[str] = []
    for i in range(n_paragraphs):
        if i % 3 == 0:
            s1 = (f"In 1998 the Oxford committee published report number {i + 1} about production costs "
                  f"in the older factory.")
            s2 = (f"Researchers from Vienna carefully described several detailed measurements during the "
                  f"public lecture for group {i + 1}.")
        elif i % 3 == 1:
            s1 = (f"Simple sentence without digits describes a careful experiment with measured values "
                  f"and clear notes for section {i + 1}.")
            s2 = (f"Another ordinary sentence explains the basic idea of the topic with enough words for "
                  f"testing here {i + 1}.")
        else:
            s1 = (f"Sentence {i + 1} for {title} {lang} describes a careful experiment with several "
                  f"measured values, notes, and clear results.")
            s2 = (f"Additional sentence {i + 1} for {title} {lang} explains the method (with examples) "
                  f"and summarizes the main findings clearly.")
        paras.append(s1 + " " + s2)
    return "\n\n".join(paras)


def _make_base_session(titles: list[str] | None = None, langs: list[str] | None = None) -> FakeWikiSession:
    titles = titles or TITLES
    langs = langs or TINY_LANGS
    langlinks: dict[str, dict[str, str]] = {}
    pages: dict[tuple[str, str], dict[str, Any]] = {}
    rev = 700000
    for title in titles:
        links: dict[str, str] = {}
        page_titles: dict[str, str] = {}
        for lg in langs:
            resolved = title if lg == "en" else f"{title} [{lg}]"
            links[lg] = resolved
            page_titles[lg] = resolved
        langlinks[title] = links
        for lg in langs:
            rev += 1
            pt = page_titles[lg]
            pages[(lg, pt)] = {
                "extract": _prose(title, lg),
                "revision_id": rev,
                "timestamp": "2026-12-20T00:00:00Z",
                "pageid": rev,
                "resolved_title": pt,
            }
    return FakeWikiSession(langlinks, pages)


class _CachingCostedV2Backend(_V2FakeBackend):
    """Prompt-v2 fake backend with an in-memory response cache and per-live-call cost.

    Mirrors the production OpenAI backend's content-addressed response cache: cached responses are
    free (cached=True, cost_usd=0.0) and only new request ids are live calls charged ``cost_usd``.
    """

    name = "test-backend"
    model = "gpt-6-luna"

    def __init__(self, *, cost_usd: float = 0.0005, response_cache: dict[str, Any] | None = None):
        super().__init__()
        self.cost_usd = float(cost_usd)
        self.response_cache: dict[str, Any] = {} if response_cache is None else response_cache
        self.live_calls: list[str] = []
        self.cache_hit_ids: list[str] = []

    def complete_json(self, request_id, system, user, *, schema_name, schema, validator=None,
                      max_output_tokens=None, **_kwargs):
        if request_id in self.response_cache:
            entry = self.response_cache[request_id]
            self.cache_hit_ids.append(request_id)
            return ChatResponse(
                request_id=request_id, text=entry["text"], parsed=entry["parsed"], model=self.model,
                usage=entry["usage"], cost_usd=0.0, cached=True, attempts=1, provider="test",
            )
        resp = super().complete_json(
            request_id, system, user, schema_name=schema_name, schema=schema,
            validator=validator, max_output_tokens=max_output_tokens,
        )
        self.live_calls.append(request_id)
        self.response_cache[request_id] = {"text": resp.text, "parsed": resp.parsed, "usage": resp.usage}
        return ChatResponse(
            request_id=resp.request_id, text=resp.text, parsed=resp.parsed, model=self.model,
            usage=resp.usage, cost_usd=self.cost_usd, cached=False, attempts=1, provider="test",
        )


def _tiny_raw_config() -> dict[str, Any]:
    return {
        "name": "orchestrator-tiny",
        "description": "offline tiny fixture for the config-driven orchestrator",
        "seed": 13,
        "languages": list(TINY_LANGS),
        "pilot": {
            "target_anchors": 2,
            "per_topic": 1,
            "base_corpus_name": "tiny-base",
            "base_corpus_output_dir": "base",
            "raw_cache_dir": "raw",
            "log_dir": "logs",
            "checkpoint_dir": "checkpoints",
            "stage_checkpoint_dir": "stage_ckpt",
            "runs_dir": "runs",
            "rtt_cache_dir": "rtt_cache",
            "argos_packages_dir": "argos",
            "llm_cache_dir": "llm_cache",
            "exports_dir": "exports",
            "out_dir": "out",
            "run_id": None,
            "llm_max_cost_usd": 1.0,
            "rtt_wall_time_cap_hours": 20.0,
            "llm_max_output_tokens": 1024,
            "skip_better": True,
            "export_enabled": True,
            "evaluation_hook": {"enabled": False},
        },
        "acquisition": {
            "source": "wikipedia_pages",
            "titles": list(TITLES),
            "topics": {"Article One": "Alpha", "Article Two": "Beta"},
            "fallback_titles": [],
            "fetch_missing": True,
            "min_interval_sec": 0.0,
            "min_words": 20,
            "max_words": 5000,
            "target_anchors": 2,
            "per_topic": 1,
            "user_agent": "synth-mqm-orchestrator-test/0.1",
            "batched_langlinks": False,
            "seed_source": {"type": "test_fixture"},
        },
        "multi_perturbation": {
            "enabled": True,
            "ops": list(DET_OPS),
            "seed": 13,
            "strength_tiers": {
                "sparse": {"errors": [1, 2], "count": 12},
                "medium": {"errors": [3, 3], "count": 6, "distinct_sentences": True},
            },
        },
        "llm_perturbation": {
            "enabled": True,
            "base_tier": "human",
            "ops": list(LLM_OPS_2),
            "seed": 13,
            "verify": True,
            "prompt_version": "v2",
            "strength_tiers": {"sparse": {"edits": [1, 2], "count": 4}},
        },
        "rtt_perturbation": {
            "enabled": True,
            "base_tier": "human",
            "provider": "argos",
            "selection": {
                "distinct_paragraphs": True,
                "risk_aware": True,
                "min_sentences": 1,
                "max_sentences": 4,
                "density_tiers": {"light": {"fraction": [0.05, 0.2], "count": 1}},
                "seed": 13,
            },
            "types": {
                "multi_hop": {
                    "enabled": True, "type": "multi_hop", "hops": [2],
                    "pivots": ["en", "fr", "de"],
                },
                "low_resource": {
                    "enabled": True, "type": "low_resource", "count": 1, "hops": [1],
                    "pivots": ["hi", "sw"],
                },
            },
            "max_attempts_per_row": 24,
            "min_levenshtein_ratio": 0.01,
            "max_levenshtein_ratio": 0.35,
            "min_word_length_ratio": 0.6,
            "max_word_length_ratio": 1.7,
            "seed": 13,
        },
        "triplets": {
            "source_roles": ["human"],
            "positive_tiers": ["human"],
            "exclude_noop_better": True,
            "pairs_per_anchor": 1,
            "negatives_per_positive": 3,
            "multi_negatives_per_positive": 1,
            "rtt_negatives_per_positive": 1,
            "negative_ops": list(DET_OPS),
        },
        "evaluation": {
            "sample_triplets": None,
            "sample_direct_pairs": None,
            "sample_seed": 13,
            "stratify_by": [
                "source_role", "positive_tier", "negative_complexity", "target_lang",
                "perturbation_tier", "rtt_type", "rtt_density_tier",
            ],
        },
        "llm": {
            "backend": "replay",
            "model": "gpt-6-luna",
            "reasoning_effort": "low",
            "concurrency": 1,
            "replay_file": None,
            "replay_provider": "replay",
            "replay_model": "replay",
            "improve_max_output_tokens": 8000,
            "max_semantic_retries": 2,
        },
        "output": {"out_dir": "out"},
    }


def _write_config(tmp_path: Path, raw: dict[str, Any], name: str = "config.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def _run(tmp_path: Path, cfg_path: Path, run_id: str, **overrides: Any) -> dict[str, Any]:
    session = overrides.pop("base_session", None) or _make_base_session()
    backend = overrides.pop("llm_backend", None)
    if backend is None:
        backend = _CachingCostedV2Backend()
    translator = overrides.pop("rtt_translator", None)
    if translator is None:
        translator = FakeRttTranslator(include_low_resource=True)
    ov = {"overwrite": False}
    ov.update(overrides)
    return orchestrator.run_pipeline(
        cfg_path, run_id=run_id, overrides=ov, base_session=session, llm_backend=backend,
        rtt_translator=translator, repo_root=tmp_path, echo=False, start_ticker=False,
    )


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*")) if p.is_file()
    }


def _progress_records(tmp_path: Path, run_id: str) -> list[dict[str, Any]]:
    return _jsonl(tmp_path / "logs" / run_id / "progress.jsonl")


# ------------------------------------------------------------------------------------------------
# Config parsing / validation (master config is used as an example only)
# ------------------------------------------------------------------------------------------------


def test_master_config_is_self_contained_and_loads():
    spec = orchestrator.load_orchestrator_config(REPO_ROOT / "configs" / "triplets-8lang-pilot1000.json", repo_root=REPO_ROOT)
    cfg, base, pilot = spec["cfg"], spec["base_cfg"], spec["pilot"]
    # Existing triplets loader still accepts the config and preserves the extra blocks.
    loaded = triplets.load_triplets_config(REPO_ROOT / "configs" / "triplets-8lang-pilot1000.json")
    assert loaded["name"] == "triplets-8lang-pilot1000"
    assert len(loaded["acquisition"]["titles"]) == 1500
    # Derived base config equals the standalone base config's core settings (self-contained master).
    standalone = base_corpus.load_base_config(REPO_ROOT / "configs" / "pilot1000.json")
    for key in ("languages", "seed", "target_anchors", "per_topic", "topics", "seed_source"):
        assert base[key] == standalone[key], key
    for key in ("source", "fetch_missing", "min_words", "max_words", "min_interval_sec", "user_agent", "batched_langlinks"):
        assert base["acquisition"][key] == standalone["acquisition"][key], key
    assert base["target_anchors"] == 1000 and base["per_topic"] == 100
    assert len(base["topics"]) == 10 and sum(len(v) for v in base["topics"].values()) == 1500
    # Deterministic tiers / LLM v2 / RTT typed selection / human-only triplets.
    assert cfg["multi_perturbation"]["strength_tiers"] == {
        "sparse": {"errors": [1, 2], "count": 50000, "distinct_sentences": False},
        "medium": {"errors": [3, 4], "count": 20000, "distinct_sentences": True},
        "heavy": {"errors": [5, 5], "count": 10000, "distinct_sentences": True},
    }
    assert cfg["llm_perturbation"]["strength_tiers"] == {"sparse": {"edits": [1, 2], "count": 2500}}
    assert cfg["llm_perturbation"]["prompt_version"] == "v2"
    assert cfg["llm_perturbation"]["verify"] is True and cfg["llm_perturbation"]["base_tier"] == "human"
    assert set(cfg["rtt_perturbation"]["types"]) == {"multi_hop", "low_resource"}
    assert cfg["rtt_perturbation"]["max_attempts_per_row"] == 24
    assert cfg["triplets"]["source_roles"] == ["human"] and cfg["triplets"]["positive_tiers"] == ["human"]
    assert pilot["llm_budget_cap_usd"] == 8.0
    assert pilot["rtt_cap_hours"] == 20.0
    assert pilot["skip_better"] is True
    assert pilot["out_dir"] == "data/datasets/triplets-8lang-pilot1000"
    paths = orchestrator.resolve_run_paths(spec, repo_root=REPO_ROOT, run_id="example-run", overrides={})
    assert paths["base_out_dir"] == (REPO_ROOT / "data" / "base_corpus" / "pilot1000").resolve()
    assert paths["out_dir"] == (REPO_ROOT / "data" / "datasets" / "triplets-8lang-pilot1000").resolve()
    assert paths["run_log_dir"] == (REPO_ROOT / "data" / "cache" / "pilot1000" / "logs" / "example-run").resolve()
    # Standalone base config still loads unchanged.
    assert base_corpus.load_base_config(REPO_ROOT / "configs" / "pilot1000.json")["target_anchors"] == 1000


def test_orchestrator_config_validation_rejects_unsupported_settings(tmp_path):
    raw = _tiny_raw_config()
    raw["pilot"]["base_corpus_output_dir"] = "base"
    # Better roles forbidden (human-only pipeline).
    bad = copy.deepcopy(raw)
    bad["triplets"]["source_roles"] = ["human", "better"]
    with pytest.raises(ValueError, match="human-only"):
        orchestrator.load_orchestrator_config(_write_config(tmp_path, bad, "bad_better.json"), repo_root=tmp_path)
    # Skip BETTER cannot be disabled.
    bad = copy.deepcopy(raw)
    bad["pilot"]["skip_better"] = False
    with pytest.raises(ValueError, match="skip_better"):
        orchestrator.load_orchestrator_config(_write_config(tmp_path, bad, "bad_skip.json"), repo_root=tmp_path)
    # LLM base_tier='better' forbidden in human-only orchestration.
    bad = copy.deepcopy(raw)
    bad["llm_perturbation"]["base_tier"] = "better"
    with pytest.raises(ValueError, match="base_tier"):
        orchestrator.load_orchestrator_config(_write_config(tmp_path, bad, "bad_llm_base.json"), repo_root=tmp_path)
    # LLM enabled requires strength_tiers mode (counts mode unsupported here).
    bad = copy.deepcopy(raw)
    bad["llm_perturbation"].pop("strength_tiers")
    bad["llm_perturbation"]["counts"] = {"1": 1}
    with pytest.raises(ValueError, match="strength_tiers"):
        orchestrator.load_orchestrator_config(_write_config(tmp_path, bad, "bad_llm_mode.json"), repo_root=tmp_path)
    # Budget/time-cap validation.
    bad = copy.deepcopy(raw)
    bad["pilot"]["llm_max_cost_usd"] = -1
    with pytest.raises(ValueError, match="llm_max_cost_usd"):
        orchestrator.load_orchestrator_config(_write_config(tmp_path, bad, "bad_budget.json"), repo_root=tmp_path)
    bad = copy.deepcopy(raw)
    bad["pilot"]["rtt_wall_time_cap_hours"] = -2
    with pytest.raises(ValueError, match="rtt_wall_time_cap_hours"):
        orchestrator.load_orchestrator_config(_write_config(tmp_path, bad, "bad_cap.json"), repo_root=tmp_path)
    # Missing hard cap when LLM is enabled fails at LLM stage setup (never runs uncapped).
    bad = copy.deepcopy(raw)
    bad["pilot"].pop("llm_max_cost_usd")
    bad_path = _write_config(tmp_path, bad, "uncapped.json")
    with pytest.raises(ValueError, match="hard cost cap"):
        orchestrator.run_pipeline(
            bad_path, run_id="uncapped", overrides={}, base_session=_make_base_session(),
            llm_backend=_CachingCostedV2Backend(), rtt_translator=FakeRttTranslator(include_low_resource=True),
            repo_root=tmp_path, echo=False, start_ticker=False,
        )


def test_help_lists_generic_options():
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "main.py"), "--help"],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    for flag in ("--config", "--run-id", "--out-dir", "--max-cost-usd", "--rtt-max-hours", "--overwrite", "--eval-hook"):
        assert flag in out
    assert "Config-driven end-to-end triplet pipeline orchestrator" in out
    assert "pilot1000" not in out


# ------------------------------------------------------------------------------------------------
# Full tiny offline run: stages, logs, BETTER skip, deterministic/LLM/RTT rows, finalization, resume
# ------------------------------------------------------------------------------------------------


def test_full_tiny_run_logs_checkpoints_better_skip_and_resume(tmp_path):
    raw = _tiny_raw_config()
    cfg_path = _write_config(tmp_path, raw)
    backend = _CachingCostedV2Backend()
    result = _run(tmp_path, cfg_path, "tiny-run-1", llm_backend=backend)
    assert result["ok"] and result["status"] == "completed"
    out = Path(result["out_dir"])
    assert out == (tmp_path / "out").resolve()
    assert orchestrator.validate_pilot_output(out) == []
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["pilot"]["run_id"] == "tiny-run-1"
    assert manifest["pilot"]["better_stage"].startswith("skipped")
    assert manifest["better"]["skipped"] is True and manifest["better"]["accepted"] == 0
    # Stage order and statuses.
    stage_names = [s["stage"] for s in manifest["pilot"]["stages"]]
    assert stage_names == list(orchestrator.STAGE_ORDER)
    statuses = {s["stage"]: s["status"] for s in manifest["pilot"]["stages"]}
    assert statuses["base"] == "done" and statuses["convert"] == "done"
    assert statuses["better"] == "skipped"
    assert statuses["deterministic"] == "done" and statuses["llm"] == "done" and statuses["rtt"] == "done"
    assert statuses["finalize"] == "done"
    # Counts / human-only invariants.
    counts = manifest["counts"]
    assert counts["total_anchors"] == 2 and counts["total_documents"] == 6
    assert counts["by_candidate_kind"].get("better") is None
    assert counts["by_candidate_kind"]["human"] == 6
    assert counts["perturbed_total"] == 18
    assert counts["llm_perturbed_total"] == 4
    assert counts["rtt_perturbed_total"] > 0
    rows = _jsonl(out / "candidates.jsonl")
    assert len({r["record_id"] for r in rows}) == len(rows)
    assert not [r for r in rows if r["candidate_kind"] == "better"]
    assert not [r for r in rows if (r.get("annotations") or {}).get("label_status") == "agent_claimed_improvement"]
    assert {r["group"] for r in rows} <= {"positive", "negative_rule_based", "negative_llm", "negative_rtt"}
    assert (out / "subsets" / "better.jsonl").exists() is False
    assert all(t["source_role"] in ("anchor", "human") and t["positive_tier"] == "human"
               for t in _jsonl(out / "triplets.jsonl"))
    # LLM prompt v2 labels/prefixes.
    llm_rows = [r for r in rows if r["candidate_kind"] == "llm_perturbed"]
    assert llm_rows and all(r["record_id"].count(":llm_") >= 1 for r in llm_rows)
    assert all(r["annotations"]["llm"]["prompt_version"] == "perturb-v2-severe" for r in llm_rows)
    assert all(r["annotations"]["label_status"] == "llm_generated_pending_audit" for r in llm_rows)
    # RTT typed-only rows: multi_hop + low_resource, never single_round.
    rtt_rows = [r for r in rows if r["candidate_kind"] == "rtt_perturbed"]
    assert rtt_rows and {r["annotations"]["rtt"]["rtt_type"] for r in rtt_rows} <= {"multi_hop", "low_resource"}
    assert all(r["annotations"]["errors"] == [] and r["annotations"]["scores"] is None for r in rtt_rows)
    # Triplets: 1 sampled ordered pair per anchor x 2 anchors; 3 negatives each with 1 multi + 1 RTT + 1 single.
    trips = _jsonl(out / "triplets.jsonl")
    assert len(trips) == 6
    assert manifest["sampling"]["n_pairs_sampled"] == 2
    assert manifest["sampling"]["skipped_combos"] == []
    by_pair_complexity = Counter()
    for t in trips:
        assert "negative_record_id" in t
        assert t["negative_group"] == {
            "perturbed": "negative_rule_based", "llm_perturbed": "negative_llm",
            "rtt_perturbed": "negative_rtt",
        }[next(r for r in rows if r["record_id"] == t["negative_record_id"])["candidate_kind"]]
        by_pair_complexity[(t["anchor_id"], t["negative_complexity"])] += 1
    for aid in ("en:article-one", "en:article-two"):
        assert by_pair_complexity[(aid, "multi")] == 1
        assert by_pair_complexity[(aid, "rtt")] == 1
        assert by_pair_complexity[(aid, "single")] == 1
    # Report/license/reader/eval plan/export exist; no BETTER claims.
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "BETTER" in report and "skipped" in report
    assert "minimally edited by an LLM" not in (out / "LICENSE-DATA.md").read_text(encoding="utf-8")
    assert (out / "reader.html").exists() and (out / "eval_plan.json").exists()
    export = result["export"]
    assert export["enabled"] and export["verified"] and Path(export["zip_path"]).exists()
    assert Path(export["zip_path"]).parent == (tmp_path / "exports").resolve()
    assert Path(export["sidecar"]).read_text(encoding="ascii").startswith(export["sha256"])
    # Shared logs: progress.jsonl + console.log + per-stage JSONL, all with run_id, ordered stages.
    prog = _progress_records(tmp_path, "tiny-run-1")
    assert prog and all(r.get("run_id") == "tiny-run-1" for r in prog)
    stages_events = [(r["stage"], r["event"]) for r in prog]
    assert any(s == "pipeline" and e == "run_start" for s, e in stages_events)
    assert ("better", "stage_skipped") in stages_events
    assert any(s == "deterministic" and e == "stage_done" for s, e in stages_events)
    assert any(s == "llm" and e == "stage_done" for s, e in stages_events)
    assert any(s == "rtt" and e == "stage_done" for s, e in stages_events)
    assert any(s == "finalize" and e == "stage_done" for s, e in stages_events)
    assert any(s == "pipeline" and e == "run_done" for s, e in stages_events)
    assert (tmp_path / "logs" / "tiny-run-1" / "console.log").exists()
    stage_logs = {p.stem for p in (tmp_path / "logs" / "tiny-run-1" / "stages").glob("*.jsonl")}
    assert {"base", "better", "deterministic", "llm", "rtt", "finalize"} <= stage_logs
    for stage in ("base", "convert", "better", "deterministic", "llm", "rtt", "finalize"):
        lines = _jsonl(tmp_path / "logs" / "tiny-run-1" / "stages" / f"{stage}.jsonl")
        assert lines and all(r["stage"] == stage for r in lines)
    # No network/LLM improve calls: base used fake session; LLM usage only perturb/verify.
    usage = json.loads((out / "usage.json").read_text(encoding="utf-8"))
    assert not [c for c in usage["calls"] if c.get("kind") == "improve"]
    assert usage["calls"] and {c["kind"] for c in usage["calls"]} <= {"llm_perturb", "llm_perturb_verify"}
    # Stage status file.
    st = json.loads((tmp_path / "runs" / "tiny-run-1" / "stage_status.json").read_text(encoding="utf-8"))
    assert st["status"] == "completed"
    assert [x["stage"] for x in st["stages"]] == list(orchestrator.STAGE_ORDER)
    # Feedback loop: base corpus artifacts + logs exist, budget state persisted.
    assert (tmp_path / "base" / "manifest.json").exists()
    assert base_corpus.validate_base_corpus(tmp_path / "base")["ok"]
    bstate = json.loads((tmp_path / "runs" / "tiny-run-1" / "budget_state.json").read_text(encoding="utf-8"))
    assert bstate["max_cost_usd"] == 1.0 and bstate["spent_usd"] > 0
    assert bstate["spent_usd"] <= 1.0 + 1e-9

    # --- Resume same run id: base reused, stage/doc checkpoints hit, no new live LLM calls ---
    out_first = _tree_hashes(out)
    live_before = len(backend.live_calls)
    calls_before = len(backend.calls)
    translator2 = FakeRttTranslator(include_low_resource=True)
    result2 = _run(tmp_path, cfg_path, "tiny-run-1", llm_backend=backend, rtt_translator=translator2)
    assert result2["ok"] and result2["base_reused"] is True
    assert len(backend.live_calls) == live_before  # LLM checkpoint restored, no backend call needed
    assert len(backend.calls) == calls_before
    assert translator2.calls == []  # RTT doc checkpoints restored, no translation calls
    prog2 = _progress_records(tmp_path, "tiny-run-1")
    recent = prog2[-400:]
    assert any(r["stage"] == "base" and r["event"] == "stage_reused" for r in recent)
    assert any(r["stage"] == "deterministic" and r["event"] == "checkpoint_hit" for r in recent)
    assert any(r["stage"] == "llm_strength" and r["event"] == "checkpoint_hit" for r in recent)
    assert any(r["stage"] == "rtt" and r["event"] == "checkpoint_hit" for r in recent)
    out2 = Path(result2["out_dir"])
    assert out2 == out
    assert orchestrator.validate_pilot_output(out2) == []
    # Same deterministic content; only timestamp/elapsed/log paths fields may differ.
    assert _jsonl(out2 / "candidates.jsonl") == rows
    assert len(_jsonl(out2 / "triplets.jsonl")) == len(trips)
    assert out_first.keys() == _tree_hashes(out2).keys()


# ------------------------------------------------------------------------------------------------
# LLM hard budget cap: graceful partial stop, persisted state, resume/extension via response cache
# ------------------------------------------------------------------------------------------------


def test_llm_budget_cap_partial_stop_documented_and_persisted(tmp_path):
    raw = _tiny_raw_config()
    raw["pilot"]["llm_max_cost_usd"] = 0.008  # priced bound allows a few calls, then the guard refuses
    raw["pilot"]["rtt_wall_time_cap_hours"] = 20.0
    cfg_path = _write_config(tmp_path, raw, "budget_cap.json")
    backend = _CachingCostedV2Backend(cost_usd=0.0005)
    result = _run(tmp_path, cfg_path, "budget-run", llm_backend=backend)
    assert result["ok"]
    assert "llm" in result["partial_stages"]
    assert result["status"] == "completed_with_partial_stages"
    manifest = json.loads((Path(result["out_dir"]) / "manifest.json").read_text(encoding="utf-8"))
    st = {s["stage"]: s for s in manifest["pilot"]["stages"]}
    assert st["llm"]["status"] == "partial_budget_stop"
    assert manifest["pilot"]["status"] == "partial"
    llm_info = manifest["negatives"]["llm_perturbation"]
    assert llm_info["total_generated"] < llm_info["total_requested"]
    assert llm_info["total_shortfall"] > 0
    budget = manifest["pilot"]["llm_budget"]
    assert budget["max_cost_usd"] == 0.008
    assert budget["budget_stopped"] is True
    assert budget["denied_calls"] >= 1 and budget["stop_reason"]
    assert 0.0 < budget["spent_usd"] <= budget["max_cost_usd"] + 1e-12  # pre-call cap never exceeded
    bstate = json.loads((tmp_path / "runs" / "budget-run" / "budget_state.json").read_text(encoding="utf-8"))
    assert bstate["stopped"] is True and bstate["spent_usd"] == pytest.approx(budget["spent_usd"])
    # Partial output is valid and has the generated LLM rows/shortfall recorded; finalization succeeded.
    out = Path(result["out_dir"])
    assert orchestrator.validate_pilot_output(out) == []
    rows = _jsonl(out / "candidates.jsonl")
    assert [r for r in rows if r["candidate_kind"] == "llm_perturbed"]
    progress = _progress_records(tmp_path, "budget-run")
    assert any(r["stage"] == "llm" and r["event"] == "budget_stop" for r in progress)
    assert any(r["stage"] == "finalize" and r["event"] == "stage_done" for r in progress)
    # Resume with the same run id and a larger cap: cached calls are free, stage completes.
    raw2 = copy.deepcopy(raw)
    raw2["pilot"]["llm_max_cost_usd"] = 1.0
    raw2["output"]["out_dir"] = "out_resumed"
    raw2["pilot"]["out_dir"] = "out_resumed"
    cfg2 = _write_config(tmp_path, raw2, "budget_cap_raised.json")
    result2 = _run(tmp_path, cfg2, "budget-run", llm_backend=backend)
    assert result2["ok"] and result2["partial_stages"] == []
    manifest2 = json.loads((Path(result2["out_dir"]) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest2["pilot"]["llm_budget"]["budget_stopped"] is False
    assert manifest2["negatives"]["llm_perturbation"]["total_generated"] == 4
    assert manifest2["negatives"]["llm_perturbation"]["total_shortfall"] == 0
    # Cached responses were reused: no live call repeated for an already-cached request id.
    assert len(backend.cache_hit_ids) >= 1
    assert backend.cost_usd > 0


# ------------------------------------------------------------------------------------------------
# RTT wall-time cap: partial rows/shortfall preserved, checkpoint resume, no live Argos in tests
# ------------------------------------------------------------------------------------------------


class _StepClock:
    def __init__(self, values: list[float]):
        self.values = list(values)
        self.calls = 0

    def __call__(self) -> float:
        idx = min(self.calls, len(self.values) - 1)
        self.calls += 1
        return self.values[idx]


def test_rtt_time_cap_partial_stop_and_resume(tmp_path):
    raw = _tiny_raw_config()
    raw["pilot"]["rtt_wall_time_cap_hours"] = 1.0  # 3600s, overridden by rtt_time_cap_sec=1.0 below
    cfg_path = _write_config(tmp_path, raw, "rtt_cap.json")
    backend = _CachingCostedV2Backend()
    clock = _StepClock([0.0, 0.0, 2.0])  # doc 1 starts at t=0; doc 2 check sees 2.0 >= cap 1.0
    result = _run(tmp_path, cfg_path, "rtt-cap-run", llm_backend=backend,
                  rtt_translator=FakeRttTranslator(include_low_resource=True),
                  rtt_time_cap_sec=1.0, rtt_clock=clock)
    assert result["ok"]
    assert "rtt" in result["partial_stages"]
    out = Path(result["out_dir"])
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    rtt_info = manifest["negatives"]["rtt_perturbation"]
    assert rtt_info["time_cap_reached"] is True
    assert rtt_info["docs_total"] == 6
    assert rtt_info["docs_skipped_time_cap"] == 5
    assert rtt_info["docs_processed_this_run"] == 1
    assert rtt_info["total_requested"] == 12  # 6 docs x 2 slots (multi_hop + low_resource)
    assert rtt_info["total_generated"] > 0
    assert rtt_info["total_shortfall"] == 12 - rtt_info["total_generated"]
    assert rtt_info["wall_time_cap_sec"] == 1.0
    partial_rtt_rows = [r for r in _jsonl(out / "candidates.jsonl") if r["candidate_kind"] == "rtt_perturbed"]
    partial_rtt_docs = {r["doc_id"] for r in partial_rtt_rows}
    assert len(partial_rtt_docs) == 1 and rtt_info["docs_covered"] == 1
    assert manifest["pilot"]["rtt_time_cap"]["docs_covered"] == 1
    st = {s["stage"]: s for s in manifest["pilot"]["stages"]}
    assert st["rtt"]["status"] == "partial_time_cap"
    assert manifest["pilot"]["status"] == "partial"
    # Partial output still validates and includes rows generated before the cap.
    assert orchestrator.validate_pilot_output(out) == []
    rows = _jsonl(out / "candidates.jsonl")
    rtt_rows_partial = [r for r in rows if r["candidate_kind"] == "rtt_perturbed"]
    assert len(rtt_rows_partial) == rtt_info["total_generated"]
    assert {r["doc_id"] for r in rtt_rows_partial} == {"en:article-one:en"}
    progress = _progress_records(tmp_path, "rtt-cap-run")
    assert any(r["stage"] == "rtt" and r["event"] == "time_cap_reached" for r in progress)
    assert any(r["stage"] == "rtt" and r["event"] == "partial_stop" for r in progress)
    assert any(r["stage"] == "rtt" and r["event"] == "doc_skipped_time_cap" for r in progress)
    # Resume same run id with a generous cap: doc-1 checkpoint restored, remaining 5 docs processed.
    translator2 = FakeRttTranslator(include_low_resource=True)
    result2 = _run(tmp_path, cfg_path, "rtt-cap-run", llm_backend=backend, rtt_translator=translator2,
                   rtt_time_cap_sec=3600.0)
    assert result2["ok"] and result2["partial_stages"] == []
    manifest2 = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    rtt2 = manifest2["negatives"]["rtt_perturbation"]
    assert rtt2["time_cap_reached"] is False and rtt2["docs_skipped_time_cap"] == 0
    assert rtt2["docs_resumed_from_checkpoint"] == 1
    assert rtt2["docs_processed_this_run"] == 5
    assert rtt2["docs_covered"] == 6
    assert rtt2["total_generated"] >= rtt_info["total_generated"]
    assert rtt2["total_shortfall"] == 12 - rtt2["total_generated"]
    assert orchestrator.validate_pilot_output(out) == []
    prog2 = _progress_records(tmp_path, "rtt-cap-run")
    assert any(r["stage"] == "rtt" and r["event"] == "checkpoint_hit" and r["doc_id"] == "en:article-one:en" for r in prog2)
    # Fake translator was used only for the 5 remaining docs (no Argos import / network).
    assert translator2.calls


# ------------------------------------------------------------------------------------------------
# Config/count changes: no silent mixing, old artifacts protected, caches/checkpoints reused
# ------------------------------------------------------------------------------------------------


def test_count_change_extension_semantics_and_output_protection(tmp_path):
    raw = _tiny_raw_config()
    cfg_a = _write_config(tmp_path, raw, "cfg_a.json")
    backend = _CachingCostedV2Backend()
    res_a = _run(tmp_path, cfg_a, "ext-a", llm_backend=backend)
    out_a = Path(res_a["out_dir"])
    hashes_a_before = _tree_hashes(out_a)
    manifest_a = json.loads((out_a / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_a["negatives"]["multi_perturbation"]["total_generated"] == 18
    assert manifest_a["negatives"]["llm_perturbation"]["total_generated"] == 4
    det_key_a = next((tmp_path / "stage_ckpt").iterdir()).name
    ckpt_dirs_a = sorted(p.name for p in (tmp_path / "stage_ckpt").iterdir())
    assert len(ckpt_dirs_a) == 3  # deterministic + llm_strength + rtt

    # Edit deterministic + LLM counts upward; rerun with a NEW run id and NEW output dir.
    raw_b = copy.deepcopy(raw)
    raw_b["multi_perturbation"]["strength_tiers"]["sparse"]["count"] = 24  # 12 -> 24
    raw_b["llm_perturbation"]["strength_tiers"]["sparse"]["count"] = 6  # 4 -> 6
    raw_b["pilot"]["out_dir"] = "out_extended"
    raw_b["output"]["out_dir"] = "out_extended"
    cfg_b = _write_config(tmp_path, raw_b, "cfg_b.json")
    live_before = len(backend.live_calls)
    res_b = _run(tmp_path, cfg_b, "ext-b", llm_backend=backend)
    out_b = Path(res_b["out_dir"])
    assert res_b["ok"]
    # Old artifacts untouched (no writes to old output/base dirs).
    assert _tree_hashes(out_a) == hashes_a_before
    assert manifest_a == json.loads((out_a / "manifest.json").read_text(encoding="utf-8"))
    # New dataset has the increased counts and a different signature; base corpus reused.
    manifest_b = json.loads((out_b / "manifest.json").read_text(encoding="utf-8"))
    assert res_b["base_reused"] is True
    assert manifest_b["negatives"]["multi_perturbation"]["total_generated"] == 30
    assert manifest_b["negatives"]["llm_perturbation"]["total_generated"] == 6
    assert manifest_b["pilot"]["signature"] != manifest_a["pilot"]["signature"]
    assert orchestrator.validate_pilot_output(out_b) == []
    # New stage checkpoint keys for changed stages (deterministic + LLM); no old/new row mixing.
    ckpt_dirs_b = sorted(p.name for p in (tmp_path / "stage_ckpt").iterdir())
    assert set(ckpt_dirs_a) < set(ckpt_dirs_b)
    # Old LLM request ids were served from the response cache; only new request ids were live calls.
    assert len(backend.cache_hit_ids) >= 1
    assert len(backend.live_calls) > live_before
    det_rows_b = [r for r in _jsonl(out_b / "candidates.jsonl") if r["candidate_kind"] == "perturbed"]
    det_rows_a = [r for r in _jsonl(out_a / "candidates.jsonl") if r["candidate_kind"] == "perturbed"]
    assert len(det_rows_a) == 18 and len(det_rows_b) == 30
    # Records are regenerated consistently (not appended to old output).
    assert len({r["record_id"] for r in det_rows_b}) == len(det_rows_b)
    assert manifest_b["pilot"]["signature"] != manifest_a["pilot"]["signature"]

    # Rerunning the changed config into the OLD output dir without --overwrite must refuse and not touch it.
    raw_c = copy.deepcopy(raw_b)
    raw_c["pilot"]["out_dir"] = "out"
    raw_c["output"]["out_dir"] = "out"
    cfg_c = _write_config(tmp_path, raw_c, "cfg_c.json")
    with pytest.raises(orchestrator.OutputConflictError, match="overwrite"):
        _run(tmp_path, cfg_c, "ext-a", llm_backend=backend)
    assert _tree_hashes(out_a) == hashes_a_before
    prog = _progress_records(tmp_path, "ext-a")
    assert any(r["stage"] == "finalize" and r["event"] == "output_conflict" for r in prog)
    # Explicit --overwrite replaces the old output atomically (only when explicitly requested).
    res_c = _run(tmp_path, cfg_c, "ext-a", llm_backend=backend, overwrite=True)
    assert res_c["ok"]
    manifest_c = json.loads((out_a / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_c["negatives"]["multi_perturbation"]["total_generated"] == 30
    assert manifest_c["negatives"]["llm_perturbation"]["total_generated"] == 6
    assert orchestrator.validate_pilot_output(out_a) == []
    assert det_key_a  # deterministic checkpoint key from the first config still exists (not deleted)

    # Change RTT plan count too (1 -> 2 plans per doc): new RTT checkpoint key, no mixing, old output untouched.
    hashes_c = _tree_hashes(out_a)
    manifest_c = json.loads((out_a / "manifest.json").read_text(encoding="utf-8"))
    rtt_rows_c = manifest_c["negatives"]["rtt_perturbation"]["total_generated"]
    ckpt_dirs_c = sorted(p.name for p in (tmp_path / "stage_ckpt").iterdir())
    raw_d = copy.deepcopy(raw_c)
    raw_d["pilot"]["out_dir"] = "out_rtt2"
    raw_d["output"]["out_dir"] = "out_rtt2"
    raw_d["rtt_perturbation"]["selection"]["density_tiers"]["light"]["count"] = 2
    raw_d["rtt_perturbation"]["types"]["low_resource"]["count"] = 2
    cfg_d = _write_config(tmp_path, raw_d, "cfg_d.json")
    translator_d = FakeRttTranslator(include_low_resource=True)
    res_d = _run(tmp_path, cfg_d, "ext-d", llm_backend=backend, rtt_translator=translator_d)
    out_d = Path(res_d["out_dir"])
    assert res_d["ok"]
    assert _tree_hashes(out_a) == hashes_c
    manifest_d = json.loads((out_d / "manifest.json").read_text(encoding="utf-8"))
    rtt_d = manifest_d["negatives"]["rtt_perturbation"]
    assert rtt_d["total_requested"] == 24  # 6 docs x 2 plans x 2 types
    assert rtt_d["total_generated"] > rtt_rows_c
    assert rtt_d["plans_per_doc"] == 2
    assert sorted(p.name for p in (tmp_path / "stage_ckpt").iterdir()) != ckpt_dirs_c
    assert orchestrator.validate_pilot_output(out_d) == []


@pytest.mark.parametrize("launcher", [[REPO_ROOT / "main.py", "base"], [REPO_ROOT / "scripts" / "run_pilot_base.py"]])
def test_base_cli_offline_from_other_directory(tmp_path, launcher):
    cfg_path = _write_config(tmp_path, _tiny_raw_config())
    cfg = orchestrator.load_orchestrator_config(cfg_path, repo_root=tmp_path)["base_cfg"]
    _write_config(tmp_path, cfg, "base.json")
    seed = base_corpus.run_base_corpus(
        cfg, root=tmp_path, raw_cache_dir=tmp_path / "raw", session=_make_base_session(),
        echo=False, start_ticker=False, run_id="preseed",
    )
    assert seed["complete"]
    cmd = [sys.executable, *launcher, "--offline", "--quiet", "--config"]
    bad = subprocess.run([*cmd, "absent.json"], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert bad.returncode == 2 and "[pilot100] ERROR:" in bad.stderr
    proc = subprocess.run(
        [*cmd, "base.json", "--raw-cache-dir", "raw", "--out-dir", "cached", "--log-dir", "cached-logs",
         "--checkpoint-dir", "cached-checkpoints", "--run-id", "cached-run"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "[pilot100] FINAL status=complete" in proc.stdout
    assert "cost_usd=0.0 llm_calls=0" in proc.stdout
    assert (tmp_path / "cached" / "documents.jsonl").read_bytes() == (Path(seed["output_dir"]) / "documents.jsonl").read_bytes()


@pytest.mark.parametrize("launcher", [REPO_ROOT / "main.py", REPO_ROOT / "scripts" / "run_pipeline.py"])
def test_cli_offline_run_with_preseeded_base_reuses_base_and_skips_better(tmp_path, launcher):
    """Exercise the single CLI command end-to-end offline: base reused, LLM/RTT skipped, deterministic+finalize run."""
    raw = _tiny_raw_config()
    raw["rtt_perturbation"]["enabled"] = False
    cfg_path = _write_config(tmp_path, raw, "cfg_cli.json")
    spec = orchestrator.load_orchestrator_config(cfg_path, repo_root=tmp_path)
    base_res = base_corpus.run_base_corpus(
        spec["base_cfg"], root=tmp_path, output_dir=tmp_path / "base", raw_cache_dir=tmp_path / "raw",
        log_dir=tmp_path / "logs_base", checkpoint_dir=tmp_path / "checkpoints",
        session=_make_base_session(), offline=False, echo=False, start_ticker=False, run_id="preseed",
    )
    assert base_res["complete"] and base_res["validation"]["ok"]
    args = [
        sys.executable, str(launcher),
        "--config", str(cfg_path), "--run-id", "cli-run", "--no-llm",
        "--out-dir", str(tmp_path / "out_cli"), "--base-out-dir", str(tmp_path / "base"),
        "--raw-cache-dir", str(tmp_path / "raw"), "--log-dir", str(tmp_path / "logs_cli"),
        "--checkpoint-dir", str(tmp_path / "checkpoints"),
        "--stage-checkpoint-dir", str(tmp_path / "stage_ckpt_cli"),
        "--run-dir", str(tmp_path / "runs_cli" / "cli-run"),
        "--llm-cache-dir", str(tmp_path / "llm_cache"), "--rtt-cache-dir", str(tmp_path / "rtt_cache"),
        "--argos-packages-dir", str(tmp_path / "argos"), "--export-dir", str(tmp_path / "exports_cli"),
        "--offline", "--quiet", "--progress-tick-seconds", "0", "--heartbeat-sec", "0.25",
    ]
    proc = subprocess.run(args, cwd=tmp_path, capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "[pipeline] FINAL status=completed" in proc.stdout
    out = tmp_path / "out_cli"
    assert orchestrator.validate_pilot_output(out) == []
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["pilot"]["run_id"] == "cli-run"
    assert manifest["acquisition"]["base_corpus"]["reused"] is True
    stages = {s["stage"]: s["status"] for s in manifest["pilot"]["stages"]}
    assert stages["base"] == "reused" and stages["better"] == "skipped"
    assert stages["llm"] == "skipped" and stages["rtt"] == "skipped"
    assert stages["deterministic"] == "done" and stages["finalize"] == "done"
    assert manifest["negatives"]["llm_perturbation"]["total_generated"] == 0
    assert manifest["negatives"]["rtt_perturbation"]["total_generated"] == 0
    assert manifest["config"]["no_llm"] is True
    assert manifest["pilot"]["heartbeat_sec"] == 0.25
    # --no-llm metadata normalized: no llm stages/rows/requested/shortfall claims.
    assert manifest["llm"]["stages"] == []
    assert manifest["llm"]["requests"] == 0 and manifest["llm"]["accepted"] == 0
    llm_stage_meta = manifest["stages"]["llm"]
    assert llm_stage_meta["enabled"] is False and llm_stage_meta["no_llm"] is True
    assert llm_stage_meta["requested"] == 0 and llm_stage_meta["generated"] == 0
    assert llm_stage_meta["shortfall"] == 0
    neg_llm = manifest["negatives"]["llm_perturbation"]
    assert neg_llm["enabled"] is False and neg_llm["no_llm"] is True
    assert neg_llm["total_requested"] == 0 and neg_llm["total_generated"] == 0
    assert neg_llm["total_shortfall"] == 0
    assert neg_llm["per_tier"]["sparse"]["requested"] == 0
    assert neg_llm["per_tier"]["sparse"]["shortfall"] == 0
    cli_prog = _jsonl(tmp_path / "logs_cli" / "cli-run" / "progress.jsonl")
    cli_run_start = next(r for r in cli_prog if r["stage"] == "pipeline" and r["event"] == "run_start")
    assert cli_run_start["heartbeat_sec"] == 0.25
    assert (tmp_path / "exports_cli" / "out_cli.zip").exists()


def test_validate_pilot_output_detects_tampering(tmp_path):
    raw = _tiny_raw_config()
    cfg_path = _write_config(tmp_path, raw)
    res = _run(tmp_path, cfg_path, "tamper-run")
    out = Path(res["out_dir"])
    assert orchestrator.validate_pilot_output(out) == []
    # Tamper a candidate label in place -> hash + semantic errors.
    cand = out / "candidates.jsonl"
    original = cand.read_bytes()
    rows = _jsonl(cand)
    target = next(r for r in rows if r["candidate_kind"] == "rtt_perturbed")
    target["candidate_kind"] = "better"
    target["group"] = "better"
    cand.write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))
    errors = orchestrator.validate_pilot_output(out)
    assert any("manifest sha256 mismatch for candidates.jsonl" in e for e in errors)
    assert any("forbidden in human-only output" in e or "better" in e.lower() for e in errors)
    cand.write_bytes(original)
    assert orchestrator.validate_pilot_output(out) == []
    # Remove a manifest file entry -> validator reports mismatch/missing entry.
    man_path = out / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["files"].pop("REPORT.md")
    man_path.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    assert any("manifest.files missing entry for REPORT.md" in e for e in orchestrator.validate_pilot_output(out))


# ------------------------------------------------------------------------------------------------
# Corrective delta: fail-closed budget guard, strong validation, checkpoint keys, heartbeat,
# refresh/output preflight, atomic export and normalized --no-llm metadata
# ------------------------------------------------------------------------------------------------


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _update_manifest_file_entry(out: Path, rel: str) -> None:
    man_path = out / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    entry = (man.get("files") or {}).get(rel)
    if isinstance(entry, dict):
        p = out / rel
        entry["bytes"] = p.stat().st_size
        entry["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        if rel.endswith(".jsonl"):
            entry["rows"] = sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
    man_path.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")


def _copy_out(tmp_path: Path, out: Path, name: str) -> Path:
    dst = tmp_path / name
    shutil.copytree(out, dst)
    return dst


def test_budget_guard_unpriced_model_fails_closed_and_concurrent_reservation(tmp_path):
    from synth_mqm.budget import BudgetGuard
    from synth_mqm.llm import LLMBudgetExceeded, LLMConfigError

    class _UnpricedBackend:
        name = "openai"
        model = "unpriced-test-model"

        def __init__(self):
            self.calls = []

        def complete_json(self, request_id, system, user, **kwargs):
            self.calls.append(request_id)
            raise AssertionError("unpriced backend must never be called")

    bad = _UnpricedBackend()
    with pytest.raises(LLMConfigError, match="unpriced"):
        BudgetGuard(bad, max_cost_usd=1.0, max_output_tokens=16)
    assert bad.calls == []

    class _BlockingPricedBackend:
        name = "openai"
        model = "gpt-6-luna"

        def __init__(self):
            self.calls: list[str] = []
            self.entered = threading.Event()
            self.release = threading.Event()
            self.cost_usd = 0.0001

        def complete_json(self, request_id, system, user, *, schema_name, schema, validator=None,
                          max_semantic_retries=None, max_output_tokens=None):
            self.calls.append(request_id)
            self.entered.set()
            assert self.release.wait(timeout=5.0)
            return ChatResponse(
                request_id=request_id, text="{}", parsed={"ok": True}, model=self.model,
                usage={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                cost_usd=self.cost_usd, cached=False, attempts=1, provider="test",
            )

    backend = _BlockingPricedBackend()
    guard = BudgetGuard(backend, max_cost_usd=100.0, max_semantic_retries=0, max_output_tokens=16)
    est = guard._call_upper_bound("system", "user", {}, 16, 0)
    assert est > 0
    guard.max_cost_usd = est * 1.5  # admits one in-flight call, denies a concurrent second
    seen: dict[str, Any] = {}

    def _first():
        try:
            seen["resp"] = guard.complete_json(
                "req-1", "system", "user", schema_name="s", schema={}, max_semantic_retries=0,
                max_output_tokens=16,
            )
        except Exception as exc:  # noqa: BLE001
            seen["err"] = exc

    t = threading.Thread(target=_first)
    t.start()
    assert backend.entered.wait(timeout=2.0)
    with pytest.raises(LLMBudgetExceeded):
        guard.complete_json("req-2", "system", "user", schema_name="s", schema={},
                            max_semantic_retries=0, max_output_tokens=16)
    assert backend.calls == ["req-1"]
    backend.release.set()
    t.join(timeout=5.0)
    assert "resp" in seen and "err" not in seen
    assert guard.spent_usd <= guard.max_cost_usd + 1e-12  # actual spend never exceeds cap
    assert guard.denied_calls >= 1
    with pytest.raises(LLMBudgetExceeded):
        guard.complete_json("req-3", "system", "user", schema_name="s", schema={},
                            max_semantic_retries=0, max_output_tokens=16)
    assert backend.calls == ["req-1"]


def test_validate_pilot_output_rejects_semantic_manifest_and_triplet_tampering(tmp_path):
    raw = _tiny_raw_config()
    cfg_path = _write_config(tmp_path, raw)
    res = _run(tmp_path, cfg_path, "tamper-strong")
    out = Path(res["out_dir"])
    assert orchestrator.validate_pilot_output(out) == []
    checked = 0

    def _check(name: str, mutator: Any, expected_any: list[str]) -> None:
        nonlocal checked
        d = _copy_out(tmp_path, out, f"t_{name}")
        mutator(d)
        errs = orchestrator.validate_pilot_output(d)
        assert any(any(exp in e for exp in expected_any) for e in errs), (name, errs[:20])
        checked += 1

    def _mut_jsonl(d: Path, rel: str, fn: Any) -> None:
        rows = _jsonl(d / rel)
        fn(rows)
        _write_rows(d / rel, rows)
        _update_manifest_file_entry(d, rel)

    def _mut_manifest(d: Path, fn: Any) -> None:
        mp = d / "manifest.json"
        man = json.loads(mp.read_text(encoding="utf-8"))
        fn(man)
        mp.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")

    # Deterministic row semantics: spans, n, type/severity, scores, note.
    def det_span(rows):
        r = next(x for x in rows if x["candidate_kind"] == "perturbed")
        e = next(e for e in r["annotations"]["errors"] if e["span_end"] > e["span_start"])
        e["span_text"] = str(e["span_text"]) + "X"
    _check("det_span", lambda d: _mut_jsonl(d, "candidates.jsonl", det_span),
           ["span text mismatch", "candidate slice", "bad span"])

    def det_n(rows):
        r = next(x for x in rows if x["candidate_kind"] == "perturbed")
        r["n_injected_errors"] = int(r["n_injected_errors"]) + 1
    _check("det_n", lambda d: _mut_jsonl(d, "candidates.jsonl", det_n),
           ["n_injected_errors", "expected 1 gold errors", "expected 2 gold errors"])

    def det_type(rows):
        r = next(x for x in rows if x["candidate_kind"] == "perturbed")
        r["annotations"]["errors"][0]["severity"] = "bogus"
    _check("det_type", lambda d: _mut_jsonl(d, "candidates.jsonl", det_type),
           ["error severity", "severity"])

    def det_scores(rows):
        r = next(x for x in rows if x["candidate_kind"] == "perturbed")
        r["annotations"]["scores"]["penalty_total"] = 999.0
    _check("det_scores", lambda d: _mut_jsonl(d, "candidates.jsonl", det_scores),
           ["scores", "penalty_total", "score_errors"])

    def det_note(rows):
        r = next(x for x in rows if x["candidate_kind"] == "perturbed")
        r["annotations"]["errors"][0]["note"] = ""
    _check("det_note", lambda d: _mut_jsonl(d, "candidates.jsonl", det_note),
           ["note missing/empty"])

    # LLM row metadata/replay/verifier tampering.
    def llm_edit(rows):
        r = next(x for x in rows if x["candidate_kind"] == "llm_perturbed")
        ed = r["annotations"]["llm"]["edits"][0]
        ed["edited_sentence"] = ed["original_sentence"]
    _check("llm_edit", lambda d: _mut_jsonl(d, "candidates.jsonl", llm_edit),
           ["LLM edit[0]", "not a valid single-edit payload", "replaying annotations.llm.edits"])

    def llm_err(rows):
        r = next(x for x in rows if x["candidate_kind"] == "llm_perturbed")
        r["annotations"]["errors"][0]["span_text"] = "TAMPERED"
    _check("llm_err", lambda d: _mut_jsonl(d, "candidates.jsonl", llm_err),
           ["LLM error span text mismatch", "LLM error"])

    def llm_prompt(rows):
        r = next(x for x in rows if x["candidate_kind"] == "llm_perturbed")
        r["annotations"]["llm"]["prompt_version"] = "perturb-v1"
    _check("llm_prompt", lambda d: _mut_jsonl(d, "candidates.jsonl", llm_prompt),
           ["LLM prompt_version", "prompt_version"])

    # RTT metadata/segment/replay tampering.
    def rtt_seg(rows):
        r = next(x for x in rows if x["candidate_kind"] == "rtt_perturbed")
        seg = r["annotations"]["rtt"]["segments"][0]
        seg["segment_end"] = int(seg["segment_start"]) + 1
    _check("rtt_seg", lambda d: _mut_jsonl(d, "candidates.jsonl", rtt_seg),
           ["RTT selection", "base_text[segment_start:segment_end]", "candidate_text"])

    def rtt_prov(rows):
        r = next(x for x in rows if x["candidate_kind"] == "rtt_perturbed")
        r["provenance"]["selection"]["density_tier"] = "bogus"
    _check("rtt_prov", lambda d: _mut_jsonl(d, "candidates.jsonl", rtt_prov),
           ["RTT provenance.selection.density_tier", "RTT provenance.selection"])

    def rtt_text(rows):
        r = next(x for x in rows if x["candidate_kind"] == "rtt_perturbed")
        r["candidate_text"] = r["candidate_text"] + " TAMPER"
    _check("rtt_text", lambda d: _mut_jsonl(d, "candidates.jsonl", rtt_text),
           ["candidate_text != base_text", "RTT selection candidate_text"])

    # Manifest negative requested/generated/shortfall/total/per-tier tampering.
    def man_det_total(man):
        man["negatives"]["multi_perturbation"]["total_generated"] += 1
    _check("man_det_total", lambda d: _mut_manifest(d, man_det_total),
           ["multi_perturbation.total_generated"])

    def man_det_tier(man):
        man["negatives"]["multi_perturbation"]["per_tier"]["sparse"]["requested"] += 1
    _check("man_det_tier", lambda d: _mut_manifest(d, man_det_tier),
           ["per_tier['sparse'] counts", "requested/generated/shortfall"])

    def man_llm_req(man):
        man["negatives"]["llm_perturbation"]["total_requested"] += 1
    _check("man_llm_req", lambda d: _mut_manifest(d, man_llm_req),
           ["llm_perturbation.total_requested"])

    def man_llm_short(man):
        man["negatives"]["llm_perturbation"]["total_shortfall"] += 1
    _check("man_llm_short", lambda d: _mut_manifest(d, man_llm_short),
           ["llm_perturbation.total_shortfall"])

    def man_rtt_total(man):
        man["negatives"]["rtt_perturbation"]["total_generated"] += 1
    _check("man_rtt_total", lambda d: _mut_manifest(d, man_rtt_total),
           ["rtt_perturbation.total_generated"])

    def man_rtt_docs(man):
        man["negatives"]["rtt_perturbation"]["docs_covered"] += 1
    _check("man_rtt_docs", lambda d: _mut_manifest(d, man_rtt_docs),
           ["rtt_perturbation.docs_covered"])

    def man_stage_llm(man):
        man["stages"]["llm"]["requested"] += 1
    _check("man_stage_llm", lambda d: _mut_manifest(d, man_stage_llm),
           ["manifest.stages.llm"])

    # Triplet text equality, document/anchor references and negative payloads.
    def trip_source_text(rows):
        rows[0]["source_text"] = "TAMPERED SOURCE"
    _check("trip_source_text", lambda d: _mut_jsonl(d, "triplets.jsonl", trip_source_text),
           ["source_text != source row candidate_text"])

    def trip_positive_text(rows):
        rows[0]["positive_text"] = "TAMPERED POSITIVE"
    _check("trip_positive_text", lambda d: _mut_jsonl(d, "triplets.jsonl", trip_positive_text),
           ["positive_text != positive row candidate_text"])

    def trip_doc_ref(rows):
        rows[0]["source_doc_id"] = "wrong:doc"
    _check("trip_doc_ref", lambda d: _mut_jsonl(d, "triplets.jsonl", trip_doc_ref),
           ["source_doc_id mismatch"])

    def trip_op(rows):
        rows[0]["negative_op"] = "bogus_op"
    _check("trip_op", lambda d: _mut_jsonl(d, "triplets.jsonl", trip_op),
           ["negative_op != negative row perturbation"])

    def trip_gold_errors(rows):
        t = next(x for x in rows if isinstance(x.get("gold_negative"), dict))
        t["gold_negative"]["errors"] = []
    _check("trip_gold_errors", lambda d: _mut_jsonl(d, "triplets.jsonl", trip_gold_errors),
           ["gold_negative errors differ from negative row"])
    assert checked >= 18


def test_llm_checkpoint_key_covers_runtime_generation_options(tmp_path):
    raw = _tiny_raw_config()
    cfg0 = _write_config(tmp_path, raw, "ckpt0.json")
    backend0 = _CachingCostedV2Backend()
    backend0.name = "replay"  # keep test execution deterministic/sequential
    res0 = _run(tmp_path, cfg0, "ckpt0", llm_backend=backend0)
    assert res0["ok"]
    seen = {p.resolve() for p in (tmp_path / "stage_ckpt").glob("*/llm_strength-*")}
    assert len(seen) == 1
    variants = [
        ("max_tokens", lambda r: r["pilot"].__setitem__("llm_max_output_tokens", 512)),
        ("retries", lambda r: r["llm"].__setitem__("max_semantic_retries", 1)),
        ("concurrency", lambda r: r["llm"].__setitem__("concurrency", 2)),
    ]
    for name, mutate in variants:
        r = copy.deepcopy(raw)
        mutate(r)
        r["pilot"]["out_dir"] = f"out_{name}"
        r["output"]["out_dir"] = f"out_{name}"
        cfgp = _write_config(tmp_path, r, f"ckpt_{name}.json")
        backend = _CachingCostedV2Backend()
        backend.name = "replay"
        res = _run(tmp_path, cfgp, f"ckpt-{name}", llm_backend=backend)
        assert res["ok"]
        now = {p.resolve() for p in (tmp_path / "stage_ckpt").glob("*/llm_strength-*")}
        new_dirs = now - seen
        assert new_dirs, name
        seen = now
        prog = _progress_records(tmp_path, f"ckpt-{name}")
        assert not any(r.get("stage") == "llm_strength" and r.get("event") == "checkpoint_hit" for r in prog), name


def test_heartbeat_override_and_single_progress_writer(tmp_path, monkeypatch):
    def _fail_pilot_progress(*args, **kwargs):
        raise AssertionError("orchestrator must inject its single RunProgress (no duplicate base ticker)")

    monkeypatch.setattr(base_corpus, "PilotProgress", _fail_pilot_progress)
    raw = _tiny_raw_config()
    cfg_path = _write_config(tmp_path, raw, "hb.json")
    res = _run(tmp_path, cfg_path, "hb-run", heartbeat_sec=0.5)
    assert res["ok"]
    base_man = json.loads((tmp_path / "base" / "manifest.json").read_text(encoding="utf-8"))
    assert base_man["run"]["heartbeat_sec"] == 0.5
    out = Path(res["out_dir"])
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert man["pilot"]["heartbeat_sec"] == 0.5
    prog = _progress_records(tmp_path, "hb-run")
    run_start = next(r for r in prog if r["stage"] == "pipeline" and r["event"] == "run_start")
    assert run_start["heartbeat_sec"] == 0.5
    assert all(r.get("run_id") == "hb-run" for r in prog)
    assert orchestrator.validate_pilot_output(out) == []


def test_refresh_pages_does_not_bypass_incompatible_base_conflict(tmp_path):
    raw = _tiny_raw_config()
    cfg_path = _write_config(tmp_path, raw, "cfg_base20.json")
    spec = orchestrator.load_orchestrator_config(cfg_path, repo_root=tmp_path)
    seed_res = base_corpus.run_base_corpus(
        spec["base_cfg"], root=tmp_path, output_dir=tmp_path / "base", raw_cache_dir=tmp_path / "raw",
        log_dir=tmp_path / "logs_base", checkpoint_dir=tmp_path / "checkpoints",
        session=_make_base_session(), offline=False, echo=False, start_ticker=False, run_id="seed",
    )
    assert seed_res["complete"]
    before = _tree_hashes(tmp_path / "base")
    raw2 = copy.deepcopy(raw)
    raw2["acquisition"]["min_words"] = 21
    cfg2 = _write_config(tmp_path, raw2, "cfg_min21.json")
    with pytest.raises(orchestrator.OutputConflictError, match="overwrite"):
        _run(tmp_path, cfg2, "refresh-conflict", refresh_pages=True)
    assert _tree_hashes(tmp_path / "base") == before
    assert not (tmp_path / "out").exists()
    res = _run(tmp_path, cfg2, "refresh-conflict", refresh_pages=True, overwrite=True)
    assert res["ok"]
    bm = json.loads((tmp_path / "base" / "manifest.json").read_text(encoding="utf-8"))
    assert bm["config"]["acquisition"]["min_words"] == 21
    assert bm["counts"]["anchors"] == 2
    assert orchestrator.validate_pilot_output(Path(res["out_dir"])) == []


def test_output_conflict_preflight_before_any_stage(tmp_path):
    raw = _tiny_raw_config()
    cfg_path = _write_config(tmp_path, raw, "conflict.json")
    out = tmp_path / "out"
    out.mkdir()
    (out / "manifest.json").write_text(json.dumps({
        "dataset_type": "triplets", "pilot": {"run_id": "foreign-run", "signature": "deadbeef"},
    }), encoding="utf-8")
    (out / "keep.txt").write_text("preserve", encoding="utf-8")
    backend = _CachingCostedV2Backend()
    translator = FakeRttTranslator(include_low_resource=True)
    with pytest.raises(orchestrator.OutputConflictError, match="overwrite"):
        _run(tmp_path, cfg_path, "preflight-conflict", llm_backend=backend, rtt_translator=translator)
    assert backend.calls == [] and backend.live_calls == []
    assert translator.calls == []
    assert not (tmp_path / "base").exists()
    assert not (tmp_path / "stage_ckpt").exists()
    assert (out / "keep.txt").read_text(encoding="utf-8") == "preserve"
    prog = _progress_records(tmp_path, "preflight-conflict")
    assert any(r["stage"] == "finalize" and r["event"] == "output_conflict" and r.get("preflight") for r in prog)


def test_export_zip_atomic_temp_verify_replace_and_rollback(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.txt").write_text("hello", encoding="utf-8")
    (data / "sub").mkdir()
    (data / "sub" / "b.txt").write_text("world", encoding="utf-8")
    exports = tmp_path / "exports"
    zip_path, sha, problems = orchestrator._export_dataset_zip(data, exports, "ds")
    assert problems == [] and zip_path.exists()
    sidecar = Path(str(zip_path) + ".sha256")
    assert sidecar.read_text(encoding="ascii") == f"{sha}  ds.zip\n"
    assert not [p for p in exports.iterdir() if p.name.startswith(".")]
    old_zip = zip_path.read_bytes()
    old_side = sidecar.read_bytes()
    (data / "a.txt").write_text("changed", encoding="utf-8")
    orig_replace = orchestrator.os.replace

    def flaky_replace(src, dst):
        if str(dst).endswith(".zip.sha256") and str(src).endswith(".tmp"):
            raise OSError("simulated sidecar replace failure")
        return orig_replace(src, dst)

    monkeypatch.setattr(orchestrator.os, "replace", flaky_replace)
    with pytest.raises(OSError, match="simulated"):
        orchestrator._export_dataset_zip(data, exports, "ds")
    assert zip_path.read_bytes() == old_zip and sidecar.read_bytes() == old_side
    assert not [p for p in exports.iterdir() if p.name.startswith(".")]
    exports2 = tmp_path / "exports2"
    with pytest.raises(OSError, match="simulated"):
        orchestrator._export_dataset_zip(data, exports2, "ds2")
    assert not (exports2 / "ds2.zip").exists() and not (exports2 / "ds2.zip.sha256").exists()
    assert not [p for p in exports2.iterdir() if p.name.startswith(".")]


def test_finalize_export_failure_restores_old_output_and_export(tmp_path, monkeypatch):
    raw = _tiny_raw_config()
    cfg1 = _write_config(tmp_path, raw, "atomic1.json")
    res1 = _run(tmp_path, cfg1, "atomic-run", llm_backend=_CachingCostedV2Backend())
    out = Path(res1["out_dir"])
    old_tree = _tree_hashes(out)
    zip_path = Path(res1["export"]["zip_path"])
    sidecar = Path(res1["export"]["sidecar"])
    old_zip, old_side = zip_path.read_bytes(), sidecar.read_bytes()
    raw2 = copy.deepcopy(raw)
    raw2["multi_perturbation"]["strength_tiers"]["sparse"]["count"] = 13
    cfg2 = _write_config(tmp_path, raw2, "atomic2.json")

    def _boom(prep):
        raise RuntimeError("simulated export publish failure")

    monkeypatch.setattr(orchestrator, "_publish_prepared_export", _boom)
    with pytest.raises(orchestrator.OrchestratorError, match="export publish failed"):
        _run(tmp_path, cfg2, "atomic-run", llm_backend=_CachingCostedV2Backend(), overwrite=True)
    assert _tree_hashes(out) == old_tree
    assert zip_path.read_bytes() == old_zip and sidecar.read_bytes() == old_side
    assert not [p for p in zip_path.parent.iterdir() if p.name.startswith(".")]
    assert not list(tmp_path.glob(".out.staging-*"))


@pytest.mark.parametrize(
    "bad_override",
    [
        {"max_output_tokens": 0},
        {"max_output_tokens": True},
        {"concurrency": 0},
        {"max_semantic_retries": -1},
        {"max_cost_usd": -1},
        {"max_cost_usd": float("nan")},
        {"max_cost_usd": float("inf")},
        {"rtt_max_hours": -1},
        {"heartbeat_sec": 0},
        {"heartbeat_sec": 31},
        {"backend": "bogus"},
        {"backend": "openai-batch"},
        {"model": "definitely-unpriced-model"},
    ],
    ids=lambda x: next(iter(x)).replace("_", "-") + "-" + str(next(iter(x.values()))),
)
def test_preflight_validates_effective_overrides_before_stages(tmp_path, bad_override):
    raw = _tiny_raw_config()
    cfg_path = _write_config(tmp_path, raw, "bad_override.json")
    backend = _CachingCostedV2Backend()
    translator = FakeRttTranslator(include_low_resource=True)
    with pytest.raises(ValueError):
        orchestrator.run_pipeline(
            cfg_path, run_id="bad-override", overrides={"overwrite": False, **bad_override},
            base_session=_make_base_session(), llm_backend=backend, rtt_translator=translator,
            repo_root=tmp_path, echo=False, start_ticker=False,
        )
    assert backend.calls == [] and translator.calls == []
    assert not (tmp_path / "base").exists() and not (tmp_path / "out").exists()


def test_preflight_replay_requires_file_before_stages(tmp_path):
    raw = _tiny_raw_config()
    raw["llm"]["backend"] = "replay"
    raw["llm"]["replay_file"] = None
    cfg_path = _write_config(tmp_path, raw, "replay_missing.json")
    with pytest.raises(ValueError, match="replay-file"):
        orchestrator.run_pipeline(
            cfg_path, run_id="bad-replay", overrides={"overwrite": False},
            base_session=_make_base_session(), llm_backend=None,
            rtt_translator=FakeRttTranslator(include_low_resource=True),
            repo_root=tmp_path, echo=False, start_ticker=False,
        )
    assert not (tmp_path / "base").exists() and not (tmp_path / "out").exists()


def test_cli_unknown_model_rejected_preflight_before_stages(tmp_path):
    raw = _tiny_raw_config()
    cfg_path = _write_config(tmp_path, raw, "cli_bad_model.json")
    args = [
        sys.executable, str(REPO_ROOT / "main.py"),
        "--config", str(cfg_path), "--run-id", "cli-bad-model", "--model", "definitely-unpriced-model",
        "--out-dir", str(tmp_path / "out_bad"), "--base-out-dir", str(tmp_path / "base_bad"),
        "--log-dir", str(tmp_path / "logs_bad"), "--run-dir", str(tmp_path / "runs_bad"),
        "--quiet",
    ]
    proc = subprocess.run(args, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120)
    assert proc.returncode == 2, proc.stderr[-1000:]
    assert "not priced" in proc.stderr
    assert not (tmp_path / "base_bad").exists() and not (tmp_path / "out_bad").exists()
