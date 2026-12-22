"""Offline tests for build progress heartbeat + stage checkpoint/resume (no network/API)."""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_llm_perturbation_triplets import (  # noqa: E402
    LLM_TEST_OPS,
    _FakeLLMBackend,
    _llm_unit_fixture,
    _write_llm_replay_fixture,
)
from test_perturbation_strength_tiers import (  # noqa: E402
    DTEST_OPS,
    _mini_base_fixture,
)
from test_triplets import _build_toy  # noqa: E402

from synth_mqm import triplets  # noqa: E402
from synth_mqm.build_progress import (  # noqa: E402
    BuildProgress,
    StageCheckpoint,
    compute_build_key,
    hash_payload,
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _det_cfg():
    return {
        "multi_perturbation": {
            "enabled": True,
            "strength_tiers": {
                "sparse": {"errors": [1, 2], "count": 11},
                "medium": {"errors": [3, 3], "count": 5, "distinct_sentences": True},
            },
            "ops": list(DTEST_OPS), "seed": 13,
        },
    }


def _llm_cfg():
    return {
        "llm_perturbation": {
            "enabled": True,
            "strength_tiers": {
                "sparse": {"edits": [1, 2], "count": 4},
                "medium": {"edits": [3, 4], "count": 2},
            },
            "ops": list(LLM_TEST_OPS), "seed": 13, "verify": True, "base_tier": "better",
        },
    }


def test_progress_writes_flushed_jsonl_echo_and_ticker(tmp_path):
    path = tmp_path / "progress.jsonl"
    stream = tmp_path / "echo.txt"
    with stream.open("w", encoding="utf-8") as fh:
        prog = BuildProgress(path, echo=True, tick_interval=0.05, stream=fh)
        try:
            assert prog.emit("stageA", "start", force=True, tier="sparse", n=1, percent=12.5)
            assert prog.emit("stageA", "event", force=True, message="hello", attempts=3)
            assert prog.heartbeat("stageA", event="hb", force=True, tier="sparse", generated=6) is True
            # Ticker emits at least one tick while idle (real time wait).
            deadline = time.time() + 2.0
            while time.time() < deadline:
                recs = _read_jsonl(path)
                if any(r["event"] == "tick" for r in recs):
                    break
                time.sleep(0.02)
        finally:
            prog.close()
    recs = _read_jsonl(path)
    assert recs[0]["event"] == "progress_session_start"
    assert recs[0]["schema_version"] == 1 and recs[0]["pid"]
    events = [r["event"] for r in recs]
    assert "start" in events and "event" in events and "hb" in events and "tick" in events
    for r in recs:
        assert {"ts", "elapsed_sec", "stage", "event"} <= set(r)
        assert r["elapsed_sec"] >= 0
    assert any(r["event"] == "event" and r["message"] == "hello" and r["attempts"] == 3 for r in recs)
    echo_lines = stream.read_text(encoding="utf-8").splitlines()
    assert any("[stageA] event: hello" in line for line in echo_lines)
    assert any("tier=sparse" in line for line in echo_lines)
    # File-only mode never touches stdout; throttled heartbeat skips immediate repeats unless forced.
    path2 = tmp_path / "progress2.jsonl"
    prog2 = BuildProgress(path2, echo=False, tick_interval=10.0, start_ticker=False)
    assert prog2.heartbeat("s", event="hb", force=True, tier="sparse", generated=4) is True
    assert prog2.heartbeat("s", event="hb", tier="sparse", generated=5) is False
    assert prog2.heartbeat("s", event="hb", force=True, tier="sparse", generated=6) is True
    prog2.emit("s", "e", value=1)
    prog2.close()
    recs2 = _read_jsonl(path2)
    assert [r["event"] for r in recs2] == ["progress_session_start", "hb", "hb", "e"]
    assert recs2[-1]["value"] == 1


def test_build_key_changes_with_config_seed_and_code(tmp_path):
    root = tmp_path / "repo"
    (root / "a.py").parent.mkdir(parents=True)
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")
    cfg = {"name": "toy", "seed": 13, "nested": {"a": [1, 2]}}
    kw = dict(backend="replay", model="m", reasoning_effort="low", no_llm=False,
              code_root=root, code_files=("a.py",))
    k1 = compute_build_key(cfg, 13, **kw)
    k1b = compute_build_key(copy.deepcopy(cfg), 13, **kw)
    assert k1 == k1b
    assert compute_build_key(dict(cfg, seed=14), 13, **kw) != k1
    assert compute_build_key(cfg, 14, **kw) != k1
    assert compute_build_key(dict(cfg, nested={"a": [1, 3]}), 13, **kw) != k1
    assert compute_build_key(cfg, 13, **dict(kw, backend="openai")) != k1
    assert compute_build_key(cfg, 13, **dict(kw, model="other")) != k1
    assert compute_build_key(cfg, 13, **dict(kw, reasoning_effort="high")) != k1
    assert compute_build_key(cfg, 13, **dict(kw, no_llm=True)) != k1
    (root / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert compute_build_key(cfg, 13, **kw) != k1
    assert hash_payload({"b": 1, "a": 2}) == hash_payload({"a": 2, "b": 1})


def test_stage_checkpoint_roundtrip_atomic_and_stale_rejection(tmp_path):
    root = tmp_path / "ckpt"
    key = "k" * 64
    deps = hash_payload({"deps": 1})
    ck = StageCheckpoint(root, key, "deterministic", deps_hash=deps)
    assert ck.load_unit("sparse-n1") is None
    path = ck.save_unit("sparse-n1", {"rows": [{"id": 1}], "rows_count": 1})
    assert path is not None and path.exists()
    assert not list(path.parent.glob("*.tmp*"))
    assert ck.load_unit("sparse-n1") == {"rows": [{"id": 1}], "rows_count": 1}
    # New key/deps/stage directory isolates checkpoints (invalidation).
    assert StageCheckpoint(root, "other", "deterministic", deps_hash=deps).load_unit("sparse-n1") is None
    assert StageCheckpoint(root, key, "deterministic", deps_hash="0" * 64).load_unit("sparse-n1") is None
    assert StageCheckpoint(root, key, "llm_strength", deps_hash=deps).load_unit("sparse-n1") is None
    # Tampered / wrong-key file is a miss, never a crash.
    path.write_text(json.dumps({"schema_version": 1, "build_key": "bad", "stage": "deterministic",
                                "deps_hash": deps, "unit": "sparse-n1", "data": {"rows": []}}),
                    encoding="utf-8")
    assert ck.load_unit("sparse-n1") is None
    path.write_text("{not-json", encoding="utf-8")
    assert ck.load_unit("sparse-n1") is None
    # Disabled checkpoint never writes/reads.
    dis = StageCheckpoint(root, key, "deterministic", deps_hash=deps, enabled=False)
    assert dis.save_unit("u", {"x": 1}) is None and dis.load_unit("u") is None


def test_deterministic_strength_checkpoint_resume_identical_and_skips_work(tmp_path):
    anchors, base_rows, langs = _mini_base_fixture()
    cfg = _det_cfg()
    prog_full_path = tmp_path / "full.jsonl"
    prog_full = BuildProgress(prog_full_path, echo=False, tick_interval=0, start_ticker=False)
    ckpt1 = StageCheckpoint(tmp_path / "ckpt", "key1", "deterministic", deps_hash="d1", progress=prog_full)
    rows_full, info_full = triplets.build_strength_tier_negative_rows(
        anchors, base_rows, langs, cfg, 13, progress=prog_full, checkpoint=ckpt1,
    )
    prog_full.close()
    assert rows_full and len(rows_full) > 0
    full_events = _read_jsonl(prog_full_path)
    assert sum(1 for e in full_events if e["event"] == "n_done") == 3  # sparse-n1/n2 + medium-n3
    assert sum(1 for e in full_events if e["event"] == "checkpoint_saved") == 3
    assert all("elapsed_sec" in e and "stage" in e for e in full_events)
    saved_files = sorted((tmp_path / "ckpt").rglob("*.json"))
    assert len(saved_files) == 3

    # Simulate a crash after the first unit only: copy one unit file to a fresh key dir.
    ckpt2_root = tmp_path / "ckpt_resume"
    first_unit = next(f for f in saved_files if f.name == "sparse-n1.json")
    dest = ckpt2_root / "key1" / "deterministic-d1" / first_unit.name
    dest.parent.mkdir(parents=True)
    dest.write_text(first_unit.read_text(encoding="utf-8"), encoding="utf-8")
    prog_res_path = tmp_path / "resume.jsonl"
    prog_res = BuildProgress(prog_res_path, echo=False, tick_interval=0, start_ticker=False)
    ckpt2 = StageCheckpoint(ckpt2_root, "key1", "deterministic", deps_hash="d1", progress=prog_res)
    rows_res, info_res = triplets.build_strength_tier_negative_rows(
        anchors, base_rows, langs, cfg, 13, progress=prog_res, checkpoint=ckpt2,
    )
    prog_res.close()
    assert rows_res == rows_full and info_res == info_full
    res_events = _read_jsonl(prog_res_path)
    hits = [e for e in res_events if e["event"] == "checkpoint_hit"]
    assert [e["unit"] for e in hits] == ["sparse-n1"]
    assert {e["unit"] for e in res_events if e["event"] == "n_start"} == {"sparse-n2", "medium-n3"}
    assert sum(1 for e in res_events if e["event"] == "n_done") == 2

    # Second run on the complete checkpoint: all units hit, no n_start, identical output.
    prog_hit_path = tmp_path / "allhit.jsonl"
    prog_hit = BuildProgress(prog_hit_path, echo=False, tick_interval=0, start_ticker=False)
    ckpt3 = StageCheckpoint(tmp_path / "ckpt", "key1", "deterministic", deps_hash="d1", progress=prog_hit)
    rows_hit, info_hit = triplets.build_strength_tier_negative_rows(
        anchors, base_rows, langs, cfg, 13, progress=prog_hit, checkpoint=ckpt3,
    )
    prog_hit.close()
    assert rows_hit == rows_full and info_hit == info_full
    hit_events = _read_jsonl(prog_hit_path)
    assert sum(1 for e in hit_events if e["event"] == "checkpoint_hit") == 3
    assert not any(e["event"] == "n_start" for e in hit_events)

    # Different deps hash invalidates checkpoint: everything regenerates.
    ckpt4 = StageCheckpoint(tmp_path / "ckpt", "key1", "deterministic", deps_hash="different")
    assert ckpt4.load_unit("sparse-n1") is None


def test_llm_strength_checkpoint_resume_identical_calls_and_skips_work(tmp_path):
    anchors, base_rows, langs = _llm_unit_fixture()
    cfg = _llm_cfg()
    prog_full_path = tmp_path / "llm_full.jsonl"
    prog_full = BuildProgress(prog_full_path, echo=False, tick_interval=0, start_ticker=False)
    ckpt1 = StageCheckpoint(tmp_path / "ckpt", "llmkey", "llm_strength", deps_hash="ld1", progress=prog_full)
    calls: list[dict] = []
    failures: list[dict] = []
    rows_full, info_full = triplets.build_llm_perturb_rows(
        _FakeLLMBackend(), anchors, base_rows, langs, cfg, 13,
        calls=calls, failures=failures, progress=prog_full, checkpoint=ckpt1,
    )
    prog_full.close()
    assert rows_full
    assert calls
    full_events = _read_jsonl(prog_full_path)
    assert sum(1 for e in full_events if e["event"] == "n_done") == 4
    assert all(("calls" in e and "percent" in e) for e in full_events if e["event"] in ("n_done", "tier_done"))

    # Resume from a checkpoint containing only the first unit.
    saved_files = sorted((tmp_path / "ckpt").rglob("*.json"))
    assert len(saved_files) == 4
    ckpt2_root = tmp_path / "ckpt_resume"
    first_unit = next(f for f in saved_files if f.name == "sparse-n1.json")
    dest = ckpt2_root / "llmkey" / "llm_strength-ld1" / first_unit.name
    dest.parent.mkdir(parents=True)
    dest.write_text(first_unit.read_text(encoding="utf-8"), encoding="utf-8")
    prog_res_path = tmp_path / "llm_resume.jsonl"
    prog_res = BuildProgress(prog_res_path, echo=False, tick_interval=0, start_ticker=False)
    ckpt2 = StageCheckpoint(ckpt2_root, "llmkey", "llm_strength", deps_hash="ld1", progress=prog_res)
    calls_res: list[dict] = []
    failures_res: list[dict] = []
    rows_res, info_res = triplets.build_llm_perturb_rows(
        _FakeLLMBackend(), anchors, base_rows, langs, cfg, 13,
        calls=calls_res, failures=failures_res, progress=prog_res, checkpoint=ckpt2,
    )
    prog_res.close()
    assert rows_res == rows_full
    assert calls_res == calls
    assert failures_res == failures
    assert info_res == info_full
    res_events = _read_jsonl(prog_res_path)
    hits = [e for e in res_events if e["event"] == "checkpoint_hit"]
    assert [e["unit"] for e in hits] == ["sparse-n1"]
    assert sum(1 for e in res_events if e["event"] == "n_done") == 3

    # Full-hit re-run restores all calls and rows without touching the backend.
    prog_hit_path = tmp_path / "llm_allhit.jsonl"
    prog_hit = BuildProgress(prog_hit_path, echo=False, tick_interval=0, start_ticker=False)
    ckpt3 = StageCheckpoint(tmp_path / "ckpt", "llmkey", "llm_strength", deps_hash="ld1", progress=prog_hit)
    calls_hit: list[dict] = []
    rows_hit, info_hit = triplets.build_llm_perturb_rows(
        _FakeLLMBackend(), anchors, base_rows, langs, cfg, 13,
        calls=calls_hit, progress=prog_hit, checkpoint=ckpt3,
    )
    prog_hit.close()
    assert rows_hit == rows_full and calls_hit == calls and info_hit == info_full
    hit_events = _read_jsonl(prog_hit_path)
    assert sum(1 for e in hit_events if e["event"] == "checkpoint_hit") == 4
    assert not any(e["event"] == "n_start" for e in hit_events)


def test_build_triplets_e2e_progress_and_checkpoint_reuse(tmp_path, monkeypatch):
    ops = list(LLM_TEST_OPS)[:6]
    fixture = _write_llm_replay_fixture(
        tmp_path, anchors_n=1, ops=ops, counts={"1": "all", "2": "all", "3": "all"}, verify=True,
    )
    patch = {
        "multi_perturbation": {
            "enabled": True,
            "strength_tiers": {
                "sparse": {"errors": [1, 2], "count": 4},
                "medium": {"errors": [3, 3], "count": 1, "distinct_sentences": True},
            },
            "ops": list(DTEST_OPS), "seed": 13,
        },
        "llm_perturbation": {
            "enabled": True,
            "strength_tiers": {
                "sparse": {"edits": [1, 2], "count": 2},
                "medium": {"edits": [3, 3], "count": 1},
            },
            "ops": ops, "seed": 13, "verify": True, "base_tier": "better",
        },
        "triplets": {
            "source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
            "pairs_per_anchor": 4, "negatives_per_positive": 3,
            "multi_negatives_per_positive": 0, "negative_ops": list(DTEST_OPS),
        },
    }
    out1 = _build_toy(tmp_path, monkeypatch, anchors_n=1, fixture=fixture, build_dir="out1", patch=patch)
    progress_path = tmp_path / "data" / "cache" / "v4_build_progress.jsonl"
    recs1 = _read_jsonl(progress_path)
    stages_events = {(r["stage"], r["event"]) for r in recs1}
    assert ("build", "progress_session_start") in stages_events
    assert ("deterministic", "stage_start") in stages_events
    assert ("deterministic", "tier_start") in stages_events
    assert ("deterministic", "n_start") in stages_events
    assert ("deterministic", "n_done") in stages_events
    assert ("deterministic", "stage_done") in stages_events
    assert ("llm_strength", "stage_start") in stages_events
    assert ("llm_strength", "n_done") in stages_events
    assert ("llm_strength", "stage_done") in stages_events
    assert ("sampling", "done") in stages_events and ("build", "done") in stages_events
    assert all("elapsed_sec" in r for r in recs1)
    # Checkpoints written under data/cache/v4_build/<build_key>/<stage>-<deps>/.
    build_keys = [p.name for p in (tmp_path / "data" / "cache" / "v4_build").iterdir() if p.is_dir()]
    assert len(build_keys) == 1 and len(build_keys[0]) == 64
    ckpt_files = sorted((tmp_path / "data" / "cache" / "v4_build").rglob("*.json"))
    stage_dirs = {p.parent.name.split("-", 1)[0] for p in ckpt_files}
    assert {"deterministic", "llm_strength"} <= stage_dirs

    # Restart with the same config/data dir: stages reuse checkpoints, identical rows/triplets.
    out2 = _build_toy(tmp_path, monkeypatch, anchors_n=1, fixture=fixture, build_dir="out2", patch=patch)
    recs2 = _read_jsonl(progress_path)
    new_recs = recs2[len(recs1):]
    new_hits = [r for r in new_recs if r["event"] == "checkpoint_hit"]
    hit_units = {(r["stage"], r.get("unit")) for r in new_hits}
    assert ("deterministic", "sparse-n1") in hit_units
    assert ("deterministic", "sparse-n2") in hit_units
    assert ("llm_strength", "sparse-n1") in hit_units
    assert ("llm_strength", "sparse-n2") in hit_units
    assert not any(r["event"] == "n_start" for r in new_recs if r["stage"] in ("deterministic", "llm_strength"))
    assert (out1 / "candidates.jsonl").read_text(encoding="utf-8") == (out2 / "candidates.jsonl").read_text(encoding="utf-8")
    assert (out1 / "triplets.jsonl").read_text(encoding="utf-8") == (out2 / "triplets.jsonl").read_text(encoding="utf-8")

    # A config change (tier count) yields a new build key and no checkpoint hits.
    patch_changed = copy.deepcopy(patch)
    patch_changed["multi_perturbation"]["strength_tiers"]["medium"]["count"] = 0
    out3 = _build_toy(tmp_path, monkeypatch, anchors_n=1, fixture=fixture, build_dir="out3", patch=patch_changed)
    recs3 = _read_jsonl(progress_path)
    new3 = recs3[len(recs2):]
    assert not any(r["event"] == "checkpoint_hit" for r in new3)
    assert len([p for p in (tmp_path / "data" / "cache" / "v4_build").iterdir() if p.is_dir()]) == 2
    assert (out3 / "candidates.jsonl").exists()
