"""Offline tests for canonical candidate groups, HF subsets and document group counts."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_triplets import (  # noqa: E402
    LANGS,
    _build_toy,
    _jsonl,
    _load_validator,
    _write_jsonl,
    _write_replay_fixture,
)

from synth_mqm import triplets  # noqa: E402


def _resync(d: Path) -> None:
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    for rel, info in list(manifest["files"].items()):
        p = d / rel
        if not p.exists():
            continue
        info["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        info["bytes"] = p.stat().st_size
        info["rows"] = sum(1 for _ in p.open(encoding="utf-8"))
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


def test_grouped_subsets_document_groups_and_partitions(tmp_path, monkeypatch):
    fixture = _write_replay_fixture(tmp_path, anchors_n=2)
    out = _build_toy(tmp_path, monkeypatch, anchors_n=2, fixture=fixture)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    rows = _jsonl(out / "candidates.jsonl")
    trips = _jsonl(out / "triplets.jsonl")
    docs = _jsonl(out / "documents.jsonl")
    expected_groups = list(triplets.CANDIDATE_GROUPS)

    # every candidate row carries canonical group; negatives also carry negative_family
    for r in rows:
        exp_group = triplets.CANDIDATE_GROUP_BY_KIND[r["candidate_kind"]]
        assert r["group"] == exp_group
        if exp_group in triplets.NEGATIVE_GROUPS:
            assert r["negative_family"] == triplets.NEGATIVE_FAMILY_BY_GROUP[exp_group]
        else:
            assert "negative_family" not in r
    assert all(r["group"] != "better" for r in rows if r["lang"] == "en")
    assert not any(r["group"] == "negative_rtt" for r in rows)  # RTT disabled in this toy build

    # groups block and counts
    gb = manifest["groups"]
    assert gb["order"] == expected_groups == [
        "positive", "better", "negative_rule_based", "negative_llm", "negative_rtt",
    ]
    assert set(gb["definitions"]) == set(expected_groups)
    assert gb["definitions"]["negative_rtt"]["negative_family"] == "rtt"
    assert gb["definitions"]["negative_rtt"]["candidate_kinds"] == ["rtt_perturbed"]
    counts = {g: sum(1 for r in rows if r["group"] == g) for g in expected_groups}
    assert gb["counts"] == counts
    assert counts["positive"] == 2 * len(LANGS) == 16
    assert counts["better"] == 2 * (len(LANGS) - 2) == 12  # ja BETTER rejected in toy fixture
    assert counts["negative_rtt"] == 0
    assert manifest["counts"]["by_group"] == counts
    assert manifest["counts"]["by_triplet_negative_group"] == {
        g: sum(1 for t in trips if t["negative_group"] == g)
        for g in expected_groups if any(t["negative_group"] == g for t in trips)
    }
    assert gb["subset_files"] == {
        g: f"subsets/{g}.jsonl" for g in expected_groups if counts[g] > 0
    }
    assert "negative_rtt" in gb["empty_groups"]
    assert not (out / "subsets" / "negative_rtt.jsonl").exists()
    assert gb["document_groups_file"] == "subsets/document_groups.jsonl"

    # exact deterministic-order partitions of candidates.jsonl
    for g in expected_groups:
        if counts[g] == 0:
            continue
        rel = f"subsets/{g}.jsonl"
        assert manifest["files"][rel]["rows"] == counts[g]
        assert manifest["files"][rel]["bytes"] == (out / rel).stat().st_size
        assert manifest["files"][rel]["sha256"] == hashlib.sha256((out / rel).read_bytes()).hexdigest()
        assert _jsonl(out / rel) == [r for r in rows if r["group"] == g]

    # documents.jsonl group_counts + English no-better
    assert len(docs) == 16
    for d in docs:
        assert set(d["group_counts"]) == set(expected_groups)
        assert d["group_counts"]["positive"] == 1
        if d["lang"] in ("en", "ja"):
            assert d["group_counts"]["better"] == 0
        else:
            assert d["group_counts"]["better"] == 1
        assert d["group_counts"]["negative_rtt"] == 0
        for g in expected_groups:
            assert d["group_counts"][g] == sum(
                1 for r in rows if r["doc_id"] == d["doc_id"] and r["group"] == g
            )

    # document_groups.jsonl: one row per doc with metadata, counts, record ids
    dg_rows = _jsonl(out / "subsets" / "document_groups.jsonl")
    assert len(dg_rows) == len(docs)
    for doc, dg in zip(docs, dg_rows, strict=True):
        assert dg["doc_id"] == doc["doc_id"] and dg["url"] == doc["url"] and dg["text"] == doc["text"]
        assert dg["group_counts"] == doc["group_counts"]
        for g in expected_groups:
            assert dg["group_record_ids"][g] == [
                r["record_id"] for r in rows if r["doc_id"] == doc["doc_id"] and r["group"] == g
            ]

    # triplets carry negative_group matching their negative row
    row_by_id = {r["record_id"]: r for r in rows}
    for t in trips:
        assert t["negative_group"] == row_by_id[t["negative_record_id"]]["group"]
    assert all(t["negative_group"] in ("negative_rule_based", "negative_llm") for t in trips)
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    html_text = (out / "reader.html").read_text(encoding="utf-8")
    assert "Candidate groups / HF subsets" in report and "negative_rule_based" in report
    assert "Candidate groups / HF subsets" in html_text and "document_groups.jsonl" in html_text
    validator = _load_validator()
    assert validator.validate(out) == []


def test_validator_group_subset_and_document_group_tamper_cases(tmp_path, monkeypatch):
    fixture = _write_replay_fixture(tmp_path, anchors_n=2)
    out = _build_toy(tmp_path, monkeypatch, anchors_n=2, fixture=fixture)
    validator = _load_validator()
    assert validator.validate(out) == []

    def _copy(name: str) -> Path:
        d = tmp_path / name
        shutil.copytree(out, d)
        return d

    # 1. candidate group mismatch + negative_family mismatch (hash-resynced)
    d = _copy("grp_row")
    rows = _jsonl(d / "candidates.jsonl")
    lrow = next(r for r in rows if r["candidate_kind"] == "perturbed")
    lrow["group"] = "negative_llm"
    lrow["negative_family"] = "llm"
    _write_jsonl(d / "candidates.jsonl", rows)
    _resync(d)
    errs = validator.validate(d)
    assert not any("sha256 mismatch" in e for e in errs), errs[:5]
    assert any("group 'negative_llm' != expected 'negative_rule_based'" in e for e in errs), errs[:5]

    d = _copy("grp_family")
    rows = _jsonl(d / "candidates.jsonl")
    lrow = next(r for r in rows if r["candidate_kind"] == "perturbed")
    lrow["negative_family"] = "llm"
    _write_jsonl(d / "candidates.jsonl", rows)
    _resync(d)
    errs = validator.validate(d)
    assert not any("sha256 mismatch" in e for e in errs), errs[:5]
    assert any("negative_family 'llm' != expected 'rule_based'" in e for e in errs), errs[:5]

    # 2. triplet negative_group mismatch (hash-resynced)
    d = _copy("grp_triplet")
    trips = _jsonl(d / "triplets.jsonl")
    trips[0]["negative_group"] = "negative_llm"
    _write_jsonl(d / "triplets.jsonl", trips)
    _resync(d)
    errs = validator.validate(d)
    assert not any("sha256 mismatch" in e for e in errs), errs[:5]
    assert any("negative_group 'negative_llm'" in e for e in errs), errs[:5]

    # 3. subset missing / extra / tampered (hash-resynced where file remains)
    d = _copy("grp_subset_missing")
    (d / "subsets" / "positive.jsonl").unlink()
    _resync(d)
    errs = validator.validate(d)
    assert any("manifest.files entry 'subsets/positive.jsonl' file missing" in e for e in errs), errs[:5]
    assert any("missing group subset file: subsets/positive.jsonl" in e for e in errs), errs[:5]

    d = _copy("grp_subset_extra")
    shutil.copyfile(d / "subsets" / "positive.jsonl", d / "subsets" / "negative_rtt.jsonl")
    errs = validator.validate(d)
    assert any("unexpected group subset jsonl file" in e for e in errs), errs[:5]
    assert any("unexpected group subset jsonl file" in e and "negative_rtt.jsonl" in e for e in errs), errs[:5]

    d = _copy("grp_subset_tampered")
    rows = _jsonl(d / "subsets" / "negative_rule_based.jsonl")
    rows[0]["candidate_text"] = rows[0]["candidate_text"] + " TAMPER"
    _write_jsonl(d / "subsets" / "negative_rule_based.jsonl", rows)
    _resync(d)
    errs = validator.validate(d)
    assert not any("sha256 mismatch" in e for e in errs), errs[:5]
    assert any("group subset subsets/negative_rule_based.jsonl is not an exact" in e for e in errs), errs[:5]

    # 4. documents group_counts + document_groups mismatch (hash-resynced)
    d = _copy("grp_doc_counts")
    docs = _jsonl(d / "documents.jsonl")
    en_doc = next(x for x in docs if x["lang"] == "en")
    en_doc["group_counts"]["better"] = 3
    _write_jsonl(d / "documents.jsonl", docs)
    _resync(d)
    errs = validator.validate(d)
    assert not any("sha256 mismatch" in e for e in errs), errs[:5]
    assert any("group_counts['better'] 3 != actual 0" in e for e in errs), errs[:5]
    assert any("English doc must have group_counts.better == 0" in e for e in errs), errs[:5]

    d = _copy("grp_doc_groups")
    dg = _jsonl(d / "subsets" / "document_groups.jsonl")
    dg[0]["group_record_ids"]["positive"] = ["wrong:record:id"]
    _write_jsonl(d / "subsets" / "document_groups.jsonl", dg)
    _resync(d)
    errs = validator.validate(d)
    assert not any("sha256 mismatch" in e for e in errs), errs[:5]
    assert any("group_record_ids != actual candidate rows" in e for e in errs), errs[:5]

    d = _copy("grp_doc_groups_extra_key_later_row")
    dg = _jsonl(d / "subsets" / "document_groups.jsonl")
    dg[1]["unexpected_extra_key"] = "bad"
    _write_jsonl(d / "subsets" / "document_groups.jsonl", dg)
    _resync(d)
    errs = validator.validate(d)
    assert not any("sha256 mismatch" in e for e in errs), errs[:5]
    assert any("document_groups.jsonl row 1" in e and "unexpected key(s)" in e for e in errs), errs[:5]

    # 5. manifest groups counts / files tamper
    d = _copy("grp_manifest_counts")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    manifest["groups"]["counts"]["positive"] = 999
    manifest["groups"]["subset_files"]["negative_llm"] = "subsets/negative_llm.jsonl"
    manifest["counts"]["by_group"]["better"] = 999
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    errs = validator.validate(d)
    assert any("manifest.groups.counts" in e for e in errs), errs[:5]
    assert any("manifest.groups.subset_files" in e for e in errs), errs[:5]
    assert any("manifest counts.by_group != actual" in e for e in errs), errs[:5]
