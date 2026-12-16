"""End-to-end pipeline test with the offline replay backend (no network, no API key)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from synth_mqm import cli, topics
from synth_mqm.llm_perturb import select_op_sentences

WIKI_FIXTURE = {
    "Test Medicine": {
        "title": "Test Medicine", "description": "Branch of science that studies hearing and disorders",
        "categories": ["Audiology", "Hearing", "Medical specialties"],
    },
    "Test Economics": {
        "title": "Test Economics", "description": "Cost added by producing one additional unit of a product",
        "categories": ["Costs", "Marginal concepts"],
    },
}


def _make_doc(doc_id, title, target_text, source_text):
    return {
        "doc_id": doc_id, "source_lang": "en", "target_lang": "is",
        "source_text": source_text, "mt_text": target_text.replace("was", "were", 1), "target_text": target_text,
        "meta": {
            "translationId": doc_id, "sourceTitle": title, "targetTitle": title,
            "sourceURL": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
            "targetURL": f"https://is.wikipedia.org/wiki/{title.replace(' ', '_')}",
            "publishedDate": "20200101000000", "sourceRevisionId": "1", "targetRevisionId": "2",
        },
        "sections": [{"seq": 0, "section_id": "s0", "source": source_text, "mt": target_text.replace("was", "were", 1),
                      "mt_engine": "TestMT", "target": target_text}],
        "stats": {
            "n_records": 1, "n_nonempty_sections": 1, "n_source_sections": 1, "n_target_sections": 1, "n_mt_sections": 1,
            "source_words": len(source_text.split()), "target_words": len(target_text.split()), "mt_words": len(target_text.split()),
            "source_chars": len(source_text), "target_chars": len(target_text),
            "mt_coverage_sections": 1.0, "mt_coverage_words": 1.0, "target_source_length_ratio": 1.0,
            "pe_edit_rate_mt_to_target": 0.2, "source_sentences_approx": 2, "target_sentences_approx": 2,
            "mt_engines": {"TestMT": 1},
        },
    }


def _prepare_workspace(tmp_path: Path):
    data_dir = tmp_path / "data"
    pilot_dir = data_dir / "pilot" / "en2is"
    pilot_dir.mkdir(parents=True)
    target1 = ("The doctor treated 25 patients in 1990. She gave them medicine and they felt better every day. "
               "Nurses checked the results carefully and wrote notes.\n\nThis second paragraph remains unchanged.")
    source1 = ("The physician treated 25 patients in 1990. She gave them medicine and they improved every day. "
               "Nurses checked the results carefully and wrote notes.\n\nThis second paragraph remains unchanged.")
    target2 = ("The total cost was 40 in 1995 and the price was low. Buyers compared 2 offers, which mattered a lot. "
               "Sellers adjusted their plans quickly.\n\nAnother paragraph stays here.")
    source2 = ("The total cost was 40 in 1995 and the price was high. Buyers compared 2 offers, which mattered a lot. "
               "Sellers adjusted their plans quickly.\n\nAnother paragraph stays here.")
    doc1 = _make_doc("m1", "Test Medicine", target1, source1)
    doc2 = _make_doc("e1", "Test Economics", target2, source2)
    docs_path = pilot_dir / "pilot_docs.jsonl"
    docs_path.write_text("\n".join(json.dumps(d) for d in (doc1, doc2)) + "\n", encoding="utf-8")

    # replay fixture: improvement for both docs, one accepted negation perturbation, one skipped
    sent1 = select_op_sentences(target1, ["negation"], 13, "m1")["negation"]
    words = sent1.split()
    edited1 = words[0] + " not " + " ".join(words[1:])
    improved2 = target2.replace("price was low", "price was high")

    fixture = tmp_path / "replay.jsonl"
    entries = [
        {"request_id": "improve:en2is:m1:improve-v1", "response": {"doc_id": "m1", "improved_text": target1, "edits": []}},
        {"request_id": "improve:en2is:e1:improve-v1", "response": {"doc_id": "e1", "improved_text": improved2, "edits": [
            {"original": "price was low", "improved": "price was high", "category": "accuracy/mistranslation", "severity": "major", "reason": "source says high"}
        ]}},
        {"request_id": "perturb:en2is:m1:negation:perturb-v1", "response": {"edited_sentence": edited1, "note": "inserted not"}},
        {"request_id": "perturb:en2is:e1:negation:perturb-v1", "response": {"skip": True, "reason": "test skip"}},
    ]
    fixture.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
    return data_dir, docs_path, fixture


def test_e2e_replay_build_is_deterministic(tmp_path, monkeypatch):
    data_dir, docs_path, fixture = _prepare_workspace(tmp_path)

    def fake_fetch(title, **kwargs):
        t = title.replace("_", " ")
        if t not in WIKI_FIXTURE:
            raise AssertionError(f"unexpected wiki title {t!r}")
        return dict(WIKI_FIXTURE[t], lang="en")

    monkeypatch.setattr(topics, "fetch_wikipedia_metadata", fake_fetch)
    monkeypatch.setattr(topics.time, "sleep", lambda *_: None)

    def run(out_dir: Path) -> int:
        return cli.main([
            "build-dataset", "--lp", "en2is", "--name", "toy", "--docs-jsonl", str(docs_path),
            "--data-dir", str(data_dir), "--out-dir", str(out_dir),
            "--topics", "Medicine & Health,Business & economics", "--num-docs", "2", "--seed", "13",
            "--backend", "replay", "--replay-file", str(fixture), "--llm-ops", "negation",
        ])

    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    assert run(out1) == 0
    assert run(out2) == 0

    for fname in ("documents.jsonl", "candidates.jsonl", "manifest.json", "usage.json", "failures.jsonl",
                  "REPORT.md", "audit_sheet.csv", "LICENSE-DATA.md", "reader.html"):
        assert (out1 / fname).exists(), fname
        assert (out1 / fname).stat().st_size > 0, fname

    docs = [json.loads(line) for line in (out1 / "documents.jsonl").open(encoding="utf-8")]
    assert [d["doc_id"] for d in docs] == ["m1", "e1"]
    assert [d["topic"] for d in docs] == ["Medicine & Health", "Business & economics"]

    rows = [json.loads(line) for line in (out1 / "candidates.jsonl").open(encoding="utf-8")]
    kinds = {}
    for r in rows:
        kinds[r["candidate_kind"]] = kinds.get(r["candidate_kind"], 0) + 1
    assert kinds["cx_pe"] == 2 and kinds["cx_mt"] == 2 and kinds["agent_improved"] == 2
    assert kinds["llm_perturbed"] == 1
    assert kinds.get("doc_stress", 0) >= 8  # empty/gibberish/duplicate/shuffle(+unrelated) per doc

    better = [r for r in rows if r["candidate_kind"] == "agent_improved"]
    assert {r["doc_id"] for r in better} == {"m1", "e1"}
    for r in better:
        assert r["tier"] == "better" and r["annotations"]["label_status"] == "agent_claimed_improvement"
        assert r["validation"]["reconstructs_improved_text"] is True
        assert r["topic"] in ("Medicine & Health", "Business & economics")

    llm = [r for r in rows if r["candidate_kind"] == "llm_perturbed"]
    assert len(llm) == 1 and llm[0]["doc_id"] == "m1" and llm[0]["op"] == "negation"
    e = llm[0]["annotations"]["errors"][0]
    assert llm[0]["candidate_text"][e["span_start"]:e["span_end"]] == e["span_text"]
    assert "not" in e["span_text"]
    assert llm[0]["annotations"]["label_status"] == "llm_generated_pending_audit"

    manifest = json.loads((out1 / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["llm"]["backend"] == "replay" and manifest["llm"]["model"] == "replay"
    assert manifest["counts"]["total_candidates"] == len(rows)
    assert manifest["counts"]["by_kind"] == kinds
    assert manifest["funnel"]["docs_in_pilot"] == 2
    assert manifest["snapshot"] is None
    assert manifest["selected_stats"]["source_words"]["n"] == 2
    assert manifest["selection"]["unfilled_topics"] == []
    # file hashes
    for fname in ("documents.jsonl", "candidates.jsonl"):
        h = hashlib.sha256((out1 / fname).read_bytes()).hexdigest()
        assert manifest["files"][fname]["sha256"] == h
        assert manifest["files"][fname]["rows"] == (2 if fname == "documents.jsonl" else len(rows))

    usage = json.loads((out1 / "usage.json").read_text(encoding="utf-8"))
    summ = usage["summary"]
    assert summ["requests"] == 4 and summ["accepted"] == 3 and summ["skipped"] == 1 and summ["rejected"] == 0
    assert summ["cost_usd"] == 0.0 and summ["input_tokens"] == 0
    assert summ["by_kind"]["improve"]["accepted"] == 2
    assert summ["by_kind"]["llm_perturb"] == {"requests": 2, "accepted": 1, "skipped": 1, "rejected": 0, "input_tokens": 0,
                                               "cached_input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
                                               "total_tokens": 0, "cost_usd": 0.0}
    failures = [json.loads(line) for line in (out1 / "failures.jsonl").open(encoding="utf-8")]
    assert len(failures) == 1 and failures[0]["doc_id"] == "e1" and failures[0]["status"] == "skipped"

    report = (out1 / "REPORT.md").read_text(encoding="utf-8")
    assert "Backend: **replay**" in report and "No MQM judge/annotation pass" in report
    assert "medicine" in (out1 / "reader.html").read_text(encoding="utf-8").lower()

    # audit sheet: 2 BETTER docs + 1 LLM-perturbed row
    audit_lines = (out1 / "audit_sheet.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(audit_lines) == 4

    # deterministic: second run produces byte-identical documents & candidates
    assert (out1 / "documents.jsonl").read_bytes() == (out2 / "documents.jsonl").read_bytes()
    assert (out1 / "candidates.jsonl").read_bytes() == (out2 / "candidates.jsonl").read_bytes()


def _load_validator():
    import importlib.util

    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("validate_dataset", repo_root / "scripts" / "validate_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_dataset_validator_accepts_and_flags_tampering(tmp_path, monkeypatch):
    import shutil

    data_dir, docs_path, fixture = _prepare_workspace(tmp_path)

    def fake_fetch(title, **kwargs):
        return dict(WIKI_FIXTURE[title.replace("_", " ")], lang="en")

    monkeypatch.setattr(topics, "fetch_wikipedia_metadata", fake_fetch)
    monkeypatch.setattr(topics.time, "sleep", lambda *_: None)
    out = tmp_path / "out_ok"
    rc = cli.main([
        "build-dataset", "--lp", "en2is", "--name", "toy", "--docs-jsonl", str(docs_path), "--data-dir", str(data_dir),
        "--out-dir", str(out), "--topics", "Medicine & Health,Business & economics", "--num-docs", "2", "--seed", "13",
        "--backend", "replay", "--replay-file", str(fixture), "--llm-ops", "negation",
    ])
    assert rc == 0
    validator = _load_validator()
    assert validator.validate(out) == []

    # tamper with one span in candidates.jsonl and out-of-date manifest counts
    bad = tmp_path / "out_bad"
    shutil.copytree(out, bad)
    rows = [json.loads(line) for line in (bad / "candidates.jsonl").open(encoding="utf-8")]
    target = next(r for r in rows if r["candidate_kind"] == "perturbed")
    target["annotations"]["errors"][0]["span_end"] += 1
    with (bad / "candidates.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    errs = validator.validate(bad)
    assert any("sha256 mismatch" in e for e in errs)
    assert any("span text mismatch" in e for e in errs)

    # deleting a required output file is detected
    (bad / "REPORT.md").unlink()
    assert any("missing output file: REPORT.md" in e for e in validator.validate(bad))


def test_missing_replay_entry_fails_cleanly(tmp_path, monkeypatch):
    data_dir, docs_path, fixture = _prepare_workspace(tmp_path)
    monkeypatch.setattr(topics, "fetch_wikipedia_metadata", lambda title, **kw: dict(WIKI_FIXTURE[title.replace("_", " ")], lang="en"))
    monkeypatch.setattr(topics.time, "sleep", lambda *_: None)
    # fixture missing the perturb request for m1 -> only give improve responses
    lines = [x for x in fixture.read_text(encoding="utf-8").splitlines() if "improve:" in x]
    bad_fixture = tmp_path / "bad_replay.jsonl"
    bad_fixture.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "out_bad"
    rc = cli.main([
        "build-dataset", "--lp", "en2is", "--name", "toy", "--docs-jsonl", str(docs_path), "--data-dir", str(data_dir),
        "--out-dir", str(out), "--topics", "Medicine & Health,Business & economics", "--num-docs", "2", "--seed", "13",
        "--backend", "replay", "--replay-file", str(bad_fixture), "--llm-ops", "negation",
    ])
    assert rc == 1
    assert not (out / "candidates.jsonl").exists(), "a failed build must not finalize dataset files"
