"""End-to-end pipeline test with the offline replay backend (no network, no API key)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from synth_mqm import cli, topics
from synth_mqm.llm_perturb import select_op_sentences
from synth_mqm.pipeline import IMPROVE_PROMPT_VERSION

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
            # CX dumps sometimes contain a doubled scheme and spaces instead of underscores
            "sourceURL": f"https:https://en.wikipedia.org/wiki/{title}",
            "targetURL": f"https:https://is.wikipedia.org/wiki/{title}",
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
    improved1 = target1.replace("doctor", "physician", 1)
    better_edits1 = [{
        "original": "doctor", "improved": "physician", "category": "accuracy/mistranslation",
        "severity": "major", "reason": "source says physician",
    }]
    sent1 = select_op_sentences(target1, ["negation"], 13, "m1")["negation"]
    words = sent1.split()
    edited1 = words[0] + " not " + " ".join(words[1:])
    improved2 = target2.replace("price was low", "price was high")

    fixture = tmp_path / "replay.jsonl"
    entries = [
        {"request_id": f"improve:en2is:m1:{IMPROVE_PROMPT_VERSION}", "response": {"doc_id": "m1", "improved_text": improved1, "edits": better_edits1}},
        {"request_id": f"improve:en2is:e1:{IMPROVE_PROMPT_VERSION}", "response": {"doc_id": "e1", "improved_text": improved2, "edits": [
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
    # malformed 'https:https://…' URLs from the dump are normalised (scheme stripped, spaces -> _)
    assert docs[0]["meta"]["sourceURL"] == "https://en.wikipedia.org/wiki/Test_Medicine"
    assert docs[0]["meta"]["targetURL"] == "https://is.wikipedia.org/wiki/Test_Medicine"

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
    sent1 = select_op_sentences(docs[0]["target_text"], ["negation"], 13, "m1")["negation"]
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
                                               "cached_input_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0,
                                               "reasoning_tokens": 0, "total_tokens": 0, "cost_usd": 0.0}
    failures = [json.loads(line) for line in (out1 / "failures.jsonl").open(encoding="utf-8")]
    assert len(failures) == 1 and failures[0]["doc_id"] == "e1" and failures[0]["status"] == "skipped"

    report = (out1 / "REPORT.md").read_text(encoding="utf-8")
    assert "Backend: **replay**" in report and "No MQM judge/annotation pass" in report
    assert "medicine" in (out1 / "reader.html").read_text(encoding="utf-8").lower()

    # audit sheet: 2 BETTER docs + 1 LLM-perturbed row
    audit_lines = (out1 / "audit_sheet.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(audit_lines) == 4

    # deterministic: second run produces byte-identical documents & candidates; no wall-clock
    # timestamps are embedded in candidate rows (manifest created_utc is the only timestamp)
    assert "created_utc" not in (out1 / "candidates.jsonl").read_text(encoding="utf-8")
    assert "created_utc" not in (out1 / "documents.jsonl").read_text(encoding="utf-8")
    assert (out1 / "documents.jsonl").read_bytes() == (out2 / "documents.jsonl").read_bytes()
    assert (out1 / "candidates.jsonl").read_bytes() == (out2 / "candidates.jsonl").read_bytes()

    # BETTER rows have provenance provider/model/request_id; LLM rows carry original + edited sentence
    better = next(r for r in rows if r["candidate_kind"] == "agent_improved" and r["doc_id"] == "e1")
    assert better["provenance"]["improver"] == "replay" and better["provenance"]["request_id"] == f"improve:en2is:e1:{IMPROVE_PROMPT_VERSION}"
    assert llm[0]["annotations"]["llm"]["original_sentence"] == sent1
    # reader shows backend provenance (replay is explicit)
    html = (out1 / "reader.html").read_text(encoding="utf-8")
    assert "REPLAY" in html and "model label replay" in html and "subagent" not in html.lower()

    # audit sheet has one line per claimed edit (m1 -> 1 row, e1 -> 1 row) + 1 LLM row + header
    import csv as _csv
    with (out1 / "audit_sheet.csv").open(encoding="utf-8", newline="") as fh:
        audit_rows = list(_csv.DictReader(fh))
    assert len(audit_rows) == 3
    llm_audit = next(a for a in audit_rows if a["candidate_kind"] == "llm_perturbed")
    assert "[[" in llm_audit["context_marked"] and "not" in llm_audit["context_marked"]
    assert llm_audit["mqm_type"] and llm_audit["mqm_severity"]
    m1_audit = next(a for a in audit_rows if a["record_id"].endswith("m1-better"))
    assert m1_audit["original_excerpt"] == "doctor" and m1_audit["changed_excerpt"] == "physician"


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
    rows[0]["source_url"] = "https:https://en.wikipedia.org/wiki/Broken URL"
    with (bad / "candidates.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    errs = validator.validate(bad)
    assert any("sha256 mismatch" in e for e in errs)
    assert any("span text mismatch" in e for e in errs)
    assert any("malformed source_url" in e for e in errs)

    # deleting a required output file is detected
    (bad / "REPORT.md").unlink()
    assert any("missing output file: REPORT.md" in e for e in validator.validate(bad))


def test_non_default_seed_and_flags_in_reproduce_args(tmp_path, monkeypatch):
    data_dir, docs_path, fixture = _prepare_workspace(tmp_path)
    monkeypatch.setattr(topics, "fetch_wikipedia_metadata", lambda title, **kw: dict(WIKI_FIXTURE[title.replace("_", " ")], lang="en"))
    monkeypatch.setattr(topics.time, "sleep", lambda *_: None)
    out = tmp_path / "out"
    rc = cli.main([
        "build-dataset", "--lp", "en2is", "--name", "toy", "--docs-jsonl", str(docs_path), "--data-dir", str(data_dir),
        "--out-dir", str(out), "--topics", "Medicine & Health,Business & economics", "--num-docs", "2", "--seed", "42",
        "--max-semantic-retries", "0", "--perturb-max-output-tokens", "256",
        "--backend", "replay", "--replay-file", str(fixture), "--llm-ops", "negation",
    ])
    assert rc == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for flag in ("--seed 42", "--out-dir", "--max-semantic-retries 0", "--perturb-max-output-tokens 256", "--llm-ops \"negation\""):
        assert flag in manifest["reproduce_args_replay"], (flag, manifest["reproduce_args_replay"])
    assert manifest["config"]["out_dir"] == str(out)
    assert manifest["config"]["seed"] == 42
    # default-valued flags are omitted
    assert "--seed 13" not in manifest["reproduce_args_replay"]


def test_reader_failure_and_failed_rebuild_leave_existing_output_intact(tmp_path, monkeypatch):
    import shutil

    data_dir, docs_path, fixture = _prepare_workspace(tmp_path)
    monkeypatch.setattr(topics, "fetch_wikipedia_metadata", lambda title, **kw: dict(WIKI_FIXTURE[title.replace("_", " ")], lang="en"))
    monkeypatch.setattr(topics.time, "sleep", lambda *_: None)
    base_args = [
        "build-dataset", "--lp", "en2is", "--name", "toy", "--docs-jsonl", str(docs_path), "--data-dir", str(data_dir),
        "--topics", "Medicine & Health,Business & economics", "--num-docs", "2", "--seed", "13",
        "--llm-ops", "negation",
    ]
    # 1) reader failure aborts the build: exit 1, no output folder, no staging leftovers
    import synth_mqm.reader as reader_mod

    out_fail = tmp_path / "out_fail"
    orig_render = reader_mod.render_reader

    def boom(lp, out_dir):
        raise RuntimeError("reader exploded")

    monkeypatch.setattr(reader_mod, "render_reader", boom)
    rc = cli.main(base_args + ["--out-dir", str(out_fail), "--backend", "replay", "--replay-file", str(fixture)])
    assert rc == 1
    assert not out_fail.exists()
    assert not [p for p in tmp_path.iterdir() if ".staging-" in p.name or ".old-" in p.name]
    monkeypatch.setattr(reader_mod, "render_reader", orig_render)

    # 2) successful build to out_ok, then a failing rebuild into the same dir keeps old files intact
    out_ok = tmp_path / "out_ok"
    ok_args = base_args + ["--out-dir", str(out_ok), "--backend", "replay"]
    assert cli.main(ok_args + ["--replay-file", str(fixture)]) == 0
    before = {p.name: p.read_bytes() for p in out_ok.iterdir()}
    bad_fixture = tmp_path / "bad_replay.jsonl"
    shutil.copy(fixture, bad_fixture)
    lines = bad_fixture.read_text(encoding="utf-8").splitlines()
    bad_fixture.write_text("\n".join(x for x in lines if "improve:en2is:e1" not in x) + "\n", encoding="utf-8")
    assert cli.main(ok_args + ["--replay-file", str(bad_fixture)]) == 1
    after = {p.name: p.read_bytes() for p in out_ok.iterdir()}
    assert before == after
    assert not [p for p in tmp_path.iterdir() if ".staging-" in p.name or ".old-" in p.name]


def test_rejected_llm_call_keeps_usage_and_cost(tmp_path, monkeypatch):
    """A rejected (e.g. refused/truncated) call still logs its billed tokens and cost."""
    from synth_mqm import pipeline
    from synth_mqm.llm import LLMValidationError

    data_dir, docs_path, _ = _prepare_workspace(tmp_path)
    monkeypatch.setattr(topics, "fetch_wikipedia_metadata", lambda title, **kw: dict(WIKI_FIXTURE[title.replace("_", " ")], lang="en"))
    monkeypatch.setattr(topics.time, "sleep", lambda *_: None)
    usage_payload = {"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200,
                     "cached_input_tokens": 0, "reasoning_tokens": 30}

    class _RejectingBackend:
        name = "openai"
        model = "gpt-6-luna"
        source = None

        def complete_json(self, request_id, system, user, **kwargs):
            raise LLMValidationError("model refused the request", problems=["refusal: nope"], usage=dict(usage_payload),
                                     cost_usd=0.0002, attempts=1)

    monkeypatch.setattr(pipeline, "make_backend", lambda *a, **k: _RejectingBackend())
    out = tmp_path / "out_rej"
    rc = cli.main([
        "build-dataset", "--lp", "en2is", "--name", "toy", "--docs-jsonl", str(docs_path), "--data-dir", str(data_dir),
        "--out-dir", str(out), "--topics", "Medicine & Health,Business & economics", "--num-docs", "2", "--seed", "13",
        "--backend", "openai", "--model", "gpt-6-luna", "--llm-ops", "negation",
    ])
    assert rc == 0
    usage = json.loads((out / "usage.json").read_text(encoding="utf-8"))
    summ = usage["summary"]
    assert summ["requests"] == 4 and summ["rejected"] == 4 and summ["accepted"] == 0
    assert summ["input_tokens"] == 4000 and summ["output_tokens"] == 800 and summ["reasoning_tokens"] == 120
    assert summ["cost_usd"] == pytest.approx(0.0008)
    assert summ["cost_complete"] is True and summ["unpriced_calls"] == 0
    rejected = [c for c in usage["calls"] if c["status"] == "rejected"]
    assert len(rejected) == 4 and all(c["usage"]["input_tokens"] == 1000 and c["cost_usd"] == pytest.approx(0.0002) for c in rejected)
    rows = [json.loads(line) for line in (out / "candidates.jsonl").open(encoding="utf-8")]
    assert not [r for r in rows if r["candidate_kind"] in ("agent_improved", "llm_perturbed")]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["llm"]["provider"] == "openai" and manifest["llm"]["cost_usd"] == pytest.approx(0.0008)
    failures = [json.loads(line) for line in (out / "failures.jsonl").open(encoding="utf-8")]
    assert len(failures) == 4 and all(f["status"] == "rejected" for f in failures)
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "Model price table" in report and "cost USD: 0.0008" in report


def test_build_with_mocked_batch_backend_records_batch_provenance_and_discount(tmp_path, monkeypatch):
    import re as _re
    from types import SimpleNamespace

    from synth_mqm import pipeline
    from synth_mqm.llm import OpenAIBatchBackend

    data_dir, docs_path, _ = _prepare_workspace(tmp_path)
    monkeypatch.setattr(topics, "fetch_wikipedia_metadata", lambda title, **kw: dict(WIKI_FIXTURE[title.replace("_", " ")], lang="en"))
    monkeypatch.setattr(topics.time, "sleep", lambda *_: None)
    target_re = _re.compile(r"=== TARGET \(is\) ===\n(.*?)\n\nReturn JSON:", _re.S)
    docid_re = _re.compile(r"doc_id: (\S+)")

    def responder(cid, body):
        user_text = body["messages"][1]["content"]
        if cid.startswith("improve:"):
            did = docid_re.search(user_text).group(1)
            target = target_re.search(user_text).group(1)
            if "doctor" in target:
                orig, new = "doctor", "physician"
            else:
                orig, new = "price was low", "price was high"
            content = json.dumps({
                "doc_id": did, "improved_text": target.replace(orig, new, 1),
                "edits": [{
                    "original": orig, "improved": new, "category": "accuracy/mistranslation",
                    "severity": "major", "reason": "source mismatch",
                }],
            })
        else:
            content = json.dumps({"edited_sentence": None, "note": None, "skip": True, "reason": "test skip"})
        return 200, {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 10_000, "completion_tokens": 2_000, "total_tokens": 12_000}}

    class _FakeBatchClient:
        def __init__(self):
            self.inputs: list[list[dict]] = []
            self.outputs: dict[str, str] = {}
            self._objs: dict[str, SimpleNamespace] = {}
            self._n = 0
            self.files = SimpleNamespace(create=self._files_create, content=self._files_content)
            self.batches = SimpleNamespace(create=self._batches_create, retrieve=self._batches_retrieve)

        def _files_create(self, *, file, purpose):
            _name, data, _ctype = file
            self._n += 1
            fid = f"file_in_{self._n}"
            lines = [json.loads(x) for x in data.decode("utf-8").splitlines() if x.strip()]
            self.inputs.append(lines)
            self._uploads = getattr(self, "_uploads", {})
            self._uploads[fid] = lines
            return SimpleNamespace(id=fid)

        def _batches_create(self, *, input_file_id, endpoint, completion_window, **_kw):
            self._n += 1
            bid = f"batch_{self._n}"
            out_lines = []
            for line in self._uploads[input_file_id]:
                status, payload = responder(line["custom_id"], line["body"])
                out_lines.append(json.dumps({"id": "r", "custom_id": line["custom_id"],
                                             "response": {"status_code": status, "body": payload}, "error": None}))
            out_fid = f"file_out_{self._n}"
            self.outputs[out_fid] = "\n".join(out_lines) + "\n"
            obj = SimpleNamespace(id=bid, status="completed", output_file_id=out_fid, error_file_id=None,
                                  input_file_id=input_file_id, errors=None)
            self._objs[bid] = obj
            return obj

        def _batches_retrieve(self, bid, **_kw):
            return self._objs[bid]

        def _files_content(self, fid, **_kw):
            return SimpleNamespace(text=self.outputs[fid])

    backend = OpenAIBatchBackend(api_key="test-key", repo_root=tmp_path,
                                 batch_dir=data_dir / "cache" / "llm_batch", poll_interval=0.0)
    backend.client = _FakeBatchClient()
    monkeypatch.setattr(pipeline, "make_backend", lambda *a, **k: backend)
    out = tmp_path / "out_batch"
    rc = cli.main([
        "build-dataset", "--lp", "en2is", "--name", "toy", "--docs-jsonl", str(docs_path), "--data-dir", str(data_dir),
        "--out-dir", str(out), "--topics", "Medicine & Health,Business & economics", "--num-docs", "2", "--seed", "13",
        "--backend", "openai-batch", "--model", "gpt-6-luna", "--llm-ops", "negation",
    ])
    assert rc == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["llm"]["backend"] == "openai-batch" and manifest["llm"]["batch"] is True
    assert manifest["llm"]["cost_basis"].startswith("batch")
    assert len(manifest["llm"]["batch_ids"]) == 2  # one improve batch + one perturb batch
    assert [b["requests"] for b in manifest["llm"]["batches"]] == [2, 2]
    assert manifest["llm"]["batch_requests"] == 4
    usage = json.loads((out / "usage.json").read_text(encoding="utf-8"))
    calls = usage["calls"]
    assert len(calls) == 4 and all(c.get("batch") is True and c.get("batch_id") for c in calls)
    # 4 calls × (10k input × $0.10 + 2k output × $0.50)/1M × 50% batch discount = 4 × $0.001
    assert usage["summary"]["cost_usd"] == pytest.approx(0.004)
    assert usage["summary"]["batch_requests"] == 4 and usage["summary"]["cost_complete"] is True
    rows = [json.loads(line) for line in (out / "candidates.jsonl").open(encoding="utf-8")]
    better = [r for r in rows if r["candidate_kind"] == "agent_improved"]
    assert len(better) == 2 and all(r["provenance"]["improver"] == "openai-batch" for r in better)
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "Batch API" in report and "50%" in report and "b2b" not in report
    assert "--backend openai-batch" in manifest["reproduce_args"]
    assert list((data_dir / "cache" / "llm_batch").glob("*.input.jsonl"))
    # validator accepts the batch-built dataset
    validator = _load_validator()
    assert validator.validate(out) == []


def _load_repo_script(name: str):
    import importlib.util

    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(name, repo_root / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_export_dataset_zip_sidecar_and_verification(tmp_path):
    exporter = _load_repo_script("export_dataset")
    ds = tmp_path / "datasets" / "toy-ds"
    ds.mkdir(parents=True)
    (ds / "manifest.json").write_text('{"name": "toy-ds"}', encoding="utf-8")
    (ds / "candidates.jsonl").write_text('{"a": 1}\n', encoding="utf-8")
    (ds / "reader.html").write_text("<html></html>", encoding="utf-8")
    zip_path, sha = exporter.export_zip(ds, tmp_path / "exports")
    sidecar = (tmp_path / "exports" / "toy-ds.zip.sha256").read_text(encoding="ascii")
    assert sidecar == f"{sha}  toy-ds.zip\n"
    import hashlib
    assert hashlib.sha256(zip_path.read_bytes()).hexdigest() == sha
    assert exporter.verify_zip(ds, zip_path) == []
    # deterministic: exporting again yields the same zip bytes/hash
    zip2, sha2 = exporter.export_zip(ds, tmp_path / "exports2")
    assert sha2 == sha and zip2.read_bytes() == zip_path.read_bytes()
    # tampering with the dataset folder is detected
    (ds / "manifest.json").write_text('{"name": "changed"}', encoding="utf-8")
    assert exporter.verify_zip(ds, zip_path)


def test_real_replay_fixture_builds_dataset(tmp_path, monkeypatch):
    """Regression test for the documented replay rebuild (skipped if gitignored data/ is absent)."""
    repo = Path(__file__).resolve().parents[1]
    fixture = repo / "data" / "replay" / "wiki-5docs-en2is-v1.replay.jsonl"
    pilot_docs = repo / "data" / "pilot" / "en2is" / "pilot_docs.jsonl"
    cache_dir = repo / "data" / "cache" / "wiki_meta"
    if not (fixture.exists() and pilot_docs.exists() and cache_dir.exists()):
        pytest.skip("local replay fixture/pilot data not present (gitignored data/)")
    monkeypatch.setattr(topics.requests.Session, "get",
                        lambda *args, **kwargs: pytest.skip("local replay metadata cache is incomplete"))
    rids = {json.loads(line)["request_id"] for line in fixture.open(encoding="utf-8") if line.strip()}
    from synth_mqm.pipeline import PERTURB_PROMPT_VERSION

    imp = sorted(r for r in rids if r.startswith("improve:"))
    per = sorted(r for r in rids if r.startswith("perturb:"))
    assert len(imp) == 5 and all(r.endswith(":" + IMPROVE_PROMPT_VERSION) for r in imp)
    assert len(per) == 50 and all(r.endswith(":" + PERTURB_PROMPT_VERSION) for r in per)
    out = tmp_path / "out_real"
    rc = cli.main([
        "build-dataset", "--lp", "en2is", "--name", "wiki-5docs-en2is-v1",
        "--topics", "Medicine & Health,Business & economics,Geography & environment,History,Literature & writing",
        "--llm-ops", "negation,antonym,tense,aspect,hypernym,gender_pronoun,preposition_article,pos_shift,mask_infill,interrogative",
        "--backend", "replay", "--replay-file", str(fixture),
        "--replay-provider", "subagent_fallback", "--replay-model", "subagent-fallback", "--seed", "13",
        "--data-dir", str(repo / "data"), "--out-dir", str(out),
    ])
    assert rc == 0
    docs = [json.loads(line) for line in (out / "documents.jsonl").open(encoding="utf-8")]
    rows = [json.loads(line) for line in (out / "candidates.jsonl").open(encoding="utf-8")]
    # P1-4 strict deterministic text eligibility filters low-quality legacy deterministic
    # candidates from the old 163-row replay build; after correction-round junk tightening
    # (ordinary prose no longer skipped) this rebuild yields 70 deterministic perturbed rows
    # and 161 rows total: perturbed 70, llm_perturbed 46, doc_stress 30, cx_pe 5, cx_mt 5,
    # agent_improved 5 (restored 3 prose rows versus the prior 158-row state; LLM 46 unchanged).
    # Classic LLM replay selection is preserved via llm_perturb's legacy sentence selector.
    assert len(docs) == 5 and len(rows) == 161
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["prompt_versions"] == {"improve": IMPROVE_PROMPT_VERSION, "perturb": PERTURB_PROMPT_VERSION}
    kinds: dict[str, int] = {}
    for r in rows:
        kinds[r["candidate_kind"]] = kinds.get(r["candidate_kind"], 0) + 1
    assert kinds == {
        "perturbed": 70, "llm_perturbed": 46, "doc_stress": 30,
        "cx_pe": 5, "cx_mt": 5, "agent_improved": 5,
    }
    assert manifest["counts"]["by_kind"] == kinds
    assert _load_validator().validate(out) == []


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
