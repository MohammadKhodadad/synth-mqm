import json
import sqlite3
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from research.paper import analyze, metric_tables, metrics
from research.paper.sentalign_input import linked_segments
from synth_mqm.pairwise_mqm_judge import Request
from synth_mqm.pairwise_negatives import fingerprint


def test_sentalign_links_preserve_merges_and_gaps(tmp_path):
    path = tmp_path / "document.path"
    path.write_text("[0]:[0,1]:0.9\n[1]:[]:0\n[]:[2]:0\n", encoding="utf-8")
    assert list(linked_segments(["A", "B"], ["C", "D", "E"], path)) == [
        ["A", "C D"], ["B", ""], ["", "E"],
    ]
    path.write_text("[0]:[0,1]:0.9\n[]:[2]:0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="do not cover"):
        list(linked_segments(["A", "B"], ["C", "D", "E"], path))


def test_overlap_uses_full_target_and_reports_mqm_coverage():
    pytest.importorskip("sacrebleu")
    prefix = "A repeated baseline sentence. " * 1200
    requests = {k: (Request("de", "en", "Quelle", prefix + tail), {}, 1)
                for k, tail in {"orig": "one two three four five", "copy": "one two three four five",
                                "edit": "different words at the end"}.items()}
    rows = [{"original": "orig", "pair": "de-en", "variants": {"a": {"key": "copy"}, "b": {"key": "edit"}}}]
    scores, _ = metrics.lexical_scores(requests, rows)
    for metric in ("bleu_distance", "chrfpp_distance"):
        assert scores["copy"][metric] == pytest.approx(0)
        assert scores["edit"][metric] > 0
    comparisons = [
        {"key": k, "outcome": y, "method": "rule_sparse", "tier": "long"}
        for k, y in (("edit", "worse"), ("copy", "tie"), ("edit", "unscored"))
    ]
    summary = metrics.summarize(comparisons, scores, ["bleu_distance"])
    assert (summary[0]["auc"], summary[0]["mqm_overlap"], summary[0]["metric_scored"]) == (1, 2, 3)


def test_metrics_reject_changed_mqm_ledger(tmp_path):
    payload = b'{"request_keys":["key"]}\n'
    (tmp_path / "plan.json").write_bytes(payload)
    plan_id = sha256(payload).hexdigest()
    request = Request("de", "en", "Quelle", "Target")
    requests = {"key": (request, {"reserve_nanousd": 1}, 1)}
    with sqlite3.connect(tmp_path / "mqm-checkpoint.sqlite") as db:
        db.execute("CREATE TABLE paid_plan (id TEXT)")
        db.execute("INSERT INTO paid_plan VALUES (?)", (plan_id,))
        db.execute("CREATE TABLE judgments (key TEXT, reserve INTEGER, result TEXT, digest TEXT)")
        result = {"status": "invalid", "reason": "ungrounded_evidence"}
        db.execute("INSERT INTO judgments VALUES ('key', 1, ?, ?)",
                   (json.dumps(result), fingerprint([plan_id, "key", 1, result])))
    assert metrics.load_judgments(tmp_path, requests) == (plan_id, {"key": result})
    with sqlite3.connect(tmp_path / "mqm-checkpoint.sqlite") as db:
        db.execute("UPDATE judgments SET result='{}'")
    with pytest.raises(ValueError, match="digest mismatch"):
        metrics.load_judgments(tmp_path, requests)


def test_common_support_excludes_metric_abstentions():
    comparisons = [{"key": key, "outcome": outcome, "method": "rule_sparse", "tier": "short"}
                   for key, outcome in (("a", "worse"), ("b", "tie"), ("c", "worse"))]
    scores = {"a": {"lexical": 2, "qe": 1}, "b": {"lexical": 1, "qe": 1}, "c": {"lexical": 0}}
    names = ["lexical", "qe"]
    separate = metrics.summarize(comparisons, scores, names)
    common = metrics.summarize(comparisons, scores, names, common_support=True)
    assert separate[0]["auc"] == 0.5
    assert [(r["metric"], r["mqm_overlap"], r["auc"]) for r in common if r["dimension"] == "overall"] == [
        ("lexical", 2, 1), ("qe", 2, 0.5),
    ]


def test_paired_exports_preserve_sign_and_paired_support(tmp_path):
    names = ["bleu_distance", "sentalign_doc_comet", "mqm"]
    rows = [{"original": "orig", "target_tokens": 200,
             "variants": {"edit": {"key": "scored"}, "other": {"key": "missing"}}}]
    comparisons = [
        {"key": "scored", "tier": "long", "method": "rule_sparse", "pair": "en-de",
         "delta": 5, "original_penalty": 1, "variant_penalty": 2},
        {"key": "missing", "tier": "long", "method": "rule_sparse", "pair": "en-de", "delta": None},
    ]
    cases = list(metrics.paired_cases(comparisons, rows, {"scored": {"bleu_distance": 12},
                                                         "missing": {"bleu_distance": 4}},
                                      names, {"sentalign_doc_comet": {"orig": 0.75, "scored": 0.5}}))
    assert (cases[4]["original"], cases[4]["perturbed"], cases[4]["delta"]) == (0.75, None, None)
    crossed = [r for r in metric_tables.breakdown(cases, names) if r["tier"] == "long" and r["method"] == "rule_sparse"]
    assert [(r["scored"], r["original"], r["perturbed"], r["delta"]) for r in crossed] == [
        (2, 100, 92, -8), (1, 0.75, 0.5, -0.25), (1, 5, 10, 5),
    ]
    metric_tables.export(tmp_path, cases, names, ["tex"])
    assert r"100.00 to 92.00\\(-8.00\%); 2/2" in (tmp_path / "metric-response.tex").read_text(encoding="ascii")


def test_unified_metrics_only_does_not_dispatch_mqm(tmp_path, monkeypatch):
    config = {"sections": ["metrics"], "formats": ["json"], "shortcut_split": "test",
              "run_dir": str(tmp_path), "mqm_benchmark": {"mode": "live"}}
    out = tmp_path / "metrics"
    monkeypatch.setattr(metrics, "run", lambda cfg: out if cfg is config else None)
    assert analyze.run(config) == out


def test_document_runners_share_verified_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(metrics, "private_workspace", lambda path: None)
    aligned = tmp_path / "aligned.jsonl"
    windows = [
        {"doc_id": "original", "seg_id": 1, "src": "A B", "ref": "C D", "tgt": "C D"},
        {"doc_id": "variant", "seg_id": 1, "src": "A", "ref": "C", "tgt": "C"},
        {"doc_id": "variant", "seg_id": 2, "src": "B", "ref": "D", "tgt": ""},
    ]
    aligned.write_text("".join(json.dumps(r) + "\n" for r in windows), encoding="utf-8")
    cfg = {"aligned": aligned.name, "aligned_sha256": sha256(aligned.read_bytes()).hexdigest(),
           "python": __file__, "segale_eval": __file__, "doc_comet": __file__, "home": tmp_path,
           "metricx_checkout": tmp_path, "context_length": 4}
    requests = {key: (Request("fr", "en", "A B", text), {}, 1)
                for key, text in (("original", "C D"), ("variant", "C"))}
    rows = [{"original": "original", "variants": {"edit": {"key": "variant"}}}]

    def upstream(command, *, env, stdout, stderr, check):
        assert check and env["HF_HUB_OFFLINE"] == "1"
        if command[2] == "--input_file":
            path = Path(command[3])
            assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == windows
            path.with_name("result_aligned.jsonl").write_text(
                "".join(json.dumps({"doc_id": k, "comet-qe": 0.8, "metricx-qe": 1}) + "\n" for k in requests),
                encoding="utf-8",
            )
        else:
            assert Path(command[5]).read_text(encoding="utf-8").splitlines() == ["C D", "C", ""]
            return SimpleNamespace(stdout=b'{"document_scores":[0.7,0.4]}')

    monkeypatch.setattr(metrics.subprocess, "run", upstream)
    assert metrics.document_scores(cfg, tmp_path, requests, rows, tmp_path)["variant"] == {
        "segale_comet_qe": 0.8, "segale_metricx_qe": 1, "doc_comet": 0.4,
    }
    requests["variant"] = (Request("fr", "en", "A B", "C D"), {}, 1)
    with pytest.raises(ValueError, match="does not preserve"):
        metrics.document_scores(cfg, tmp_path, requests, rows, tmp_path)


def test_official_alignment_receipt_records_omitted_requests(tmp_path, monkeypatch):
    monkeypatch.setattr(metrics, "private_workspace", lambda path: None)
    cfg = {"segale_eval": __file__, "home": tmp_path,
           "alignment": {"pairs": ["en-de"], "python": __file__, "laser2_dir": str(tmp_path), "laser2_sha256": {}}}
    for name in ("laser2.pt", "laser2.spm", "laser2.cvocab"):
        (tmp_path / name).write_bytes(b"fixture")
        cfg["alignment"]["laser2_sha256"][name] = sha256(b"fixture").hexdigest()
    requests = {key: (Request("en", "de", "A B", text), {}, 1)
                for key, text in (("original", "C D"), ("variant", "E F"))}
    rows = [{"pair": "en-de", "original": "original", "variants": {"edit": {"key": "variant"}}}]

    def upstream(command, **kwargs):
        path = command[3]
        if command[1].name == "gen_aligned_ref.py":
            assert "--two_side" in command and kwargs["check"]
            assert json.loads(path.read_text(encoding="utf-8"))["sys_id"] == "glass"
            reference = path.with_name("spacy_reference.jsonl")
            reference.with_suffix("").mkdir()
            (reference.with_suffix("") / "spacy_alignment_summary.json").write_text("{}")
            reference.write_bytes(path.read_bytes())
        else:
            assert (command[5].with_suffix("") / "spacy_alignment_summary.json").is_file()
            refs = [json.loads(line) for line in command[5].read_bytes().splitlines()]
            assert [ref["doc_id"] for ref in refs] == ["original", "variant"]
            output = path.with_suffix("")
            output.mkdir()
            metrics.write_jsonl(output / "aligned_spacy_system.jsonl", (
                ref | {"ref": ref["tgt"]} for ref in refs
            ))

    monkeypatch.setattr(metrics.subprocess, "run", upstream)
    aligned = tmp_path / "aligned.jsonl"
    report = metrics.prepare_document_alignment(cfg, aligned, requests, rows, "plan")
    assert report["omitted_requests"] == 1
    assert [json.loads(line)["doc_id"] for line in aligned.read_bytes().splitlines()] == ["original"]
    assert metrics.prepare_document_alignment(cfg, aligned, requests, rows, "plan") == report
    with pytest.raises(ValueError, match="policy or plan mismatch"):
        metrics.prepare_document_alignment(cfg, aligned, requests, rows, "changed")
