import json
import sqlite3
from hashlib import sha256

import pytest

from research.paper import metrics
from synth_mqm.pairwise_mqm_judge import Request
from synth_mqm.pairwise_negatives import fingerprint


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
