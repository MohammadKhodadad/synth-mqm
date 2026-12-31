from collections import Counter

import pytest

from research.paper import analyze
from research.paper import matched_mqm as mqm
from research.paper import mqm_benchmark as benchmark


def test_complete_triples_and_no_work_reuse():
    groups = []
    for tier in mqm.TIERS:
        for i in range(5):
            key = f"{tier}-{i}"
            row = {"id": key, "group_id": key, "tier": tier, "pair": "de-fr", "origin": "bundle",
                   "source": "fixture", "split": "train", "length": {"sides": [10, 12]},
                   "sides": [{"text": "Quelle", "language": "de"}, {"text": key, "language": "fr"}]}
            variants = []
            for n, m in enumerate(mqm.RULES, 1):
                variants.append({"method": m, "status": "ok", "text": m + key, "operations": ["typo"] * n,
                                 "errors": [{"span_start": j, "span_end": j+1, "span_text": m[j],
                                             "perturbation": "typo"} for j in range(n)]})
            method = mqm.RTT[i % 2]
            variants.append({"method": method, "status": "ok", "text": method + key,
                             "edits": [{"start": 0, "end": 0, "replacement": method}]})
            groups.append({"base": row, "candidates": variants})
    excluded = Counter()
    pool = list(mqm.options(groups, excluded))
    quotas = dict.fromkeys(mqm.TIERS, 1)
    rows, missing, _ = mqm.select(pool, quotas, 3)
    assert not missing and not excluded
    assert len({r["group_id"] for r in rows}) == 9
    assert mqm.select(reversed(pool), quotas, 3)[0] == rows
    stats = mqm.summarize(rows)
    assert stats["strict_edit_order"] == 3
    assert stats["comparisons"] == 15 and stats["requests"] == 24
    assert stats["methods"] == dict.fromkeys(mqm.METHODS, 3)
    with pytest.raises(ValueError, match="duplicate blind"):
        mqm.summarize(rows + rows)
    groups[0]["base"]["split"] = "test"
    groups[1]["candidates"][0]["status"] = "no_candidate"
    assert len(list(mqm.options(groups[:2], excluded))) == 1
    assert excluded["not_train"] == 1
    assert mqm.select([], quotas, 3)[1]["long:rule_sparse"] == 1


def test_matched_penalty_order_and_missing_judgments():
    row = {"original": "orig", "variants": {m: {"key": m} for m in mqm.RULES},
           "target_tokens": 500, "source": "fixture", "pair": "de-fr", "tier": "short",
           "group_id": "work", "origin": "segment"}
    results = {k: {"status": "scored", "scores": {"penalty_total": n}, "errors": []}
               for n, k in enumerate(("orig", *mqm.RULES))}
    results["rule_heavy"]["errors"] = [{"target_span": [2, 4]}, {"target_span": None}]
    items, order = benchmark.compare([row], results, {"rule_heavy": [(2, 3), (4, 4)]})
    assert order["strict"] == order["scored"] == 1
    assert [i["delta"] for i in items] == [2, 4, 6]
    assert items[-1]["overlapping_edits"] == items[-1]["zero_width_edits"] == 1
    results["orig"]["scores"]["penalty_total"] = 2
    del results["rule_heavy"]
    items, order = benchmark.compare([row], results, {})
    assert [i["outcome"] for i in items] == ["better", "tie", "unscored"]
    assert order["scored"] == 0
    summary = benchmark.aggregate(items, 100, 1)
    assert next(s for s in summary if s["value"] == "rule_heavy")["worse_rate"] is None


def test_redacted_requests_keep_alignment_and_recompute_budget():
    email, phone = "a+b@sample.test", "+1 (202) 555-0100"
    prefix = f"{email}, {phone}: "
    original = prefix + "bonjour"
    base = {"id": "id", "group_id": "work", "tier": "short", "pair": "en-fr", "origin": "segment",
            "source": "fixture", "split": "train", "length": {"sides": [10, 12]},
            "sides": [{"text": prefix + "hello", "language": "en"}, {"text": original, "language": "fr"}]}
    variants = []
    for i, method in enumerate(mqm.RULES):
        variants.append({"method": method, "status": "ok", "text": prefix + f"oops{i}", "operations": ["typo"],
                         "errors": [{"span_start": len(prefix), "span_end": len(prefix)+4,
                                     "span_text": "oops", "perturbation": "typo"}]})
    group = {"base": base, "candidates": variants}
    rows = list(mqm.options([group], Counter()))
    old_key = rows[0]["original"]
    requests, spans = benchmark.reconstruct([group], rows)
    assert old_key not in requests and len(requests) == 4
    assert base["sides"][1]["text"] == original
    for key, (request, estimate, _) in requests.items():
        body = benchmark.encode(request.body())
        assert email not in body and phone not in body
        assert body.count("contact1@example.invalid") == body.count("[PHONE_1]") == 2
        assert key == request.key and estimate == request.estimate()
        if key in spans:
            (start, end), = spans[key]
            assert request.candidate[start:end] == "oops"
    assert mqm.summarize(rows)["reserve_usd"] == mqm.judge.usd(
        sum(estimate["reserve_nanousd"] for _, estimate, _ in requests.values()))


def test_redaction_preserves_distinctions_and_blocks_uncertain_edits():
    aliases = {"email": {}, "phone": {}}
    text = "one@sample.test, two@sample.test, one @ sample.test."
    safe, _ = benchmark.redact(text, aliases)
    assert safe == "contact1@example.invalid, contact2@example.invalid, contact1@example.invalid."
    with pytest.raises(benchmark.RedactionError, match="overlaps"):
        benchmark.redact(text, aliases, [(1, 5)])
    safe, _ = benchmark.redact("partial@address, @handle +1234567", aliases)
    assert safe == "contact3@example.invalid, contact4@example.invalid [PHONE_1]"
    with pytest.raises(benchmark.RedactionError, match="unresolved"):
        benchmark.redact("malformed@@", aliases)


def test_analysis_rejects_unapproved_live_and_unexpected_approval():
    config = {"sections": ["mqm"], "formats": ["json"], "mqm_benchmark": {"mode": "live"}}
    with pytest.raises(ValueError, match="approve-plan"):
        analyze.run(config)
    with pytest.raises(ValueError, match="approve-plan"):
        analyze.run(config | {"sections": ["corpus"]}, approval="unexpected")


def test_benchmark_prepares_fresh_durable_ledger_and_reopens_it(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "private_workspace",
                        lambda path, create=False: path.mkdir(mode=0o700, exist_ok=True))
    monkeypatch.setattr(benchmark, "inputs", lambda config: ([], {}, {}, {"reserve_usd": "0"}, 1))
    config = {"run_dir": str(tmp_path), "base_sha256": "fixture", "mqm_validation": {},
              "mqm_benchmark": {"mode": "prepare", "sample_sha256": "fixture", "out": "out",
                                "reservation_state_dir": "state", "bootstrap_replicates": 100}}
    first = benchmark.run(config)
    assert first["prepared"] == benchmark.run(config)["prepared"]
