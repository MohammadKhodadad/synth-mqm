"""Compare offline overlap and optional local QE on the frozen matched MQM sample."""

import argparse
import csv
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from synth_mqm.pairwise_negatives import fingerprint
from synth_mqm.pairwise_wikimedia import _load, private_workspace

from . import mqm_benchmark
from .analyze import METHODS, TIERS


def load_judgments(directory, requests):
    raw = (directory / "plan.json").read_bytes()
    plan = _load(raw)
    if plan["request_keys"] != sorted(requests):
        raise ValueError("metric inputs differ from the judged requests")
    plan_id = sha256(raw).hexdigest()
    checkpoint = (directory / "mqm-checkpoint.sqlite").resolve(strict=True)
    with closing(sqlite3.connect(checkpoint.as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
        if db.execute("SELECT id FROM paid_plan").fetchall() != [(plan_id,)]:
            raise ValueError("judgment ledger is not bound to the metric inputs")
        judgments = {}
        for key, reserve, payload, digest in db.execute("SELECT key,reserve,result,digest FROM judgments"):
            if key not in requests or reserve != requests[key][1]["reserve_nanousd"] or payload is None:
                raise ValueError("invalid or pending judgment reservation")
            judgment = _load(payload)
            if digest != fingerprint([plan_id, key, reserve, judgment]):
                raise ValueError("judgment digest mismatch")
            judgments[key] = judgment
    if judgments.keys() != requests.keys():
        raise ValueError("metric evaluation requires the completed judging ledger")
    return plan_id, judgments


def lexical_scores(requests, rows):
    from sacrebleu import __version__
    from sacrebleu.metrics import BLEU, CHRF

    bleu = {}
    chrf = CHRF(word_order=2)
    results = {}
    for row in rows:
        original = requests[row["original"]][0].candidate
        lang = row["pair"].split("-")[1]
        tokenizer = {"zh": "zh", "ja": "ja-mecab"}.get(lang, "13a")
        if tokenizer not in bleu:
            bleu[tokenizer] = BLEU(tokenize=tokenizer, effective_order=True)
        for variant in row["variants"].values():
            key = variant["key"]
            hyp = requests[key][0].candidate
            results[key] = {"bleu_distance": 100 - bleu[tokenizer].sentence_score(hyp, [original]).score,
                            "chrfpp_distance": 100 - chrf.sentence_score(hyp, [original]).score}
    return results, {"sacrebleu": __version__, "bleu": {k: str(v.get_signature()) for k, v in bleu.items()},
                     "chrfpp": str(chrf.get_signature()), "reference": "unaltered_target_not_independent"}


def metricx_penalties(requests, config):
    """Use the upstream MetricX regression head with full input or explicit abstention."""
    import torch
    from metricx24.models import MT5ForRegression
    from transformers import AutoTokenizer

    model_path = Path(config["model_dir"]).resolve(strict=True)
    tokenizer_path = Path(config["tokenizer_dir"]).resolve(strict=True)
    limit = config["max_input_tokens"]
    if type(limit) is not int or limit < 1:
        raise ValueError("invalid MetricX input limit")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    device = torch.device(config["device"])
    model = MT5ForRegression.from_pretrained(model_path, local_files_only=True).to(device).eval()
    penalties = {}
    with torch.inference_mode():
        for key, (r, _, _) in requests.items():
            tokens = tokenizer(f"source: {r.source} candidate: {r.candidate}",
                               truncation=False, return_tensors="pt")
            ids = tokens["input_ids"]
            if ids[0, -1].item() != tokenizer.eos_token_id:
                raise ValueError("MetricX input missing the expected terminal EOS")
            if ids.shape[1] > limit:
                continue
            out = model(input_ids=ids[:, :-1].to(device), attention_mask=tokens["attention_mask"][:, :-1].to(device))
            value = out.predictions.item()
            if not math.isfinite(value):
                raise ValueError("nonfinite MetricX prediction")
            penalties[key] = value
    return penalties


def summarize(comparisons, scores, names, *, common_support=False):
    """AUC against higher MQM penalty, with half credit for equal metric scores."""
    if common_support:
        comparisons = [r for r in comparisons if all(name in scores[r["key"]] for name in names)]
    tables = []
    for name in names:
        for field, groups in (("overall", ("all",)), ("method", METHODS), ("tier", TIERS)):
            for group in groups:
                subset = [r for r in comparisons if field == "overall" or r[field] == group]
                available = [(r, scores[r["key"]][name]) for r in subset if name in scores[r["key"]]]
                worse = [x for r, x in available if r["outcome"] == "worse"]
                not_worse = [x for r, x in available if r["outcome"] in ("tie", "better")]
                n_pairs = len(worse) * len(not_worse)
                tables.append({
                    "metric": name, "dimension": field, "value": group, "n": len(subset), "metric_scored": len(available),
                    "mqm_overlap": len(worse) + len(not_worse), "mqm_worse": len(worse),
                    "mean_distance_or_delta": fmean(x for _, x in available) if available else None,
                    "auc": sum((a > b) + 0.5 * (a == b) for a in worse for b in not_worse) / n_pairs if n_pairs else None,
                })
    return tables


def run(config):
    root = Path(config["run_dir"])
    cfg = config["metric_comparison"]
    out = root / cfg["out"]
    private_workspace(out.parent)
    if out.exists():
        raise FileExistsError(out)
    rows, requests, spans, _, _ = mqm_benchmark.inputs(config)
    plan_id, judgments = load_judgments(root / config["mqm_benchmark"]["out"], requests)
    comparisons, _ = mqm_benchmark.compare(rows, judgments, spans)
    keys = {(r["group_id"], m): v["key"] for r in rows for m, v in r["variants"].items()}
    comparisons = [c | {"key": keys[c["group_id"], c["method"]]} for c in comparisons]
    scores, metadata = lexical_scores(requests, rows)
    names = ["bleu_distance", "chrfpp_distance"]
    neural = cfg["metricx"]
    if neural is not None:
        penalties = metricx_penalties(requests, neural)
        for row in rows:
            original = row["original"]
            for variant in row["variants"].values():
                key = variant["key"]
                if original in penalties and key in penalties:
                    scores[key]["metricx_qe_delta"] = penalties[key] - penalties[original]
        names.append("metricx_qe_delta")
        metadata["metricx"] = {"model": neural["model_id"], "max_input_tokens": neural["max_input_tokens"],
                              "request_coverage": len(penalties)}
    tables = summarize(comparisons, scores, names)
    failures = Counter(r["reason"] for r in judgments.values() if r["status"] != "scored")
    result = {"plan_sha256": plan_id, "metrics": metadata, "mqm_status": Counter(r["status"] for r in judgments.values()),
              "mqm_failures": failures, "summary": tables}
    if neural is not None:
        result["common_support"] = summarize(comparisons, scores, names, common_support=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        (stage / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        with (stage / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(tables[0]))
            writer.writeheader()
            writer.writerows(tables)
        stage.rename(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("analysis.json"))
    print(run(_load(parser.parse_args().config.read_bytes())))
