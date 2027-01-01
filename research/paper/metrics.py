"""Compare offline overlap and optional local QE on the frozen matched MQM sample."""

import argparse
import csv
import json
import math
import os
import sqlite3
import subprocess
from collections import Counter
from contextlib import closing
from hashlib import file_digest, sha256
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


def document_scores(cfg, root, requests, rows, stage):
    """Run the patched upstream scorers on verified SEGALE-aligned windows."""
    aligned = (root / cfg["aligned"]).resolve(strict=True)
    with aligned.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != cfg["aligned_sha256"]:
            raise ValueError("document alignment digest mismatch")
        stream.seek(0)
        groups = {}
        for line in stream:
            item = _load(line)
            key = item["doc_id"]
            if key not in requests:
                raise ValueError("unknown document ID in alignment")
            group = groups.setdefault(key, [])
            if item["seg_id"] != len(group) + 1:
                raise ValueError("invalid aligned segment order")
            group.append(item)
    if not groups:
        raise ValueError("empty document alignment")
    originals = {key: requests[row["original"]][0].candidate for row in rows
                 for key in (row["original"], *(v["key"] for v in row["variants"].values()))}
    def normalize(text):
        return "".join(text.split())

    for key, group in groups.items():
        request = requests[key][0]
        for field, text in (("src", request.source), ("tgt", request.candidate), ("ref", originals[key])):
            parts = [item[field] for item in group]
            if any("\n" in part or "\r" in part for part in parts):
                raise ValueError("aligned segments must be single lines")
            if normalize("".join(parts)) != normalize(text):
                raise ValueError("alignment does not preserve frozen request text")

    work = stage / "document-private"
    work.mkdir()
    home = Path(cfg["home"]).resolve(strict=True)
    env = os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                        "HOME": str(home), "HF_HOME": str(home / ".cache" / "huggingface"), "PYTHONUTF8": "1",
                        "PYTHONPATH": str(Path(cfg["metricx_checkout"]).resolve(strict=True))}
    python = Path(cfg["python"]).absolute()
    if not python.is_file():
        raise FileNotFoundError(python)
    if type(cfg["context_length"]) is not int or cfg["context_length"] < 1:
        raise ValueError("invalid doc-COMET context length")
    segale = str(Path(cfg["segale_eval"]).resolve(strict=True))
    doc_comet = str(Path(cfg["doc_comet"]).resolve(strict=True))
    inputs = work / "aligned.jsonl"
    inputs.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n"
                              for group in groups.values() for item in group), encoding="utf-8")
    src, hyp, ids = (work / name for name in ("source.txt", "candidate.txt", "docids.txt"))
    for path, field in ((src, "src"), (hyp, "tgt"), (ids, "doc_id")):
        path.write_text("".join(item[field] + "\n" for group in groups.values() for item in group), encoding="utf-8")
    with (work / "runner.log").open("wb") as log:
        subprocess.run([python, segale, "--input_file", str(inputs)], env=env,
                       stdout=log, stderr=log, check=True)
        result = subprocess.run(
            [python, doc_comet, "-src", str(src), "-hyp", str(hyp), "-doc", str(ids),
             "--model", "wmt22-cometkiwi-da", "--context-length", str(cfg["context_length"])],
            env=env, stdout=subprocess.PIPE, stderr=log, check=True,
        )
    scores = {}
    with (work / "result_aligned.jsonl").open("rb") as stream:
        for line in stream:
            row = _load(line)
            key = row["doc_id"]
            if key not in groups or key in scores:
                raise ValueError("unexpected document ID in SEGALE output")
            scores[key] = {"segale_comet_qe": row["comet-qe"], "segale_metricx_qe": row["metricx-qe"]}
    if scores.keys() != groups.keys():
        raise ValueError("missing SEGALE document scores")
    values = _load(result.stdout)["document_scores"]
    for key, value in zip(groups, values, strict=True):
        scores[key]["doc_comet"] = value
    if any(not math.isfinite(value) for row in scores.values() for value in row.values()):
        raise ValueError("nonfinite document score")
    return scores


def run(config, *, output=None):
    root = Path(config["run_dir"])
    cfg = config["metric_comparison"]
    out = (output if output is not None else root / cfg["out"]).resolve()
    private_workspace(out.parent)
    if out.exists():
        raise FileExistsError(out)
    document = cfg.get("document_metrics")
    if document is not None:
        aligned = root / document["aligned"]
        if not aligned.is_file():
            raise FileNotFoundError(f"missing SEGALE-aligned benchmark input: {aligned}")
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
    if document is not None:
        with TemporaryDirectory(dir=out.parent) as tmp:
            penalties = document_scores(document, root, requests, rows, Path(tmp))
        directions = {"segale_comet_qe": -1, "segale_metricx_qe": 1, "doc_comet": -1}
        for row in rows:
            original = row["original"]
            for variant in row["variants"].values():
                key = variant["key"]
                if original in penalties and key in penalties:
                    scores[key].update({name: sign * (penalties[key][name] - penalties[original][name])
                                        for name, sign in directions.items()})
        names.extend(directions)
        metadata["document_metrics"] = {"aligned_sha256": document["aligned_sha256"],
                                        "request_coverage": len(penalties),
                                        "doc_comet_context_length": document["context_length"]}
    tables = summarize(comparisons, scores, names)
    failures = Counter(r["reason"] for r in judgments.values() if r["status"] != "scored")
    result = {"plan_sha256": plan_id, "metrics": metadata, "mqm_status": Counter(r["status"] for r in judgments.values()),
              "mqm_failures": failures, "summary": tables}
    if neural is not None or document is not None:
        result["common_support"] = summarize(comparisons, scores, names, common_support=True)
    if document is not None and neural is not None:
        result["document_common_support"] = summarize(
            comparisons, scores, [name for name in names if name != "metricx_qe_delta"], common_support=True,
        )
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
