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
from time import perf_counter

from synth_mqm.pairwise_negatives import fingerprint
from synth_mqm.pairwise_wikimedia import _load, private_workspace

from . import metric_tables, mqm_benchmark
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


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def paired_cases(comparisons, rows, scores, names, request_scores):
    originals = {v["key"]: (row["original"], row["target_tokens"])
                 for row in rows for v in row["variants"].values()}
    for comparison in comparisons:
        key = comparison["key"]
        original, tokens = originals[key]
        for name in names:
            before = after = None
            if name in metric_tables.LEXICAL:
                before, after = 100, 100 - scores[key][name]
            elif name == "mqm":
                if comparison["delta"] is not None:
                    before = 1000 * comparison["original_penalty"] / tokens
                    after = 1000 * comparison["variant_penalty"] / tokens
            else:
                values = request_scores[name]
                before, after = values.get(original), values.get(key)
            yield {"original_key": original, "variant_key": key, "tier": comparison["tier"],
                   "method": comparison["method"], "pair": comparison["pair"], "metric": name,
                   "original": before, "perturbed": after,
                   "delta": after - before if before is not None and after is not None else None}


def prepare_document_alignment(cfg, aligned, requests, rows, plan_id):
    """Export blinded documents and delegate both alignment passes to upstream SEGALE."""
    policy = cfg["alignment"]
    pairs = policy["pairs"]
    if not isinstance(pairs, list) or not pairs or len(set(pairs)) != len(pairs):
        raise ValueError("alignment requires distinct configured language pairs")
    by_pair = {pair: [row for row in rows if row["pair"] == pair] for pair in pairs}
    if any(not group for group in by_pair.values()):
        raise ValueError("configured alignment pair not present in the frozen sample")
    expected = {"plan_sha256": plan_id, "policy": policy}
    receipt = aligned.with_suffix(".receipt.json")
    if aligned.exists():
        saved = _load(receipt.read_bytes())
        if {key: saved[key] for key in expected} != expected:
            raise ValueError("cached alignment policy or plan mismatch")
        return saved
    private_workspace(aligned.parent)
    python = Path(policy["python"]).absolute()
    checkout = Path(cfg["segale_eval"]).resolve(strict=True).parent
    home = Path(cfg["home"]).resolve(strict=True)
    laser = Path(policy["laser2_dir"]).resolve(strict=True)
    pins = policy["laser2_sha256"]
    if pins.keys() != {"laser2.pt", "laser2.spm", "laser2.cvocab"}:
        raise ValueError("all three LASER2 files must be pinned")
    for name, digest in pins.items():
        with (laser / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"LASER2 checksum mismatch: {name}")
    env = os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUTF8": "1",
                        "HOME": str(home), "SEGALE_LASER2_DIR": str(laser),
                        "PATH": str(python.parent) + os.pathsep + os.environ["PATH"]}
    windows, omitted = [], 0
    with TemporaryDirectory(dir=aligned.parent) as tmp:
        work = Path(tmp).resolve()
        for pair, pair_rows in by_pair.items():
            source_lang, target_lang = pair.split("-")
            documents, originals, keys = [], [], {}
            folder = work / pair
            folder.mkdir()
            for row in pair_rows:
                original = row["original"]
                request = requests[original][0]
                originals.append({"doc_id": original, "sys_id": "glass", "seg_id": 1,
                                  "src": request.source, "tgt": request.candidate})
                for key in (original, *(v["key"] for v in row["variants"].values())):
                    request = requests[key][0]
                    documents.append({"doc_id": key, "sys_id": "glass", "seg_id": 1,
                                      "src": request.source, "tgt": request.candidate})
                    keys[key] = original
            ref, system = folder / "reference.jsonl", folder / "system.jsonl"
            write_jsonl(ref, originals)
            write_jsonl(system, documents)
            with aligned.with_suffix(f".{pair}.log").open("wb") as log:
                subprocess.run([python, checkout / "gen_aligned_ref.py", "--ref_file", ref,
                                "--segmenter", "spacy", "--two_side", "--src_lang", source_lang,
                                "--task_lang", target_lang, "--proc_device", "cpu"],
                               env=env, stdout=log, stderr=log, check=True)
                reference = folder / "spacy_reference.jsonl"
                summary = reference.with_suffix("") / "spacy_alignment_summary.json"
                if not summary.is_file():
                    raise FileNotFoundError("upstream reference alignment summary was not produced")
                references = {}
                for line in reference.read_bytes().splitlines():
                    ref_row = _load(line)
                    references.setdefault(ref_row["doc_id"], []).append(ref_row)
                if references.keys() - {item["doc_id"] for item in originals}:
                    raise ValueError("unexpected ID in upstream reference alignment")
                missing = {key for key, original in keys.items() if original not in references}
                omitted += len(missing)
                keys = {key: original for key, original in keys.items() if key not in missing}
                if not keys:
                    continue
                if missing:
                    write_jsonl(system, (item for item in documents if item["doc_id"] in keys))
                write_jsonl(reference, (ref_row | {"doc_id": key} for key, original in keys.items()
                                        for ref_row in references[original]))
                subprocess.run([python, checkout / "segale_align.py", "--system_file", system,
                                "--ref_file", reference, "--segmenter", "spacy", "--task_lang", target_lang,
                                "--proc_device", "cpu"], env=env, stdout=log, stderr=log, check=True)
            groups = {}
            for line in (folder / "system" / "aligned_spacy_system.jsonl").read_bytes().splitlines():
                item = _load(line)
                if item["doc_id"] not in keys:
                    raise ValueError("unexpected ID in upstream candidate alignment")
                groups.setdefault(item["doc_id"], []).append(item)
            for key, original in keys.items():
                group = groups.get(key, [])
                if group and preserves_text(group, requests[key][0], requests[original][0].candidate):
                    windows.extend(group)
                else:
                    omitted += 1
        if not windows:
            raise ValueError("upstream alignment preserved no frozen documents")
        staged = work / aligned.name
        write_jsonl(staged, windows)
        with staged.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        saved = expected | {"aligned_sha256": digest, "omitted_requests": omitted}
        (work / receipt.name).write_text(json.dumps(saved, indent=2), encoding="utf-8")
        staged.rename(aligned)
        (work / receipt.name).rename(receipt)
    return saved


def preserves_text(group, request, original=None):
    fields = [("src", request.source), ("tgt", request.candidate)]
    if original is not None:
        fields.append(("ref", original))
    for field, text in fields:
        parts = [item[field] for item in group]
        if any("\n" in part or "\r" in part for part in parts):
            return False
        if "".join("".join(parts).split()) != "".join(text.split()):
            return False
    return True


def prepare_sentalign(cfg, aligned, requests, rows, plan_id):
    policy = cfg["sentalign"]
    pairs = policy["pairs"]
    if not pairs or set(pairs) - {row["pair"] for row in rows}:
        raise ValueError("SentAlign pairs are empty or absent from the frozen sample")
    private_workspace(aligned.parent)
    receipt = aligned.with_suffix(".receipt.json")
    expected = {"plan_sha256": plan_id, "policy": policy}
    if aligned.exists():
        saved = _load(receipt.read_bytes())
        if {key: saved[key] for key in expected} != expected:
            raise ValueError("cached SentAlign policy or plan mismatch")
        return saved
    cache = (aligned.parent / policy["cache"]).resolve()
    private_workspace(cache, create=True)
    with TemporaryDirectory(dir=aligned.parent) as tmp:
        work = Path(tmp).resolve()
        inputs, output = work / "documents.jsonl", work / "aligned.jsonl"
        write_jsonl(inputs, ({"doc_id": key, "pair": row["pair"], "src": requests[key][0].source,
                               "tgt": requests[key][0].candidate}
                              for row in rows if row["pair"] in pairs
                              for key in (row["original"], *(v["key"] for v in row["variants"].values()))))
        started = perf_counter()
        with aligned.with_suffix(".alignment.log").open("wb") as log:
            subprocess.run([policy["python"], Path(__file__).with_name("sentalign_input.py"),
                            "--inputs", inputs, "--output", output, "--sentalign", policy["cli"],
                            "--model", Path(policy["model"]).resolve(strict=True), "--cache", cache,
                            "--segmenters", json.dumps(policy["segmenters"]), "--batch-size", str(policy["batch_size"])],
                           env=os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
                           stdout=log, stderr=log, check=True)
        with output.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        saved = expected | {"aligned_sha256": digest, "omitted_requests": 0,
                            "alignment_seconds": perf_counter() - started}
        (work / receipt.name).write_text(json.dumps(saved, indent=2), encoding="utf-8")
        output.rename(aligned)
        (work / receipt.name).rename(receipt)
    return saved


def document_scores(cfg, root, requests, rows, stage):
    """Run the patched upstream scorers on verified aligned windows."""
    sentalign = "sentalign" in cfg
    aligned = (root / cfg["aligned"]).resolve(strict=True)
    private_workspace(aligned.parent)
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
    for key, group in groups.items():
        if not preserves_text(group, requests[key][0], None if sentalign else originals[key]):
            raise ValueError("alignment does not preserve frozen request text")

    work = stage / "document-private"
    work.mkdir()
    home = Path(cfg["home"]).resolve(strict=True)
    env = os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                        "HOME": str(home), "HF_HOME": str(home / ".cache" / "huggingface"), "PYTHONUTF8": "1"}
    python = Path(cfg["python"]).absolute()
    if not python.is_file():
        raise FileNotFoundError(python)
    if type(cfg["context_length"]) is not int or cfg["context_length"] < 1:
        raise ValueError("invalid doc-COMET context length")
    doc_comet = str(Path(cfg["doc_comet"]).resolve(strict=True))
    inputs = work / "aligned.jsonl"
    if not sentalign:
        segale = str(Path(cfg["segale_eval"]).resolve(strict=True))
        env["PYTHONPATH"] = str(Path(cfg["metricx_checkout"]).resolve(strict=True))
        write_jsonl(inputs, (item for group in groups.values() for item in group))
    src, hyp, ids = (work / name for name in ("source.txt", "candidate.txt", "docids.txt"))
    for path, field in ((src, "src"), (hyp, "tgt"), (ids, "doc_id")):
        path.write_text("".join(item[field] + "\n" for group in groups.values() for item in group), encoding="utf-8")
    log_path = root / cfg["scoring_log"] if "scoring_log" in cfg else aligned.with_suffix(".scoring.log")
    private_workspace(log_path.parent)
    with log_path.open("wb") as log:
        if not sentalign:
            subprocess.run([python, segale, "--input_file", str(inputs)], env=env,
                           stdout=log, stderr=log, check=True)
        result = subprocess.run(
            [python, doc_comet, "-src", str(src), "-hyp", str(hyp), "-doc", str(ids),
             "--model", "wmt22-cometkiwi-da", "--context-length", str(cfg["context_length"])],
            env=env, stdout=subprocess.PIPE, stderr=log, check=True,
        )
    scores = {}
    values = _load(result.stdout)["document_scores"]
    if sentalign:
        if not all(map(math.isfinite, values)):
            raise ValueError("nonfinite doc-COMET score")
        return {key: {"sentalign_doc_comet": value} for key, value in zip(groups, values, strict=True)}
    with (work / "result_aligned.jsonl").open("rb") as stream:
        for line in stream:
            row = _load(line)
            key = row["doc_id"]
            if key not in groups or key in scores:
                raise ValueError("unexpected document ID in SEGALE output")
            scores[key] = {"segale_comet_qe": row["comet-qe"], "segale_metricx_qe": row["metricx-qe"]}
    if scores.keys() != groups.keys():
        raise ValueError("missing SEGALE document scores")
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
        if not aligned.is_file() and not ({"alignment", "sentalign"} & document.keys()):
            raise FileNotFoundError(f"missing aligned benchmark input: {aligned}")
    rows, requests, spans, _, _ = mqm_benchmark.inputs(config)
    plan_id, judgments = load_judgments(root / config["mqm_benchmark"]["out"], requests)
    comparisons, _ = mqm_benchmark.compare(rows, judgments, spans)
    keys = {(r["group_id"], m): v["key"] for r in rows for m, v in r["variants"].items()}
    comparisons = [c | {"key": keys[c["group_id"], c["method"]]} for c in comparisons]
    started = perf_counter()
    scores, metadata = lexical_scores(requests, rows)
    timings = {"lexical_seconds": perf_counter() - started}
    names = ["bleu_distance", "chrfpp_distance"]
    request_scores = {}
    neural = cfg["metricx"]
    if neural is not None:
        penalties = metricx_penalties(requests, neural)
        request_scores["metricx_qe_delta"] = penalties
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
        alignment = {}
        sentalign = "sentalign" in document
        if sentalign:
            if "alignment" in document:
                raise ValueError("select only one document aligner")
            alignment = prepare_sentalign(document, aligned.resolve(), requests, rows, plan_id)
            document = document | {"aligned_sha256": alignment["aligned_sha256"]}
            timings["alignment_seconds"] = alignment["alignment_seconds"]
        elif "alignment" in document:
            alignment = prepare_document_alignment(document, aligned.resolve(), requests, rows, plan_id)
            document = document | {"aligned_sha256": alignment["aligned_sha256"]}
        with TemporaryDirectory(dir=out.parent) as tmp:
            started = perf_counter()
            penalties = document_scores(document, root, requests, rows, Path(tmp))
            timings["document_scoring_seconds"] = perf_counter() - started
        directions = {"segale_comet_qe": -1, "segale_metricx_qe": 1, "doc_comet": -1}
        if sentalign:
            directions = {"sentalign_doc_comet": -1}
        request_scores.update({name: {key: values[name] for key, values in penalties.items()} for name in directions})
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
        if alignment:
            metadata["document_metrics"].update({"pairs": alignment["policy"]["pairs"],
                                                 "omitted_requests": alignment["omitted_requests"]})
    tables = summarize(comparisons, scores, names)
    failures = Counter(r["reason"] for r in judgments.values() if r["status"] != "scored")
    result = {"plan_sha256": plan_id, "metrics": metadata, "mqm_status": Counter(r["status"] for r in judgments.values()),
              "mqm_failures": failures, "summary": tables, "timings": timings}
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
        paired_names = [*names, "mqm"]
        metric_tables.export(
            stage, list(paired_cases(comparisons, rows, scores, paired_names, request_scores)),
            paired_names, config.get("formats", ()),
        )
        stage.rename(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("analysis.json"))
    print(run(_load(parser.parse_args().config.read_bytes())))
