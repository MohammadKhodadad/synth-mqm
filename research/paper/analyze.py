"""Run configured GLASS paper analyses. Only explicitly approved live MQM can submit requests."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from synth_mqm import pairwise_token_base as base
from synth_mqm.pairwise_negatives import fingerprint
from synth_mqm.pairwise_token_lengths import tier
from synth_mqm.pairwise_wikimedia import _load
from synth_mqm.rtt_perturb import _splice_segments

from . import native_bundle

RULES = ("rule_sparse", "rule_medium", "rule_heavy")
RTT = ("rtt_multi_hop", "rtt_low_resource")
METHODS = RULES + RTT
SPLITS = ("train", "validation", "test")
TIERS = ("short", "medium", "long")


def checked_rows(path, pin):
    digest = sha256()
    size = count = 0
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            size += len(line)
            count += 1
            yield _load(line)
    if (size, count, digest.hexdigest()) != (pin["bytes"], pin["rows"], pin["sha256"]):
        raise ValueError(f"artifact mismatch: {path.name}")


def length_summary(unit, pair, values):
    lengths = sorted(max(x, y) for x, y in values)
    return {"unit": unit, "pair": pair, "n": len(lengths),
            "median": lengths[(len(lengths) - 1) // 2], "p95": lengths[(95 * len(lengths) - 1) // 100],
            "either_gt2048": sum(n > 2048 for n in lengths),
            "both_gt2048": sum(min(x, y) > 2048 for x, y in values),
            "over8192": sum(n > 8192 for n in lengths)}


def wmt_comparison(config_path, manifest, glass):
    cfg, digest = base.config_settings(config_path)
    if digest != manifest["config_sha256"]:
        raise ValueError("wrong Base configuration for WMT comparison")
    counter, metadata = base.tokenizer_input(cfg)
    if metadata != manifest["tokenizer"]:
        raise ValueError("WMT tokenizer mismatch")
    summary, exclusions = [], []
    seen = set()
    for pin in manifest["raw_inputs"]:
        if pin["source"] != "wmt24pp":
            continue
        path = Path(cfg["raw"]["root"]) / "raw" / pin["repo"] / pin["revision"] / pin["path"]
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != pin["sha256"] or not pin["holdout"]:
            raise ValueError("WMT24++ file is not the pinned holdout")
        locale = path.stem
        pair = locale.split("_")[0]
        documents = defaultdict(list)
        excluded = Counter()
        segments = []
        for line in payload.splitlines():
            row = _load(line)
            if row["lp"] != locale or type(row["is_bad_source"]) is not bool:
                raise ValueError("invalid WMT24++ locale or source flag")
            if row["is_bad_source"] or row["domain"] == "canary":
                excluded["bad_source" if row["is_bad_source"] else "canary"] += 1
                continue
            sides = row["source"], row["target"]
            if not all(isinstance(t, str) and t.strip() for t in sides) or row["document_id"] in (None, ""):
                raise ValueError("missing WMT24++ post-edit, source or document ID")
            segments.append(tuple(map(counter, sides)))
            documents[row["domain"], row["document_id"]].append(sides)
        if not segments:
            raise ValueError("empty WMT24++ comparison")
        # Re-encode joined retained segments; summing lengths would count specials repeatedly.
        docs = [tuple(counter("\n\n".join(side)) for side in zip(*rows, strict=True)) for rows in documents.values()]
        summary.extend([length_summary("WMT segment", locale, segments), length_summary("WMT group", locale, docs)])
        exclusions.append({"pair": locale, "bad_source": excluded["bad_source"], "canary": excluded["canary"]})
        seen.add(pair)
    if not seen:
        raise ValueError("no pinned WMT24++ inputs")
    for pair in sorted(seen):
        if not any((pair, kind) in glass for kind in ("native", "bundle")):
            raise ValueError(f"no GLASS coverage for {pair}")
        for kind in ("native", "bundle"):
            if values := glass.get((pair, kind)):
                summary.append(length_summary(f"GLASS {kind}", pair, values))
    return summary, exclusions


def cues(text, source_tokens, target_tokens):
    # Absolute log length ratio has the same ordering as max/min, without a language-specific fit.
    ratio = max(source_tokens, target_tokens) / min(source_tokens, target_tokens)
    text = " ".join(text.casefold().split())
    n = len(text) - 7
    repetition = 1 - len({text[i:i + 8] for i in range(n)}) / n if n > 0 else 0
    return {"length_ratio": ratio, "repetition": repetition}


def edits(candidate, original):
    if candidate["method"] in RTT:
        changes = [(e["start"], e["end"], e["replacement"]) for e in candidate["edits"]]
        if not changes or _splice_segments(original, changes)[0] != candidate["text"]:
            raise ValueError("RTT splice mismatch")
        return ["sentence_replacement"] * len(changes)
    operations = []
    for error in candidate["errors"]:
        start, end = error["span_start"], error["span_end"]
        text = candidate["text"]
        if not 0 <= start <= end <= len(text) or text[start:end] != error["span_text"]:
            raise ValueError("rule span mismatch")
        operations.append(error["perturbation"])
    if not operations or operations != candidate["operations"]:
        raise ValueError("rule operation mismatch")
    return operations


def generation(root, manifest, originals, sections, split):
    totals = defaultdict(Counter)
    details, failures, operations = Counter(), Counter(), Counter()
    intensity = defaultdict(Counter)
    shortcuts = defaultdict(Counter)
    assignments, seen = {}, set()
    selection = Counter()
    outcomes = Counter()
    for group in checked_rows(root / "groups.jsonl", manifest["pool"]):
        row, variants = group["base"], group["candidates"]
        key, work, part = row["id"], row["group_id"], row["split"]
        restored = {k: v for k, v in row.items() if k not in {"group_id", "positive_status"}} | {"split": "train"}
        if key in seen or originals.get(key) != fingerprint(restored):
            raise ValueError("duplicate or mismatched GLASS original")
        seen.add(key)
        if not work or part not in SPLITS or assignments.setdefault(work, part) != part:
            raise ValueError("invalid or split work group")
        selection[part, row["tier"]] += 1
        methods = [v["method"] for v in variants]
        if len(methods) != 4 or tuple(methods[:3]) != RULES or methods[3] not in RTT:
            raise ValueError("missing or unexpected generation slot")
        x, y = row["length"]["sides"]
        original = row["sides"][1]["text"]
        baseline = cues(original, x, y) if "shortcuts" in sections and part == split else {}
        for v in variants:
            method = v["method"]
            status = v["status"]
            stats = totals[method]
            stats["slots"] += 1
            if status not in {"ok", "no_candidate"}:
                raise ValueError("unknown candidate status")
            reason = "ok" if status == "ok" else v["reason"]
            outcomes[f"{method}:{reason}"] += 1
            details[row["source"], row["pair"], row["tier"], row["origin"], part, method, status] += 1
            if status != "ok":
                failures[method, reason] += 1
                continue
            if v["text"] == original or not 1 <= v["token_count"] <= 8192:
                raise ValueError("unchanged or oversized candidate")
            ops = edits(v, original)
            stats.update(ok=1, edits=len(ops), tokens=y)
            intensity[method, row["tier"], row["origin"]].update(n=1, edits=len(ops), tokens=y)
            operations.update((method, op) for op in ops)
            if baseline:
                other = cues(v["text"], x, v["token_count"])
                for cue, value in baseline.items():
                    choice = "original" if value < other[cue] else "variant" if value > other[cue] else "tie"
                    shortcuts[method, row["tier"], cue][choice] += 1
    if {s: {t: selection[s, t] for t in TIERS} for s in SPLITS} != manifest["splits"]:
        raise ValueError("selection disagrees with split counts")
    if dict(outcomes) != manifest["outcomes"] or sum(v["ok"] for v in totals.values()) != manifest["triplets"]["rows"]:
        raise ValueError("candidate totals disagree with final manifest")
    tables = {}
    if "perturbations" in sections:
        tables["selection"] = [{"split": s, "tier": t, "originals": selection[s, t]} for s in SPLITS for t in TIERS]
        tables["yield"] = [
            {"method": m, "slots": totals[m]["slots"], "ok": totals[m]["ok"], "edits": totals[m]["edits"],
             "per_1k": round(1000 * totals[m]["edits"] / totals[m]["tokens"], 2) if totals[m]["tokens"] else None}
            for m in METHODS]
        tables["operations"] = [{"method": m, "operation": op, "n": n} for (m, op), n in sorted(operations.items())]
        tables["intensity"] = [
            {"method": m, "tier": t, "origin": o, **counts,
             "per_1k": round(1000 * counts["edits"] / counts["tokens"], 2)}
            for (m, t, o), counts in sorted(intensity.items())]
        tables["failures"] = [{"method": m, "reason": r, "n": n} for (m, r), n in sorted(failures.items())]
        tables["coverage"] = [
            {"source": s, "pair": p, "tier": t, "origin": o, "split": a, "method": m, "status": status, "n": n}
            for (s, p, t, o, a, m, status), n in sorted(details.items())]
    if "shortcuts" in sections:
        if not shortcuts:
            raise ValueError("no successful candidates in selected shortcut split")
        tables["shortcuts"] = [
            {"split": split, "method": m, "tier": t, "cue": cue, "n": c.total(),
             "original": c["original"], "variant": c["variant"], "tie": c["tie"]}
            for (m, t, cue), c in sorted(shortcuts.items())]
    return tables


def paper_fragments(tables):
    if "comparison" in tables:
        lines = [r"\begin{tabular}{lrrr}\toprule", r"Unit & Pairs & Either & Both\\\midrule"]
        for unit in ("WMT segment", "WMT group", "GLASS native", "GLASS bundle"):
            by_pair = defaultdict(list)
            for row in tables["comparison"]:
                if row["unit"] == unit:
                    by_pair[row["pair"].split("_")[0]].append(row)
            if by_pair:
                rates = [median(median(r[k] / r["n"] for r in rows) for rows in by_pair.values())
                         for k in ("either_gt2048", "both_gt2048")]
                lines.append(f"{unit} & {len(by_pair)} & {100*rates[0]:.1f} & {100*rates[1]:.1f}" + r"\\")
        yield "comparison", "\n".join([*lines, r"\bottomrule\end{tabular}"])
    if "shortcuts" in tables:
        lines = [r"\begin{tabular}{llrrr}\toprule", r"Cue & Tier & Orig. & Var. & Tie\\\midrule"]
        for cue, label in (("length_ratio", "Length"), ("repetition", "Repeat")):
            for t in TIERS:
                rows = [r for r in tables["shortcuts"] if r["cue"] == cue and r["tier"] == t]
                if rows:
                    values = [sum(r[k] for r in rows) for k in ("original", "variant", "tie")]
                    lines.append(f"{label} & {t} & " + " & ".join(map(str, values)) + r"\\")
        yield "shortcuts", "\n".join([*lines, r"\bottomrule\end{tabular}"])
    if "yield" in tables:
        labels = ("Sparse", "Medium", "Heavy", "Multi-hop", "Low-resource")
        lines = [r"\begin{tabular}{lrrr}\toprule", r"Method & Slots & Kept & Per 1k\\\midrule"]
        for label, row in zip(labels, tables["yield"], strict=True):
            density = "--" if row["per_1k"] is None else f"{row['per_1k']:.2f}"
            lines.append(f"{label} & {row['slots']:,} & {row['ok']:,} & {density}" + r"\\")
        yield "yield", "\n".join([*lines, r"\bottomrule\end{tabular}"])
    if "corpus" in tables:
        lines = [r"\begin{tabular}{lr}\toprule", r"Tier & Native share\\\midrule"]
        for t in TIERS:
            rows = [r for r in tables["corpus"] if r["tier"] == t]
            if rows:
                share = sum(r["n"] for r in rows if not r["bundle"]) / sum(r["n"] for r in rows)
                lines.append(rf"{t.title()} & \rule{{{share * 0.4:.4f}\linewidth}}{{1ex}} {share:.1%}".replace("%", r"\%") + r"\\")
        yield "native-share", "\n".join([*lines, r"\bottomrule\end{tabular}"])


def run(config, *, approval=None):
    if not isinstance(config["sections"], list) or not isinstance(config["formats"], list):
        raise ValueError("sections and formats must be lists")
    sections, formats = set(config["sections"]), set(config["formats"])
    if not sections or sections - {"corpus", "perturbations", "shortcuts", "wmt24pp", "mqm", "metrics", "native_bundle"}:
        raise ValueError("unknown or empty analysis sections")
    mode = config["mqm_benchmark"]["mode"] if "mqm" in sections else None
    if "mqm" in sections and mode not in ("prepare", "report", "live"):
        raise ValueError("unknown MQM mode")
    if (mode == "live") != bool(approval):
        raise ValueError("--approve-plan is required only for live MQM")
    if mode == "live" and approval != config["mqm_benchmark"]["approved_plan_sha256"]:
        raise ValueError("MQM approval does not match configured plan")
    if not formats or formats - {"csv", "json", "tex"} or config["shortcut_split"] not in SPLITS:
        raise ValueError("invalid output formats or shortcut split")
    root = Path(config["run_dir"])
    if sections == {"metrics"}:
        from . import metrics

        return metrics.run(config)
    if mode:
        from . import mqm_benchmark

        mqm_out = root / config["mqm_benchmark"]["out"]
        if sections == {"mqm"}:
            print(json.dumps(mqm_benchmark.run(config, approval=approval)))
            return mqm_out
    out = root / config["out"]
    if out.exists():
        raise FileExistsError(out)
    raw = (root / config["base"] / base.MANIFEST).read_bytes()
    digest = sha256(raw).hexdigest()
    manifest = _load(raw)
    pin = manifest["output"]
    if digest != config["base_sha256"] or manifest["holdout"]["final_selected_overlaps"] != 0:
        raise ValueError("Base pin or holdout mismatch")
    if _load((root / config["verification"]).read_bytes()) != {"action": "verify", "manifest_sha256": digest, "output": pin}:
        raise ValueError("missing or mismatched replay verification")
    binding = {"base_sha256": digest, "sections": sorted(sections), "shortcut_split": config["shortcut_split"],
               "analysis_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
    result = {}
    needs_generation = bool(sections & {"perturbations", "shortcuts"})
    if needs_generation:
        folder = root / config["generation"]
        receipt = _load((root / config["receipt"]).read_bytes())
        final, = checked_rows(folder / "manifest.json", receipt)
        if final["config"]["name"] != "glass-v2" or final["config"]["base"]["manifest_sha256"] != digest:
            raise ValueError("generation not bound to this Base")
        binding["generation_sha256"] = receipt["sha256"]
        if final["triplets"]["rows"] <= 0:
            raise ValueError("empty triplet export")
        triplets = folder / "triplets.jsonl"
        with triplets.open("rb") as stream:
            if (triplets.stat().st_size != final["triplets"]["bytes"]
                    or file_digest(stream, "sha256").hexdigest() != final["triplets"]["sha256"]):
                raise ValueError("triplet artifact mismatch")
    originals, lengths = {}, defaultdict(list)
    counts = Counter()
    long_records = []
    for row in checked_rows(root / config["base"] / base.ROWS, pin):
        x, y = row["length"]["sides"]
        bundle = row["origin"] == base.BUNDLE
        if row["id"] in originals or min(x, y) < 1 or tier(max(x, y)) != row["tier"] or not row["tier"]:
            raise ValueError("invalid Base tier or duplicate ID")
        originals[row["id"]] = fingerprint(row) if needs_generation else None
        counts[row["source"], row["pair"], row["tier"], row["origin"], bundle] += 1
        lengths[row["pair"], "bundle" if bundle else "native"].append((x, y))
        if "native_bundle" in sections and row["tier"] == "long":
            long_records.append((row["source"], row["pair"], bundle, row["id"], (x, y)))
    paired_plan = None
    if "native_bundle" in sections:
        paired_plan = native_bundle.plan(long_records, config["native_bundle"]) | {"base_sha256": digest}
        binding["native_bundle_plan_sha256"] = fingerprint(paired_plan)
        result["native_bundle_coverage"] = paired_plan["coverage"]
    if "corpus" in sections:
        result["corpus"] = [{"source": s, "pair": p, "tier": t, "origin": o, "bundle": b, "n": n}
                            for (s, p, t, o, b), n in sorted(counts.items())]
        result["lengths"] = [length_summary(k, p, v) for (p, k), v in sorted(lengths.items())]
    if "wmt24pp" in sections:
        result["comparison"], result["exclusions"] = wmt_comparison(root / config["base_config"], manifest, lengths)
    if needs_generation:
        result.update(generation(folder, final, originals, sections, config["shortcut_split"]))
    blocked = None
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        if mode:
            try:
                receipt = mqm_benchmark.run(config, approval=approval)
            except mqm_benchmark.RedactionError as exc:
                blocked = exc
                binding["sections"] = sorted(sections - {"mqm"})
                binding["mqm"] = {"mode": mode, "status": "blocked", "reason": str(exc)}
            else:
                binding["mqm"] = {"mode": mode, **receipt}
            print(json.dumps(binding["mqm"]))
            if blocked is None and mode != "prepare":
                report = _load((mqm_out / "results.json").read_bytes())
                if not report["complete"] or report["plan_sha256"] != receipt["plan_sha256"]:
                    raise ValueError("incomplete or mismatched MQM report")
                result["mqm"] = report["summary"]
                if "tex" in formats:
                    (stage / "calibration.tex").write_bytes((mqm_out / "calibration.tex").read_bytes())
        if "metrics" in sections:
            from . import metrics

            metric_out = metrics.run(config, output=stage / "metrics")
            metric_result = _load((metric_out / "results.json").read_bytes())
            binding["metrics_plan_sha256"] = metric_result["plan_sha256"]
        if paired_plan is not None:
            (stage / "native-bundle-plan.json").write_text(json.dumps(paired_plan, indent=2) + "\n", encoding="utf-8")
        (stage / "inputs.json").write_text(json.dumps(binding, indent=2), encoding="utf-8")
        if "json" in formats:
            (stage / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        if "csv" in formats:
            for name, rows in result.items():
                if rows:
                    with (stage / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                        writer.writeheader()
                        writer.writerows(rows)
        if "tex" in formats:
            for name, fragment in paper_fragments(result):
                (stage / f"{name}.tex").write_text(fragment + "\n", encoding="ascii")
        stage.rename(out)
    if blocked is not None:
        raise mqm_benchmark.RedactionError(f"Offline results saved to {out}; MQM blocked: {blocked}") from blocked
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("analysis.json"))
    parser.add_argument("--approve-plan", help="Exact prepared plan SHA-256, only for live MQM")
    args = parser.parse_args()
    print(run(_load(args.config.read_bytes()), approval=args.approve_plan))
