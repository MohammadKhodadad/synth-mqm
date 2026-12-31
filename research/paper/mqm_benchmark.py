"""Prepare, judge or report the matched GLASS experiment without regenerating variants."""

import argparse
import csv
import io
import json
import os
import random
import re
from collections import Counter, defaultdict
from contextlib import closing
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from synth_mqm import pairwise_mqm as ledger
from synth_mqm import pairwise_mqm_judge as judge
from synth_mqm.pairwise_mqm_authority import open_reservation_authority
from synth_mqm.pairwise_negatives import StageError, _private_open, encode, fingerprint
from synth_mqm.pairwise_wikimedia import _load, private_workspace
from synth_mqm.perturb import word_count

from . import matched_mqm
from .analyze import METHODS, RTT, RULES, TIERS, checked_rows


class RedactionError(StageError):
    """An outgoing comparison cannot be safely redacted."""


CONTACT = re.compile(
    r"(?P<email>(?:(?<![\w.!#$%&'*+/=?^_`{|}~-])[\w.!#$%&'*+/=?^_`{|}~-]+[ \t]*)?[@＠][ \t]*[\w-]+(?:\.[\w-]+)*)"
    r"|(?P<phone>[+＋][ \t(]*\d(?:[ \t()./-]*\d){6,}(?:[ \t]*(?:ext\.?|x)[ \t]*\d+)?)",
    re.IGNORECASE,
)


def redact(text, aliases, spans=()):
    parts, changes = [], []
    pos = 0
    for match in CONTACT.finditer(text):
        kind = match.lastgroup
        value = match.group()
        identity = re.sub(r"[ \t]", "", value).replace("＠", "@") if kind == "email" else re.sub(r"\D", "", value)
        index = aliases[kind].setdefault(identity, len(aliases[kind]) + 1)
        token = f"contact{index}@example.invalid" if kind == "email" else f"[PHONE_{index}]"
        parts.extend((text[pos:match.start()], token))
        changes.append((match.start(), match.end(), len(token) - len(value)))
        pos = match.end()
    parts.append(text[pos:])
    # Only generated placeholders may contain an address marker.
    if any(re.search(r"[@＠]|[+＋][ \t(]*\d(?:[ \t()./-]*\d){6,}", p) for p in parts[::2]):
        raise RedactionError("unresolved contact pattern in selected request")
    mapped = []
    for start, end in spans:
        if any(start < b and end > a for a, b, _ in changes):
            raise RedactionError("rule edit overlaps a redacted contact")
        offset = sum(delta for _, b, delta in changes if b <= start)
        mapped.append((start + offset, end + offset))
    return "".join(parts), mapped


def reconstruct(groups, rows):
    wanted = {r["id"]: r for r in rows}
    if len(wanted) != len(rows) or len({r["group_id"] for r in rows}) != len(rows):
        raise StageError("sample repeats an original or work group")
    requests, spans = {}, {}
    for group in groups:
        base = group["base"]
        row = wanted.pop(base["id"], None)
        if row is None:
            continue
        methods = set(row["variants"])
        if methods not in (set(RULES), {RTT[0]}, {RTT[1]}):
            raise StageError("incomplete or mixed calibration arm")
        if row not in list(matched_mqm.options([group], Counter())):
            raise StageError("sample does not match pinned training group")
        source, target = base["sides"]
        aliases = {"email": {}, "phone": {}}
        safe_source, _ = redact(source["text"], aliases)
        texts = [(None, target["text"], [])]
        for v in group["candidates"]:
            if v["method"] not in methods:
                continue
            offsets = [(e["span_start"], e["span_end"]) for e in v["errors"]] if v["method"] in RULES else []
            texts.append((v["method"], v["text"], offsets))
        for method, text, offsets in texts:
            safe_target, mapped = redact(text, aliases, offsets)
            request = judge.Request(source["language"], target["language"], safe_source, safe_target)
            key, estimate = request.key, request.estimate()
            if key in requests or estimate["reserve_nanousd"] is None:
                raise RedactionError("redaction produced duplicate or oversized requests")
            requests[key] = request, estimate, word_count(safe_source)
            if method is None:
                row.update(original=key, reserve=estimate["reserve_nanousd"])
            else:
                row["variants"][method].update(key=key, reserve=estimate["reserve_nanousd"])
                spans[key] = mapped
        row["contacts"] = {kind: len(values) for kind, values in aliases.items()}
    if wanted:
        raise StageError("sample originals missing from export")
    return dict(sorted(requests.items())), spans


def inputs(config):
    root = Path(config["run_dir"])
    policy, cfg = config["mqm_validation"], config["mqm_benchmark"]
    sample = root / policy["out"]
    if not sample.exists() and cfg["mode"] == "prepare":
        matched_mqm.run(config)
    rows = _load((sample / "sample.json").read_bytes())
    report = _load((sample / "report.json").read_bytes())
    if (fingerprint(rows) != cfg["sample_sha256"] or report["sample_sha256"] != cfg["sample_sha256"]
            or report["policy"] != policy or report["judge"] != judge.policy_receipt()
            or report["base_sha256"] != config["base_sha256"] or report["shortfalls"]):
        raise StageError("sample, policy or judge mismatch")
    counts = Counter((r["tier"], m) for r in rows for m in r["variants"])
    quotas = policy["per_method"]
    if (set(quotas) != set(TIERS) or any(type(n) is not int or n < 1 for n in quotas.values())
            or counts != {(t, m): quotas[t] for m in METHODS for t in TIERS}):
        raise StageError("method by tier quota mismatch")
    folder = root / config["generation"]
    receipt = _load((root / config["receipt"]).read_bytes())
    manifest, = checked_rows(folder / "manifest.json", receipt)
    verify = _load((root / config["verification"]).read_bytes())
    if (receipt["sha256"] != policy["generation_sha256"] or verify["action"] != "verify"
            or verify["manifest_sha256"] != config["base_sha256"]
            or manifest["config"]["base"]["manifest_sha256"] != config["base_sha256"]):
        raise StageError("generation or replay receipt mismatch")
    requests, spans = reconstruct(checked_rows(folder / "groups.jsonl", manifest["pool"]), rows)
    stats = matched_mqm.summarize(rows)
    stats["contacts_per_group_total"] = {k: sum(r["contacts"][k] for r in rows) for k in ("email", "phone")}
    stats["redacted_assignment_sha256"] = fingerprint(rows)
    cap = Decimal(str(policy["max_cost_usd"]))
    if not 0 < cap <= 8 or Decimal(stats["reserve_usd"]) > cap:
        raise StageError("full reservation exceeds approved cap")
    if len(requests) != stats["requests"] or len(requests) != 8 * sum(quotas.values()):
        raise StageError("incorrect unique request count")
    return rows, requests, spans, stats, int(cap * 1_000_000_000)


def compare(rows, results, spans):
    comparisons = []
    order = Counter(eligible=0, scored=0, strict=0)
    for row in rows:
        original = ledger._annotation(row["original"], results)
        penalties = {}
        for method, variant in row["variants"].items():
            key = variant["key"]
            candidate = ledger._annotation(key, results)
            item = {k: row[k] for k in ("source", "pair", "tier", "origin", "group_id")}
            item.update(method=method, original_status=original["status"], variant_status=candidate["status"],
                        outcome="unscored", delta=None, error_delta=None, original_penalty=None,
                        variant_penalty=None, localized_edits=0, overlapping_edits=0, zero_width_edits=0)
            if original["status"] == candidate["status"] == "scored":
                before, after = (round(r["scores"]["penalty_total"], 1) for r in (original, candidate))
                penalties[method] = after
                item.update(original_penalty=before, variant_penalty=after,
                            delta=1000 * (after - before) / row["target_tokens"],
                            error_delta=len(candidate["errors"]) - len(original["errors"]),
                            outcome="worse" if after > before else "better" if after < before else "tie")
                for start, end in spans.get(key, ()):
                    if start == end:
                        item["zero_width_edits"] += 1
                    else:
                        item["localized_edits"] += 1
                        item["overlapping_edits"] += any(
                            judge._overlap((start, end), e["target_span"]) for e in candidate["errors"])
            comparisons.append(item)
        if set(row["variants"]) == set(RULES):
            order["eligible"] += 1
            if len(penalties) == 3:
                order["scored"] += 1
                a, b, c = (penalties[m] for m in RULES)
                order["strict"] += round(original["scores"]["penalty_total"], 1) < a < b < c
    return comparisons, order


def aggregate(items, replicates, seed):
    groups = defaultdict(list)
    for item in items:
        for field in ("method", "tier", "source", "pair", "origin"):
            groups[field, item[field]].append(item)
        groups["method_tier", f"{item['method']}:{item['tier']}"].append(item)
    summary = []
    rng = random.Random(seed)
    for (field, value), group in sorted(groups.items()):
        counts = Counter(i["outcome"] for i in group)
        scored = [i for i in group if i["delta"] is not None]
        n = len(scored)
        record = {"dimension": field, "value": value, "total": len(group), "scored": n,
                  **{k: counts[k] for k in ("worse", "tie", "better", "unscored")},
                  "worse_rate": counts["worse"] / n if n else None,
                  "mean_delta_per_1k": fmean(i["delta"] for i in scored) if n else None,
                  "mean_error_delta": fmean(i["error_delta"] for i in scored) if n else None,
                  "ci_low": None, "ci_high": None}
        for k in ("localized_edits", "overlapping_edits", "zero_width_edits"):
            record[k] = sum(i[k] for i in scored)
        # At most one comparison per work per method; do not bootstrap pooled rows.
        if field == "method" and n > 1:
            values = [i["delta"] for i in scored]
            means = sorted(fmean(rng.choices(values, k=n)) for _ in range(replicates))
            record.update(ci_low=means[int(.025 * (replicates - 1))], ci_high=means[int(.975 * (replicates - 1))])
        summary.append(record)
    return summary


def write_fragment(path, text):
    part = path.with_suffix(".part")
    with _private_open(part) as stream:
        stream.write(text.encode("utf-8"))
    part.replace(path)


def publish(out, plan_id, rows, results, spans, cfg, seed):
    items, order = compare(rows, results, spans)
    summary = aggregate(items, cfg["bootstrap_replicates"], seed)
    statuses = Counter(ledger._annotation(key, results)["status"] for r in rows
                       for key in [r["original"], *(v["key"] for v in r["variants"].values())])
    usage = [r["usage"] for r in results.values() if r and "usage" in r]
    report = {"plan_sha256": plan_id, "label": ledger.LABEL, "requests": statuses, "ordering": order,
              "usage_covered": len(usage), "bootstrap_replicates": cfg["bootstrap_replicates"],
              "observed_estimate_usd": judge.usd(sum(u["token_price_estimate_nanousd"] for u in usage)),
              "complete": statuses["scored"] == statuses.total(), "summary": summary}
    ledger._write_json(out, "comparisons.json", items)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
    write_fragment(out / "summary.csv", buffer.getvalue())
    lines = [r"\begin{tabular}{lrrrrr}\toprule", r"Method & $n$ & W & T & B & $\Delta$\\\midrule"]
    labels = dict(zip(METHODS, ("Sparse", "Medium", "Heavy", "Multi-hop", "Low-res."), strict=True))
    for s in summary:
        if s["dimension"] == "method":
            delta = f"{s['mean_delta_per_1k']:.2f}" if s["scored"] else "--"
            lines.append(f"{labels[s['value']]} & {s['scored']} & {s['worse']} & {s['tie']} & {s['better']} & "
                         + delta + r"\\")
    lines.append(r"\bottomrule\end{tabular}")
    write_fragment(out / "calibration.tex", "\n".join(lines))
    ledger._write_json(out, "results.json", report)
    return report


def run(config, *, approval=None):
    cfg, policy = config["mqm_benchmark"], config["mqm_validation"]
    mode = cfg["mode"]
    if mode not in ("prepare", "live", "report") or (mode == "live") != bool(approval):
        raise StageError("live requires explicit --approve-plan; other modes forbid it")
    if type(cfg["bootstrap_replicates"]) is not int or not 100 <= cfg["bootstrap_replicates"] <= 100000:
        raise StageError("invalid bootstrap replicate count")
    root = Path(config["run_dir"])
    out, state = root / cfg["out"], root / cfg["reservation_state_dir"]
    prepare = mode == "prepare"
    private_workspace(root)
    private_workspace(state, create=prepare)
    private_workspace(out, create=prepare)
    rows, requests, spans, stats, cap = inputs(config)
    saved = out / "plan.json"
    if saved.is_symlink() or (not prepare and not saved.is_file()):
        raise StageError("use the original prepared plan")
    with closing(ledger._open_checkpoint(out, create=prepare and not saved.exists())) as db:
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        db.execute("BEGIN EXCLUSIVE")
        # Exclusive locking persists across commits; SQLite requires synchronous outside a transaction.
        db.commit()
        binding = ledger._bind_ledger(db, out, require_existing=saved.exists())
        with open_reservation_authority(state, out, binding, create=prepare and not saved.exists()) as authority:
            plan = {"experiment": "glass-matched-contact-redaction-v1", "sample_sha256": cfg["sample_sha256"],
                    "base_sha256": config["base_sha256"], "policy": policy, "judge": judge.policy_receipt(),
                    "ledger": binding, "authority": authority.binding, "stats": stats,
                    "request_keys": sorted(requests), "cap_nanousd": cap}
            raw = (encode(plan) + "\n").encode()
            plan_id = sha256(raw).hexdigest()
            if saved.exists() and saved.read_bytes() != raw:
                raise StageError("prepared plan or ledger changed")
            if prepare:
                ledger._prepare_ledger(db, plan_id, authority=authority)
                ledger._start_ledger(db, plan_id, requests, require_prepared=True, authority=authority)
                ledger._write_json(out, "plan.json", plan)
                return {"prepared": plan_id, "reserve_usd": stats["reserve_usd"], "requests": len(requests)}
            guard = {"require_prepared": True, "authority": authority}
            if mode == "live":
                if approval != plan_id or cfg["approved_plan_sha256"] != plan_id:
                    raise StageError("approval must match exact prepared plan")
                with judge.StandardResponses(os.environ.get("OPENAI_API_KEY")) as transport:
                    results = ledger._judge_all(db, plan_id, requests, transport.submit, cap_nanousd=cap, **guard)
            else:
                results = ledger._start_ledger(db, plan_id, requests, **guard)
            report = publish(out, plan_id, rows, results, spans, cfg, policy["seed"])
            if not report["complete"]:
                raise StageError(f"incomplete judgments; review private results: {dict(report['requests'])}")
            return {"plan_sha256": plan_id, "requests": report["requests"], "ordering": report["ordering"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("analysis.json"))
    parser.add_argument("--approve-plan")
    args = parser.parse_args()
    print(json.dumps(run(_load(args.config.read_bytes()), approval=args.approve_plan)))
