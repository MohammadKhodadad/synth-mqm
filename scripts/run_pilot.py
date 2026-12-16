"""Pilot: build a small MQM-annotated long-document dataset from the Wikipedia CX corpus.

Steps
1. Fetch cxpublishedtranslations metadata + latest CX text dump for a language pair (cached).
2. Rebuild long documents (source / raw MT / human post-edited target, section aligned).
3. Filter to long, main-namespace, full-MT-coverage documents with non-trivial post-editing.
4. Candidates per doc: clean human PE, raw MT (unlabeled proxy), and research-inspired perturbed
   variants with exact gold MQM error spans/severities/scores.
5. Write docs, candidates, summary.json, report.md, preview.md under data/.

Usage:
    python scripts/run_pilot.py --src en --tgt is
    python scripts/run_pilot.py --src en --tgt de --max-docs 12
"""

from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm import cx  # noqa: E402
from synth_mqm.perturb import (  # noqa: E402
    PERTURBATIONS,
    apply_perturbation,
    extract_entities,
    is_junk_sentence,
    prose_ratio,
    split_sentences,
)
from synth_mqm.render import annotation_line, render_sft_text  # noqa: E402
from synth_mqm.scoring import score_errors  # noqa: E402


def quantile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    vals = sorted(vals)
    idx = min(len(vals) - 1, max(0, int(p * (len(vals) - 1))))
    return vals[idx]


def word_count(text: str) -> int:
    return len(text.split())


def load_or_build_docs(src: str, tgt: str, data_dir: Path, snapshot: str | None) -> Dict[str, Any]:
    lp = f"{src}2{tgt}"
    raw_dir = data_dir / "raw" / "cx" / lp
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] metadata: cxpublishedtranslations {src}->{tgt} ...", flush=True)
    meta = cx.fetch_published_translations(src, tgt, cache_path=raw_dir / "metadata.json")
    print(f"      {len(meta)} published translations", flush=True)

    print(f"[2/5] dump: cx-corpora.{lp}.text.json.gz ...", flush=True)
    dump_path, snap = cx.download_dump(src, tgt, raw_dir, snapshot=snapshot)
    print(f"      {dump_path.name} ({dump_path.stat().st_size/1e6:.1f} MB, snapshot {snap})", flush=True)

    print("[3/5] reconstructing documents ...", flush=True)
    records = cx.load_dump_records(dump_path, src, tgt)
    docs = cx.reconstruct_docs(records)
    cx.attach_metadata(docs, meta)
    print(f"      {len(records)} section records -> {len(docs)} documents", flush=True)

    processed = data_dir / "processed" / f"cx_{lp}_docs.jsonl"
    processed.parent.mkdir(parents=True, exist_ok=True)
    with processed.open("w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")

    return {"lp": lp, "snapshot": snap, "meta": meta, "records": records, "docs": docs, "processed_path": processed}


def passes_filters(d: Dict[str, Any], args: argparse.Namespace) -> bool:
    ok = cx.is_pilot_doc(
        d,
        min_source_words=args.min_source_words,
        min_sections=args.min_sections,
        min_mt_coverage_words=args.min_mt_coverage,
        min_length_ratio=args.min_length_ratio,
        max_length_ratio=args.max_length_ratio,
        min_pe_edit_rate=args.min_pe_edit_rate,
        max_pe_edit_rate=args.max_pe_edit_rate,
    )
    if not ok:
        return False
    return prose_ratio(d["target_text"]) >= args.min_prose_ratio


def select_docs(docs: List[Dict[str, Any]], args: argparse.Namespace) -> List[Dict[str, Any]]:
    passed = [d for d in docs if passes_filters(d, args)]
    passed.sort(key=lambda d: (d["stats"]["source_words"], d["doc_id"]))
    if args.max_docs and len(passed) > args.max_docs:
        # Evenly spread across the length range.
        n = args.max_docs
        idxs = [round(i * (len(passed) - 1) / (n - 1)) for i in range(n)] if n > 1 else [len(passed) - 1]
        chosen = [passed[i] for i in sorted(set(idxs))]
    else:
        chosen = passed
    return chosen


def build_pools(selected_docs: List[Dict[str, Any]], docs_by_id: Dict[str, Dict[str, Any]], seed: int) -> List[Dict[str, str]]:
    """For each selected doc build a sentence/entity pool drawn from other selected docs."""
    rng = random.Random(seed)
    pools: List[Dict[str, str]] = []
    tgt_sentences_by_doc: Dict[str, List[str]] = {}
    ents_by_doc: Dict[str, List[str]] = {}
    for d in selected_docs:
        text = d["target_text"]
        sents = []
        for s in split_sentences(text):
            if "\n" in s.text or is_junk_sentence(s.text):
                continue
            if 8 <= len(s.text.split()) <= 30 and s.text.endswith(".") and s.text[0].isupper():
                sents.append(s.text)
        tgt_sentences_by_doc[d["doc_id"]] = sents
        ents_by_doc[d["doc_id"]] = extract_entities(text)
    for d in selected_docs:
        did = d["doc_id"]
        sents: List[str] = []
        ents: List[str] = []
        for other in selected_docs:
            if other["doc_id"] == did:
                continue
            sents.extend(tgt_sentences_by_doc[other["doc_id"]])
            ents.extend(ents_by_doc[other["doc_id"]])
        rng.shuffle(sents)
        rng.shuffle(ents)
        pools.append({"sentence_pool": sents[:3000], "entity_pool": list(dict.fromkeys(ents))[:3000]})
    return pools


def build_candidates(
    selected_docs: List[Dict[str, Any]],
    pools: List[Dict[str, str]],
    src: str,
    tgt: str,
    seed: int,
) -> List[Dict[str, Any]]:
    lp = f"{src}2{tgt}"
    rows: List[Dict[str, Any]] = []
    for doc, pool in zip(selected_docs, pools):
        did = doc["doc_id"]
        meta = doc.get("meta") or {}
        target_text = doc["target_text"]
        source_text = doc["source_text"]
        mt_text = doc["mt_text"]

        base = {
            "doc_id": did,
            "lang_pair": lp,
            "source_lang": src,
            "target_lang": tgt,
            "source_title": meta.get("sourceTitle"),
            "target_title": meta.get("targetTitle"),
            "source_url": meta.get("sourceURL"),
            "target_url": meta.get("targetURL"),
            "published_date": meta.get("publishedDate"),
            "doc_stats": doc["stats"],
        }

        # (a) clean human post-edited translation (seed for perturbations)
        pe_words = word_count(target_text)
        pe_errors: List[Dict[str, Any]] = []
        pe_scores = score_errors(pe_errors, pe_words)
        rows.append(
            {
                **base,
                "record_id": f"{lp}-{did}-cx_pe",
                "candidate_kind": "cx_pe",
                "perturbation": None,
                "candidate_text": target_text,
                "annotations": {
                    "label_status": "clean_seed_assumed",
                    "errors": pe_errors,
                    "scores": pe_scores,
                    "note": "Published human post-edited CX translation; treated as error-free seed. "
                            "Not guaranteed MQM-clean in reality (no human MQM audit yet).",
                },
            }
        )

        # (b) raw MT candidate (unlabeled, proxy statistics from MT -> PE edit distance)
        mt_stats = doc["stats"]
        rows.append(
            {
                **base,
                "record_id": f"{lp}-{did}-cx_mt",
                "candidate_kind": "cx_mt",
                "perturbation": None,
                "candidate_text": mt_text,
                "annotations": {
                    "label_status": "unlabeled_proxy_only",
                    "errors": [],
                    "scores": None,
                    "proxy": {
                        "mt_words": mt_stats["mt_words"],
                        "mt_coverage_words": mt_stats["mt_coverage_words"],
                        "pe_edit_rate_mt_to_target": mt_stats["pe_edit_rate_mt_to_target"],
                        "mt_engines": mt_stats["mt_engines"],
                        "note": "Raw CX machine translation of the same source. No gold MQM label yet; "
                                "MT->PE word edit rate is a proxy for post-edit effort, not an MQM score.",
                    },
                },
            }
        )

        # (c) research-inspired perturbations of the clean PE text
        ctx = {
            "source_text": source_text,
            "sentence_pool": pool["sentence_pool"],
            "entity_pool": pool["entity_pool"],
        }
        table = f"{seed}:{did}"
        doc_rng_holder = random.Random(table)
        # derive per-kind independent RNGs so applicability is stable if kind order changes
        kind_seeds = {}
        for kind in PERTURBATIONS:
            kind_seeds[kind] = doc_rng_holder.getrandbits(64)
        for kind in PERTURBATIONS:
            rng = random.Random(kind_seeds[kind])
            res = apply_perturbation(target_text, kind, rng, ctx)
            if res is None:
                continue
            new_text = res["text"]
            err = res["error"]
            words = word_count(new_text)
            scores = score_errors([err], words)
            rows.append(
                {
                    **base,
                    "record_id": f"{lp}-{did}-p_{kind}",
                    "candidate_kind": "perturbed",
                    "perturbation": kind,
                    "candidate_text": new_text,
                    "annotations": {
                        "label_status": "gold_by_construction",
                        "errors": [err],
                        "scores": scores,
                    },
                }
            )
    return rows


def make_preview(docs: List[Dict[str, Any]], rows: List[Dict[str, Any]], src: str, tgt: str) -> str:
    """Markdown preview: a perturbed example and an MT-vs-PE example."""
    docs_by_id = {d["doc_id"]: d for d in docs}
    out: List[str] = ["# Pilot preview\n"]
    # choose a perturbed example on the smallest selected doc that has a num_swap candidate
    pick = None
    for d in sorted(docs, key=lambda x: x["stats"]["source_words"]):
        for r in rows:
            if r["doc_id"] == d["doc_id"] and r["perturbation"] == "num_swap":
                pick = r
                break
        if pick:
            break
    if pick:
        doc = docs_by_id[pick["doc_id"]]
        err = pick["annotations"]["errors"][0]
        s, e = err["span_start"], err["span_end"]
        ctext = pick["candidate_text"]
        lo, hi = max(0, s - 140), min(len(ctext), e + 140)
        out += [
            "## Example 1 — perturbed candidate (`num_swap`)\n",
            f"- **Doc:** {pick['target_title']} ({pick['source_title']}) — {pick['doc_stats']['source_words']} source words, "
            f"{pick['doc_stats']['n_source_sections']} sections, raw MT engine(s): {list(pick['doc_stats']['mt_engines'])}",
            f"- **Source:** {pick['source_url']}",
            f"- **Target:** {pick['target_url']}",
            f"- **Perturbation:** {pick['perturbation']} → `{err['type']}` / **{err['severity']}** / weight {err['weight']} "
            f"(originally `{err['original_span_text']}` → `{err['span_text']}`)",
            f"- **Span offsets:** {s}–{e}",
            "",
            "**Candidate context (changed span in bold):**",
            "",
            "> " + (ctext[lo:s] + "**" + ctext[s:e] + "**" + ctext[e:hi]).replace("\n", " ") + "",
            "",
            "**Rendered draft (score at the end):**",
            "```text",
            render_sft_text(src, tgt, "<source document>", "<candidate translation>", [err], pick["annotations"]["scores"]),
            "```",
            "",
        ]
    # MT vs PE snippet
    mt_rows = [r for r in rows if r["candidate_kind"] == "cx_mt"]
    if mt_rows:
        r = sorted(mt_rows, key=lambda x: x["doc_stats"]["source_words"])[0]
        doc = docs_by_id[r["doc_id"]]
        sec = next((s for s in doc["sections"] if s["mt"] and s["source"] and len(s["target"].split()) > 25), None)
        if sec:
            out += [
                "## Example 2 — real MT vs human post-edited translation (CX)\n",
                f"- **Doc:** {doc['meta']['targetTitle']} ({doc['meta']['sourceTitle']}) — {doc['stats']['source_words']} source words; "
                f"MT engines: {doc['stats']['mt_engines']}; PE edit rate (word-level proxy): {doc['stats']['pe_edit_rate_mt_to_target']}",
                "", "**Source section:**", "", "> " + sec["source"].replace("\n", " ")[:900], "",
                "**Raw MT section:**", "", "> " + (sec["mt"] or "").replace("\n", " ")[:900], "",
                "**Human post-edited section:**", "", "> " + (sec["target"] or "").replace("\n", " ")[:900], "",
            ]
    return "\n".join(out)


def write_report(
    out_dir: Path,
    args: argparse.Namespace,
    bundle: Dict[str, Any],
    selected: List[Dict[str, Any]],
    passed: List[Dict[str, Any]],
    rows: List[Dict[str, Any]],
    elapsed: float,
) -> Dict[str, Any]:
    docs = bundle["docs"]
    meta = bundle["meta"]
    lp = bundle["lp"]

    def desc(vals: List[float]) -> Dict[str, float]:
        return {
            "n": len(vals),
            "median": round(st.median(vals), 2) if vals else 0,
            "p90": round(quantile(vals, 0.9), 2),
            "max": round(max(vals), 2) if vals else 0,
        }

    src_w = [d["stats"]["source_words"] for d in selected]
    tgt_w = [d["stats"]["target_words"] for d in selected]
    n_sec = [d["stats"]["n_source_sections"] for d in selected]
    mt_cov = [d["stats"]["mt_coverage_words"] for d in selected]
    pe_rate = [d["stats"]["pe_edit_rate_mt_to_target"] for d in selected if d["stats"]["pe_edit_rate_mt_to_target"] is not None]
    engines: Counter = Counter()
    for d in selected:
        engines.update(d["stats"]["mt_engines"])

    pert_counts: Counter = Counter(r["perturbation"] for r in rows if r["perturbation"])
    kind_counts: Counter = Counter(r["candidate_kind"] for r in rows)
    status_counts: Counter = Counter(r["annotations"]["label_status"] for r in rows)

    pert_table = []
    for kind, spec in PERTURBATIONS.items():
        w = spec["fn"] and None
        # find a representative weight from generated rows
        ex = next((r for r in rows if r.get("perturbation") == kind), None)
        weight = ex["annotations"]["errors"][0]["weight"] if ex else None
        pert_table.append(
            {
                "kind": kind,
                "mqm_type": spec["mqm"],
                "severity": spec["severity"],
                "weight": weight,
                "applied": pert_counts.get(kind, 0),
                "description": spec["description"],
                "research": spec["research"],
            }
        )

    pilot_titles = [
        {
            "doc_id": d["doc_id"],
            "target_title": (d.get("meta") or {}).get("targetTitle"),
            "source_title": (d.get("meta") or {}).get("sourceTitle"),
            "source_words": d["stats"]["source_words"],
            "target_words": d["stats"]["target_words"],
            "sections": d["stats"]["n_source_sections"],
            "mt_coverage_words": d["stats"]["mt_coverage_words"],
            "pe_edit_rate": d["stats"]["pe_edit_rate_mt_to_target"],
            "mt_engines": d["stats"]["mt_engines"],
            "prose_ratio": round(prose_ratio(d["target_text"]), 3),
            "passes": passes_filters(d, args),
        }
        for d in docs
    ]

    summary: Dict[str, Any] = {
        "lang_pair": lp,
        "snapshot": bundle["snapshot"],
        "generated_utc": cx.utc_now_iso(),
        "elapsed_sec": round(elapsed, 1),
        "funnel": {
            "api_translations": len(meta),
            "dump_records": len(bundle["records"]),
            "docs_reconstructed": len(docs),
            "docs_main_namespace": sum(1 for d in docs if d.get("main_namespace")),
            "docs_passing_filters": len(passed),
            "docs_in_pilot": len(selected),
        },
        "filters": {
            "min_source_words": args.min_source_words,
            "min_sections": args.min_sections,
            "min_mt_coverage_words": args.min_mt_coverage,
            "length_ratio": [args.min_length_ratio, args.max_length_ratio],
            "pe_edit_rate": [args.min_pe_edit_rate, args.max_pe_edit_rate],
            "min_prose_ratio": args.min_prose_ratio,
            "max_docs": args.max_docs,
        },
        "selected_stats": {
            "source_words": desc(src_w),
            "target_words": desc(tgt_w),
            "source_sections": desc(n_sec),
            "mt_coverage_words": desc(mt_cov),
            "pe_edit_rate_mt_to_target": desc(pe_rate),
            "mt_engines": dict(engines),
        },
        "candidates": {
            "total_rows": len(rows),
            "by_kind": dict(kind_counts),
            "by_label_status": dict(status_counts),
            "perturbations": {k: pert_counts.get(k, 0) for k in PERTURBATIONS},
        },
        "perturbation_table": pert_table,
        "pilot_docs": pilot_titles,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines: List[str] = []
    lines.append(f"# Pilot report — {lp} (CX corpus)\n")
    lines.append(f"- Generated: {summary['generated_utc']}  |  dump snapshot: `{bundle['snapshot']}`  |  runtime {elapsed:.1f}s")
    lines.append(f"- Source: `cx-corpora.{lp}.text.json.gz` + `cxpublishedtranslations` API")
    lines.append("")
    lines.append("## Funnel\n")
    lines.append("| Stage | Count |\n|---|---:|")
    for k, v in summary["funnel"].items():
        lines.append(f"| {k} | {v} |")
    lines.append("")
    lines.append("## Filters\n")
    lines.append("```json")
    lines.append(json.dumps(summary["filters"], indent=1))
    lines.append("```")
    lines.append("")
    lines.append("## Selected docs (pilot) — stats\n")
    lines.append("| Metric | n | median | p90 | max |\n|---|---:|---:|---:|---:|")
    for name, label in [
        ("source_words", "source words"),
        ("target_words", "target words"),
        ("source_sections", "source sections"),
        ("mt_coverage_words", "MT coverage (word share)"),
        ("pe_edit_rate_mt_to_target", "PE edit rate MT→target (proxy)"),
    ]:
        s = summary["selected_stats"][name]
        lines.append(f"| {label} | {s['n']} | {s['median']} | {s['p90']} | {s['max']} |")
    lines.append("")
    lines.append(f"- MT engines in selected docs: `{dict(engines)}`")
    lines.append("")
    lines.append("## Candidates\n")
    lines.append(f"- total rows: **{len(rows)}** — kinds: `{dict(kind_counts)}` — label status: `{dict(status_counts)}`")
    lines.append("")
    lines.append("| Perturbation | MQM type | Severity | Weight | Applied | Description | Research origin |\n|---|---|---|---:|---:|---|---|")
    for p in pert_table:
        lines.append(
            f"| `{p['kind']}` | {p['mqm_type']} | {p['severity']} | {p['weight']} | {p['applied']} / {len(selected)} | {p['description']} | {p['research']} |"
        )
    lines.append("")
    lines.append("## Selected documents\n")
    lines.append("| doc_id | target title | source title | src words | tgt words | sections | MT cov | PE edit rate | engines |\n|---|---|---|---:|---:|---:|---:|---:|---|")
    for d in selected:
        m = d.get("meta") or {}
        s = d["stats"]
        lines.append(
            f"| {d['doc_id']} | {m.get('targetTitle')} | {m.get('sourceTitle')} | {s['source_words']} | {s['target_words']} | "
            f"{s['n_source_sections']} | {s['mt_coverage_words']} | {s['pe_edit_rate_mt_to_target']} | {list(s['mt_engines'])} |"
        )
    lines.append("")
    lines.append("## Caveats\n")
    lines.append("- Section 0 of many CX docs is a flattened infobox/table; prose quality varies by section.")
    lines.append("- Candidates are chosen from non-citation prose sentences; reference/citation lines and quote-initial "
                 "citation titles are skipped by perturbation target selection.")
    lines.append("- PE edit rate is a word-level SequenceMatcher proxy for post-edit effort, not MQM.")
    lines.append("- `cx_pe` is treated as an error-free seed, not an audited MQM reference.")
    lines.append("- The raw MT candidate is **unlabeled** here; scoring it needs the LLM judge (GEMBA-MQM V2-style) or human annotation.")
    lines.append("- Perturbation severity mapping is a pilot choice: DEMETR marks many content perturbations as critical; "
                 "we use major (5) for localized content errors, critical (25) only for unrelated-sentence insertions. Adjust as needed.")
    lines.append("- Model-based perturbations from SMAUG (negation, mT5 mask in-fill, generated NE/number swaps) need language-specific "
                 "models/tools (Stanza + mT5); the pilot implements deterministic, language-agnostic equivalents.")
    lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="en")
    ap.add_argument("--tgt", default="is")
    ap.add_argument("--snapshot", default=None, help="dump snapshot YYYYMMDD (default: latest)")
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data"))
    ap.add_argument("--min-source-words", type=int, default=600)
    ap.add_argument("--min-sections", type=int, default=8)
    ap.add_argument("--min-mt-coverage", type=float, default=0.95)
    ap.add_argument("--min-length-ratio", type=float, default=0.5)
    ap.add_argument("--max-length-ratio", type=float, default=2.0)
    ap.add_argument("--min-pe-edit-rate", type=float, default=0.05)
    ap.add_argument("--max-pe-edit-rate", type=float, default=0.9)
    ap.add_argument("--min-prose-ratio", type=float, default=0.6,
                    help="min share of non-citation prose sentences in the target text")
    ap.add_argument("--max-docs", type=int, default=0, help="0 = all docs passing filters")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    t0 = time.time()
    data_dir = Path(args.data_dir)
    bundle = load_or_build_docs(args.src, args.tgt, data_dir, args.snapshot)
    lp = bundle["lp"]
    docs = bundle["docs"]

    print("[4/5] selecting docs and generating candidates ...", flush=True)
    selected = select_docs(docs, args)
    passed = [d for d in docs if passes_filters(d, args)]
    if not selected:
        print("No documents passed the filters. Relax thresholds or try another pair.", flush=True)
        return
    pools = build_pools(selected, {d["doc_id"]: d for d in docs}, args.seed)
    rows = build_candidates(selected, pools, args.src, args.tgt, args.seed)

    out_dir = data_dir / "pilot" / lp
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "pilot_docs.jsonl").open("w", encoding="utf-8") as fh:
        for d in selected:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    with (out_dir / "pilot_candidates.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = write_report(out_dir, args, bundle, selected, passed, rows, time.time() - t0)
    (out_dir / "preview.md").write_text(make_preview(selected, rows, args.src, args.tgt), encoding="utf-8")

    print("[5/5] done.", flush=True)
    print(json.dumps({k: summary[k] for k in ["lang_pair", "funnel", "selected_stats", "candidates"]}, ensure_ascii=False, indent=1)[:4000])


if __name__ == "__main__":
    main()
