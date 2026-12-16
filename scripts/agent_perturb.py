"""LLM-perturber pipeline (batch 3): prepare tasks and ingest/validate results.

Usage:
    python scripts/agent_perturb.py prepare --lp en2is --doc-ids 1288174,2096638 --ops negation,antonym,tense
    # -> data/pilot/<lp>/llm_perturb/input/{INSTRUCTIONS.md, tasks.jsonl}  (+ empty output/ dir)
    # an agent reads tasks.jsonl and writes data/pilot/<lp>/llm_perturb/output/results.jsonl
    python scripts/agent_perturb.py ingest --lp en2is
    # -> validates edits, writes data/pilot/<lp>/llm_perturbed_candidates.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm import cx  # noqa: E402
from synth_mqm.llm_perturb import (  # noqa: E402
    LLM_OPS,
    build_instructions,
    single_edit_region,
    validate_edited_sentence,
)
from synth_mqm.perturb import prose_sentences  # noqa: E402
from synth_mqm.scoring import make_error, score_errors  # noqa: E402


def cmd_prepare(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir) / "pilot" / args.lp
    docs = {d["doc_id"]: d for d in map(json.loads, (data_dir / "pilot_docs.jsonl").open(encoding="utf-8"))}
    doc_ids = [x.strip() for x in args.doc_ids.split(",") if x.strip()]
    missing = [x for x in doc_ids if x not in docs]
    if missing:
        raise SystemExit(f"Unknown doc_ids: {missing}")
    ops = [x.strip() for x in args.ops.split(",") if x.strip()]
    bad_ops = [x for x in ops if x not in LLM_OPS]
    if bad_ops:
        raise SystemExit(f"Unknown ops: {bad_ops}. Valid: {list(LLM_OPS)}")

    inp = data_dir / "llm_perturb" / "input"
    out = data_dir / "llm_perturb" / "output"
    inp.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    tasks: List[Dict[str, Any]] = []
    for did in doc_ids:
        d = docs[did]
        meta = d.get("meta") or {}
        text = d["target_text"]
        rng = random.Random(f"{args.seed}:{did}:llm_perturb")
        sents = prose_sentences(text, min_words=8)
        # keep only sentence instances that are unique in the document (so we can locate the edit later)
        seen = Counter(s.text for s in sents)
        uniq = [s for s in sents if seen[s.text] == 1 and text.count(s.text) == 1]
        if args.sentence_min_words and args.sentence_max_words:
            uniq = [s for s in uniq if args.sentence_min_words <= len(s.text.split()) <= args.sentence_max_words]
        order = uniq[:]
        rng.shuffle(order)
        if not order:
            print(f"[warn] no unique prose sentence in {did}")
            continue
        for i, op in enumerate(ops):
            spec = LLM_OPS[op]
            sent = order[i % len(order)]
            tasks.append(
                {
                    "task_id": f"{args.lp}-{did}-llm_{op}",
                    "doc_id": did,
                    "lang_pair": args.lp,
                    "source_lang": d["source_lang"],
                    "target_lang": d["target_lang"],
                    "source_title": meta.get("sourceTitle"),
                    "target_title": meta.get("targetTitle"),
                    "op": op,
                    "category": spec["category"],
                    "severity": spec["severity"],
                    "instruction": spec["instruction"],
                    "target_language": d["target_lang"],
                    "target_sentence": sent.text,
                }
            )

    with (inp / "tasks.jsonl").open("w", encoding="utf-8") as fh:
        for t in tasks:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    src, tgt = args.lp.split("2")
    (inp / "INSTRUCTIONS.md").write_text(build_instructions(src, tgt), encoding="utf-8")
    print("tasks:", len(tasks), "->", inp / "tasks.jsonl")
    print("instructions:", inp / "INSTRUCTIONS.md")
    print("output dir:", out)
    print("ops:", ", ".join(ops), "| docs:", ", ".join(doc_ids))


def cmd_ingest(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir) / "pilot" / args.lp
    inp = data_dir / "llm_perturb" / "input"
    out = data_dir / "llm_perturb" / "output"
    tasks = [json.loads(l) for l in (inp / "tasks.jsonl").open(encoding="utf-8")]
    results_path = out / "results.jsonl"
    if not results_path.exists():
        raise SystemExit(f"Missing results file: {results_path}")
    results: Dict[str, Dict[str, Any]] = {}
    dup = 0
    for line in results_path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] unparseable results line skipped: {exc}")
            continue
        tid = str(obj.get("task_id"))
        if tid in results:
            dup += 1
        results[tid] = obj
    print(f"tasks={len(tasks)} results={len(results)} duplicate_task_ids={dup}")

    docs = {d["doc_id"]: d for d in map(json.loads, (data_dir / "pilot_docs.jsonl").open(encoding="utf-8"))}
    rows: List[Dict[str, Any]] = []
    stats = Counter()
    task_ids = {t["task_id"] for t in tasks}
    for tid in results:
        if tid not in task_ids:
            print(f"[warn] result for unknown task_id ignored: {tid}")
            stats["unknown_task"] += 1

    for t in tasks:
        tid = t["task_id"]
        op = t["op"]
        spec = LLM_OPS[op]
        doc = docs[t["doc_id"]]
        meta = doc.get("meta") or {}
        target_text = doc["target_text"]
        orig_sent = t["target_sentence"]
        res = results.get(tid)
        if res is None:
            print(f"[skip] {tid}: no result")
            stats["missing_result"] += 1
            continue
        if res.get("skip"):
            print(f"[skip] {tid}: model skipped ({str(res.get('reason'))[:140]})")
            stats["model_skipped"] += 1
            continue
        ok, problems, info = validate_edited_sentence(orig_sent, res.get("edited_sentence"))
        if not ok:
            print(f"[reject] {tid}: {'; '.join(problems)}")
            stats["rejected"] += 1
            continue
        edited_sent = res["edited_sentence"].strip()
        # locate the original sentence in the document (must be unique)
        if target_text.count(orig_sent) != 1:
            print(f"[reject] {tid}: original sentence not unique in target_text ({target_text.count(orig_sent)} matches)")
            stats["rejected"] += 1
            continue
        pos = target_text.find(orig_sent)
        new_text = target_text[:pos] + edited_sent + target_text[pos + len(orig_sent):]
        o_s, o_e, e_s, e_e = single_edit_region(orig_sent, edited_sent)
        span_start = pos + e_s
        span_end = pos + e_e
        span_text = edited_sent[e_s:e_e]
        orig_mid = orig_sent[o_s:o_e]
        if new_text[span_start:span_end] != span_text:
            print(f"[reject] {tid}: span check failed after splicing")
            stats["rejected"] += 1
            continue
        removed = orig_mid if (not span_text and orig_mid) else None
        err = make_error(
            spec["category"], spec["subcategory"], spec["severity"],
            span_start, span_end, span_text,
            perturbation=f"llm_{op}",
            original_span_text=orig_mid or None,
            removed_text=removed,
            note=(spec["description"] + (f" | model note: {str(res.get('note'))[:200]}" if res.get("note") else "")),
            source_inspiration=f"LLM perturber (batch 3) · {spec['research']}",
        )
        words = max(1, len(new_text.split()))
        scores = score_errors([err], words)
        rows.append(
            {
                "record_id": f"{args.lp}-{t['doc_id']}-llm_{op}",
                "doc_id": t["doc_id"],
                "lang_pair": args.lp,
                "source_lang": doc["source_lang"],
                "target_lang": doc["target_lang"],
                "source_title": meta.get("sourceTitle"),
                "target_title": meta.get("targetTitle"),
                "source_url": meta.get("sourceURL"),
                "target_url": meta.get("targetURL"),
                "published_date": meta.get("publishedDate"),
                "doc_stats": doc["stats"],
                "candidate_kind": "llm_perturbed",
                "perturbation": f"llm_{op}",
                "op": op,
                "candidate_text": new_text,
                "annotations": {
                    "label_status": "llm_generated_pending_audit",
                    "errors": [err],
                    "scores": scores,
                    "llm": {"op": op, "edited_sentence": edited_sent, "note": res.get("note"),
                            "similarity": info["similarity"], "provenance": "subagent/LLM perturber batch 3"},
                },
            }
        )
        stats["accepted"] += 1
        print(f"[ok] {t['doc_id']} {op:18s} {spec['category']}/{spec['subcategory']} / {spec['severity']} | "
              f"{orig_mid[:40]!r} -> {span_text[:40]!r} (sim {info['similarity']})")

    out_path = data_dir / "llm_perturbed_candidates.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("stats:", dict(stats))
    print("wrote", out_path, f"({len(rows)} rows)")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--lp", required=True)
    p.add_argument("--doc-ids", required=True)
    p.add_argument("--ops", required=True)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--sentence-min-words", type=int, default=10)
    p.add_argument("--sentence-max-words", type=int, default=40)
    p.add_argument("--data-dir", default=str(REPO_ROOT / "data"))
    p.set_defaults(func=cmd_prepare)
    q = sub.add_parser("ingest")
    q.add_argument("--lp", required=True)
    q.add_argument("--data-dir", default=str(REPO_ROOT / "data"))
    q.set_defaults(func=cmd_ingest)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
