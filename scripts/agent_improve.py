"""Prepare / ingest an agent "improver" pass for pilot documents.

Quality ladder per document:
    BETTER  = agent-improved translation (minimal edits on the human PE, with edit rationales)
    DEFAULT = published human post-edited CX translation (assumed clean seed)
    WORSE   = perturbed copies of DEFAULT with gold MQM errors (see perturb.py)

Usage:
    python scripts/agent_improve.py prepare --lp en2is --doc-ids 1288174,2096638,2044571
    # -> writes data/pilot/<lp>/improve/input/{INSTRUCTIONS.md, docs.jsonl}
    # an agent reads docs.jsonl and writes data/pilot/<lp>/improve/output/<doc_id>.json
    python scripts/agent_improve.py ingest --lp en2is
    # -> validates edits and writes data/pilot/<lp>/agent_improved.jsonl
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm import cx  # noqa: E402

ALLOWED_CATEGORIES = [
    "accuracy/mistranslation", "accuracy/omission", "accuracy/addition", "accuracy/untranslated",
    "fluency/grammar", "fluency/punctuation", "fluency/spelling", "fluency/register",
    "fluency/inconsistency", "terminology/inappropriate for context", "terminology/inconsistent use",
    "style/awkward",
]
ALLOWED_SEVERITIES = ["minor", "major", "critical"]

INSTRUCTIONS = """# Improver task — make a MINIMAL-EDIT improvement pass on human post-edited translations

You are an expert English→{tgt_name} translation post-editor. For each document in `docs.jsonl`,
compare `target_text` (the published human post-edited translation) against `source_text`
(the English source article). Produce an *improved* target version by fixing only genuine
translation problems that are still left in `target_text`.

## Files

- Input: `input/docs.jsonl` — one JSON object per line with keys:
  `doc_id, lang_pair, source_lang, target_lang, source_title, target_title, source_url, target_url, source_text, target_text`
- Output: write ONE JSON file per document to `output/<doc_id>.json` (create the file; do not touch other files).

## Output schema (strict JSON, UTF-8)

```json
{{
  "doc_id": "<same id>",
  "improved_text": "<FULL improved target text; identical section/paragraph structure to target_text (same \\n\\n breaks)>",
  "edits": [
    {{
      "original": "<EXACT substring of target_text, occurring exactly once>",
      "improved": "<replacement text>",
      "category": "<one of the allowed MQM categories>",
      "severity": "minor|major|critical",
      "reason": "<short justification, referring to the source content>"
    }}
  ]
}}
```

Allowed categories: {cats}.

## Rules (important)

1. **Minimal edits only.** Change text only where `target_text` clearly deviates from `source_text`
   (wrong meaning, mistranslation, omission of source content, added content not in source,
   untranslated text, wrong name/number/term, broken grammar) or is clearly awkward/unnatural enough
   to count as an MQM style/fluency issue. If a passage is acceptable, keep it verbatim.
   It is perfectly fine to return `edits: []` and `improved_text == target_text` if nothing is clearly wrong.
2. **Do not add new information** and do not remove correct content. Preserve names, numbers and
   punctuation where correct. Icelandic proper names already in `target_text` may stay if correct.
3. **Keep structure identical.** Keep all `\\n\\n` paragraph/section breaks exactly as in `target_text`;
   do not merge/split/delete sections. Ignore infobox-like first sections and template remnants unless
   they contain an obvious translation error.
4. **Edit spans should be small** (a phrase or one sentence at most). `original` must be an exact
   substring of `target_text` that occurs **exactly once**; `improved` is its replacement.
   `improved_text` must equal `target_text` after applying all your edits.
   Do not let edit spans overlap.
5. **Be conservative and defensible.** Every edit must be justified by comparing with the source.
   Prefer 0–10 high-confidence edits per document over many speculative ones.
6. **Severity:** minor = does not impede understanding; major = meaning changed/lost or clearly
   disruptive; critical = incomprehensible. Use minor/major mostly.
7. Write valid JSON with proper Icelandic characters (UTF-8). Use Python's `json.dump(..., ensure_ascii=False)`
   if helpful. Do not truncate: `improved_text` must contain the complete document.

When finished, reply with: per doc_id, number of edits, and any edits you were unsure about.
"""


def cmd_prepare(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir) / "pilot" / args.lp
    docs = {d["doc_id"]: d for d in map(json.loads, (data_dir / "pilot_docs.jsonl").open(encoding="utf-8"))}
    doc_ids = [x.strip() for x in args.doc_ids.split(",") if x.strip()]
    missing = [x for x in doc_ids if x not in docs]
    if missing:
        raise SystemExit(f"Unknown doc_ids: {missing}")

    inp = data_dir / "improve" / "input"
    out = data_dir / "improve" / "output"
    inp.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    tgt_name = {"is": "Icelandic", "cs": "Czech", "de": "German"}.get(args.lp.split("2")[1], args.lp.split("2")[1])

    with (inp / "docs.jsonl").open("w", encoding="utf-8") as fh:
        for did in doc_ids:
            d = docs[did]
            m = d.get("meta") or {}
            task = {
                "doc_id": did,
                "lang_pair": args.lp,
                "source_lang": d["source_lang"],
                "target_lang": d["target_lang"],
                "source_title": m.get("sourceTitle"),
                "target_title": m.get("targetTitle"),
                "source_url": m.get("sourceURL"),
                "target_url": m.get("targetURL"),
                "n_sections": d["stats"]["n_source_sections"],
                "source_words": d["stats"]["source_words"],
                "target_words": d["stats"]["target_words"],
                "source_text": d["source_text"],
                "target_text": d["target_text"],
            }
            fh.write(json.dumps(task, ensure_ascii=False) + "\n")
    (inp / "INSTRUCTIONS.md").write_text(
        INSTRUCTIONS.format(tgt_name=tgt_name, cats=", ".join(ALLOWED_CATEGORIES)), encoding="utf-8"
    )
    print("input:", inp / "docs.jsonl")
    print("instructions:", inp / "INSTRUCTIONS.md")
    print("output dir:", out)
    print("docs:", ", ".join(f"{x} ({docs[x]['meta']['targetTitle']})" for x in doc_ids))


def _word_diff_stats(a: str, b: str) -> Dict[str, Any]:
    wa, wb = a.split(), b.split()
    sm = difflib.SequenceMatcher(None, wa, wb, autojunk=False)
    changed = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal")
    return {"word_similarity": round(sm.ratio(), 4), "changed_words": changed, "target_words": len(wa), "improved_words": len(wb)}


def cmd_ingest(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir) / "pilot" / args.lp
    inp_dir = data_dir / "improve" / "input"
    out_dir = data_dir / "improve" / "output"
    tasks = [json.loads(l) for l in (inp_dir / "docs.jsonl").open(encoding="utf-8")]
    rows: List[Dict[str, Any]] = []
    for task in tasks:
        did = task["doc_id"]
        f = out_dir / f"{did}.json"
        if not f.exists():
            print(f"[skip] missing output for {did}: {f}")
            continue
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(f"[error] invalid JSON in {f}: {exc}")
            continue
        improved = obj.get("improved_text")
        edits = obj.get("edits") or []
        target = task["target_text"]
        problems: List[str] = []
        if str(obj.get("doc_id")) != str(did):
            problems.append(f"doc_id mismatch: {obj.get('doc_id')}")
        if not isinstance(improved, str) or not improved.strip():
            problems.append("improved_text missing/empty")
            improved = target
        # validate & apply edits sequentially
        work = target
        valid_edits = 0
        for i, e in enumerate(edits):
            o = e.get("original", "")
            n = e.get("improved", "")
            if not o:
                problems.append(f"edit {i}: empty original")
                continue
            if work.count(o) != 1:
                problems.append(f"edit {i}: original occurs {work.count(o)} times in text")
                continue
            work = work.replace(o, n, 1)
            valid_edits += 1
            if e.get("category") not in ALLOWED_CATEGORIES:
                problems.append(f"edit {i}: category not in allowed list: {e.get('category')}")
            if e.get("severity") not in ALLOWED_SEVERITIES:
                problems.append(f"edit {i}: invalid severity: {e.get('severity')}")
        reconstructs = (work == improved)
        if not reconstructs:
            problems.append("applying edits does not reproduce improved_text")
        # section structure check
        same_breaks = target.count("\n\n") == improved.count("\n\n")
        row = {
            "doc_id": did,
            "lang_pair": args.lp,
            "source_lang": task["source_lang"],
            "target_lang": task["target_lang"],
            "source_title": task.get("source_title"),
            "target_title": task.get("target_title"),
            "source_url": task.get("source_url"),
            "target_url": task.get("target_url"),
            "candidate_kind": "agent_improved",
            "tier": "better",
            "candidate_text": improved,
            "default_text": target,
            "edits": edits,
            "validation": {
                "n_edits": len(edits),
                "valid_edits_applied": valid_edits,
                "reconstructs_improved_text": reconstructs,
                "same_paragraph_breaks": same_breaks,
                "word_diff": _word_diff_stats(target, improved),
                "problems": problems,
            },
            "provenance": {
                "improver": "subagent (general agent)",
                "created_utc": cx.utc_now_iso(),
                "label_status": "agent_claimed_improvement",
                "note": "Minimal-edit improvement over the CX human post-edit with MQM-typed edit rationales. "
                        "Claimed, not yet verified by an independent judge or human audit.",
            },
        }
        rows.append(row)
        print(f"{did}: edits={len(edits)} valid={valid_edits} reconstructs={reconstructs} same_breaks={same_breaks} "
              f"word_sim={row['validation']['word_diff']['word_similarity']} changed_words={row['validation']['word_diff']['changed_words']} "
              f"problems={len(problems)}")
        for p in problems[:6]:
            print("    -", p)

    out_path = data_dir / "agent_improved.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", out_path, f"({len(rows)} rows)")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--lp", required=True)
    p.add_argument("--doc-ids", required=True)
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
