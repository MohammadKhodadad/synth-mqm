"""Read-only P1-4 audit of an existing triplet dataset (never writes artifacts).

Reports: artifact hashes vs manifest.files; existing deterministic error counts and how many
fail the strict text policy content checks (CJK units, parentheticals, citation/title sentences,
unrelated_insert pool, fragments); affected v2 audit examples; and a dry-run strict eligibility /
sentence-pool summary over all documents.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synth_mqm.perturb import (  # noqa: E402
    _PAREN_SCAN_RE,
    _parenthetical_deletion_candidate,
    has_balanced_quotes,
    has_cjk,
    is_junk_sentence,
    is_strict_parenthetical,
    is_strict_prose_sentence,
    prose_sentences,
    split_sentences,
    word_count,
)

_RESIDUE_RE = re.compile(
    r",\s*[.!?;:,]|[,;:]\s*[,.]|[ \t]{2,}|\(\s*\)|\[\s*\]|[ \t][.,;:!?]", re.MULTILINE
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parenthetical_class(inner: str, doc_cjk: bool) -> str:
    if not inner:
        return "empty"
    if doc_cjk and not has_cjk(inner):
        return "latin_gloss_or_name_in_cjk_doc"
    if re.search(r"\d", inner):
        return "year_date_range_or_number"
    if not is_strict_parenthetical(inner, doc_has_cjk=doc_cjk):
        return "non_substantive_or_citation_or_gloss"
    return "ok"


def _classify_unrelated(span: str) -> str:
    low = span.lower()
    if is_strict_prose_sentence(span, min_words=4):
        return "ok"
    if any(m in low for m in ("原始内容", "原始內容", "存档", "存檔", "archived", "wayback", "retrieved")):
        return "archive_footer_or_retrieval"
    if "http://" in low or "https://" in low or "www." in low or "doi" in low or "isbn" in low:
        return "url_doi_isbn"
    if not has_balanced_quotes(span):
        return "unbalanced_quote_fragment"
    if is_junk_sentence(span):
        return "citation_reference_or_book_title"
    if word_count(span) < 4:
        return "short_fragment"
    return "other_non_strict"


def _sentence_class(text: str, min_words: int) -> str:
    if is_strict_prose_sentence(text, min_words=min_words):
        return "ok"
    if not has_balanced_quotes(text):
        return "unbalanced_quote_fragment"
    if is_junk_sentence(text):
        return "citation_reference_or_book_title"
    if word_count(text) < min_words:
        return "short_fragment"
    return "other_non_strict"


def _error_strict_classes(row: dict[str, Any], err: dict[str, Any]) -> list[str]:
    op = err.get("perturbation")
    note = str(err.get("note") or "")
    base = str(row.get("base_text") or "")
    cand = str(row.get("candidate_text") or "")
    out: list[str] = []
    if op == "word_drop":
        rem = err.get("removed_text")
        if not isinstance(rem, str) or not rem:
            out.append("word_drop_missing")
        else:
            if has_cjk(rem):
                out.append("word_drop_cjk_phrase")
            if any(ch.isspace() for ch in rem) or not rem.isalpha():
                out.append("word_drop_not_single_word")
        if note != "single content word deleted":
            out.append("word_drop_note")
    elif op == "char_typo":
        orig = str(err.get("original_span_text") or "")
        span = str(err.get("span_text") or "")
        if has_cjk(orig) or has_cjk(span):
            out.append("char_typo_cjk_text")
        deletion_ok = len(span) == len(orig) - 1 and any(
            span == orig[:i] + orig[i + 1:] for i in range(len(orig))
        )
        transpose_ok = len(span) == len(orig) and any(
            span == orig[:i] + orig[i + 1] + orig[i] + orig[i + 2:] for i in range(len(orig) - 1)
        )
        if len(orig) < 6 or not orig.isalpha() or not span.isalpha() or not (deletion_ok or transpose_ok):
            out.append("char_typo_not_single_in_word_edit")
        expected_note = (
            "single-character deletion inside a word (misspelling)" if deletion_ok
            else "single-character transposition inside a word (misspelling)"
        )
        if note != expected_note:
            out.append("char_typo_note")
    elif op == "parenthetical_delete":
        rem = str(err.get("removed_text") or "")
        if not (rem.startswith("(") and rem.endswith(")")):
            out.append("parenthetical_not_parenthetical")
        else:
            inner = rem[1:-1]
            cls = _parenthetical_class(inner, has_cjk(_target_sentence(row, err)))
            if cls != "ok":
                out.append(f"parenthetical_{cls}")
        if note != "parenthetical phrase omitted":
            out.append("parenthetical_note")
        s = err.get("span_start")
        if isinstance(s, int) and not isinstance(s, bool) and 0 <= s <= len(cand):
            if _RESIDUE_RE.search(cand[max(0, s - 3):min(len(cand), s + 3)]):
                out.append("parenthetical_residue")
    elif op == "unrelated_insert":
        span = str(err.get("span_text") or "")
        cls = _classify_unrelated(span)
        if cls != "ok":
            out.append(f"unrelated_{cls}")
        if note != "unrelated sentence from another document inserted (detached hallucination)":
            out.append("unrelated_note")
    elif op in ("sentence_delete", "sentence_duplicate"):
        txt = str(err.get("removed_text") if op == "sentence_delete" else err.get("span_text")).strip()
        cls = _sentence_class(txt, 8)
        if cls != "ok":
            out.append(f"{op}_{cls}")
        expected_note = "whole sentence omitted" if op == "sentence_delete" else "sentence duplicated"
        if note != expected_note:
            out.append(f"{op}_note")
        if has_balanced_quotes(base) and not has_balanced_quotes(cand):
            out.append(f"{op}_candidate_unbalanced_quotes")
    elif op == "sentence_truncate":
        orig = str(err.get("original_span_text") or "").strip()
        cls = _sentence_class(orig, 14)
        if cls != "ok":
            out.append(f"sentence_truncate_{cls}")
        if not note.startswith("final clause removed at a punctuation boundary"):
            out.append("sentence_truncate_note")
        s = err.get("span_start")
        if isinstance(s, int) and not isinstance(s, bool):
            for sent in split_sentences(cand):
                if sent.start <= s <= sent.end:
                    if not is_strict_prose_sentence(sent.text, min_words=4):
                        out.append("sentence_truncate_candidate_fragment")
                    break
    return out


def _target_sentence(row: dict[str, Any], err: dict[str, Any]) -> str:
    """Best-effort target sentence for citation/bibliography target audit counts."""
    base = str(row.get("base_text") or "")
    try:
        s = int(err.get("span_start", 0))
    except (TypeError, ValueError):
        s = 0
    for sent in split_sentences(base):
        if sent.start <= s <= sent.end:
            return sent.text
    return ""


def run_audit(dataset_dir: Path) -> dict[str, Any]:
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    files = manifest.get("files") or {}
    hashes: dict[str, Any] = {}
    all_match = True
    for fname in ("documents.jsonl", "candidates.jsonl", "triplets.jsonl"):
        p = dataset_dir / fname
        got = _sha256(p)
        exp = (files.get(fname) or {}).get("sha256")
        hashes[fname] = {"sha256": got, "manifest_sha256": exp, "match": got == exp}
        all_match = all_match and got == exp
    hashes["manifest.json"] = {"sha256": _sha256(dataset_dir / "manifest.json")}

    docs = _read_jsonl(dataset_dir / "documents.jsonl")
    rows = _read_jsonl(dataset_dir / "candidates.jsonl")

    op_total: Counter[str] = Counter()
    op_fail: Counter[str] = Counter()
    fail_classes: Counter[str] = Counter()
    fail_classes_by_op: dict[str, Counter[str]] = defaultdict(Counter)
    fail_rows: set[str] = set()
    affected_rows: set[str] = set()
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    target_junk_by_op: Counter[str] = Counter()
    target_total_by_op: Counter[str] = Counter()
    all_ops = sorted({str(e.get("perturbation")) for r in rows for e in (r.get("annotations") or {}).get("errors") or []})
    deterministic_rows = 0
    deterministic_with_marker = 0
    for r in rows:
        if r.get("candidate_kind") != "perturbed":
            continue
        deterministic_rows += 1
        prov = r.get("provenance") or {}
        if isinstance(prov, dict) and prov.get("text_policy") == "strict_v1":
            deterministic_with_marker += 1
        for e in (r.get("annotations") or {}).get("errors") or []:
            if not isinstance(e, dict):
                continue
            op = str(e.get("perturbation"))
            op_total[op] += 1
            target_total_by_op[op] += 1
            tgt = _target_sentence(r, e)
            if tgt and (is_junk_sentence(tgt)):
                target_junk_by_op[op] += 1
            classes = _error_strict_classes(r, e)
            if classes:
                op_fail[op] += 1
                fail_rows.add(str(r.get("record_id")))
                affected_rows.add(str(r.get("record_id")))
                for cls in classes:
                    fail_classes[cls] += 1
                    fail_classes_by_op[op][cls] += 1
                for cls in classes:
                    if len(examples[cls]) < 3:
                        examples[cls].append({
                            "record_id": r.get("record_id"), "lang": r.get("lang"), "op": op,
                            "removed_or_span": str(e.get("removed_text") or e.get("span_text") or e.get("original_span_text") or "")[:160],
                        })
    # Review-style counts: total affected errors and how many rows fail strict content checks.
    total_errors = sum(op_total.values())
    content_fail_errors = sum(op_fail.values())
    # 40-doc strict eligibility / sentence-pool dry run.
    by_lang: dict[str, dict[str, Any]] = {}
    doc_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    paren_strict = 0
    paren_accepted = 0
    paren_rejected = 0
    paren_reject_examples: list[dict[str, Any]] = []
    for d in docs:
        lg = str(d.get("lang"))
        text = str(d.get("text") or "")
        eligible = prose_sentences(text, min_words=8)
        pool_sents = [
            s.text for s in eligible
            if 8 <= word_count(s.text) <= 30 and s.text.rstrip()[-1:] in ".!?…。！？"
        ]
        for sent in eligible:
            sc = has_cjk(sent.text)
            for m in _PAREN_SCAN_RE.finditer(sent.text):
                inner = m.group(1)
                if not is_strict_parenthetical(inner, doc_has_cjk=sc):
                    continue
                paren_strict += 1
                ms = sent.start + m.start()
                me = sent.start + m.end()
                if _parenthetical_deletion_candidate(text, ms, me) is None:
                    paren_rejected += 1
                    if len(paren_reject_examples) < 5:
                        paren_reject_examples.append({
                            "doc_id": d.get("doc_id"), "parenthetical": inner[:120],
                            "context": text[max(0, ms - 30):min(len(text), me + 30)],
                        })
                else:
                    paren_accepted += 1
        pool_unique = list(dict.fromkeys(pool_sents))
        skip = Counter()
        for s in split_sentences(text):
            if "\n" in s.text:
                skip["newline"] += 1
            elif word_count(s.text) < 8:
                skip["too_short"] += 1
            elif s.text[-1] not in ".!?…。！？" and s.text[-1] not in "\"'»”’)]」』】）》〉":
                skip["no_terminal"] += 1
            elif not is_strict_prose_sentence(s.text, min_words=8):
                if not has_balanced_quotes(s.text):
                    skip["quote_fragment_or_unbalanced"] += 1
                elif is_junk_sentence(s.text):
                    skip["citation_junk_or_fragment"] += 1
                else:
                    skip["other_non_strict"] += 1
        doc_groups[lg].append({
            "doc_id": d.get("doc_id"), "eligible": len(eligible), "pool": len(pool_sents),
            "pool_unique": len(pool_unique), "eligible_examples": [s.text[:140] for s in eligible[:3]],
            "pool_examples": pool_unique[:3], "skip": dict(skip),
        })
    for lg, ds in doc_groups.items():
        elig = [x["eligible"] for x in ds]
        pools = [x["pool"] for x in ds]
        uniq = sorted({s for x in ds for s in x["pool_examples"]})
        skip_sum: Counter[str] = Counter()
        for x in ds:
            skip_sum.update(x["skip"])
        by_lang[lg] = {
            "docs": len(ds), "docs_with_eligible": sum(1 for v in elig if v > 0),
            "eligible_total": sum(elig),
            "eligible_min_median_max": [min(elig), statistics.median(elig), max(elig)],
            "pool_total": sum(pools), "pool_min_median_max": [min(pools), statistics.median(pools), max(pools)],
            "pool_unique_examples": uniq[:5], "skip_counts": dict(skip_sum.most_common()),
            "examples": [x["eligible_examples"][:2] for x in ds if x["eligible_examples"]][:2],
        }
    return {
        "dataset": str(dataset_dir),
        "hashes": hashes, "hashes_all_match_manifest": all_match,
        "rows_total": len(rows),
        "deterministic_rows": deterministic_rows,
        "deterministic_with_text_policy_marker": deterministic_with_marker,
        "errors_total": total_errors,
        "affected_ops": all_ops,
        "op_total": dict(sorted(op_total.items())),
        "op_fail": dict(sorted(op_fail.items())),
        "content_fail_errors": content_fail_errors,
        "content_fail_rows": len(fail_rows),
        "fail_classes": dict(fail_classes.most_common()),
        "fail_classes_by_op": {k: dict(v.most_common()) for k, v in sorted(fail_classes_by_op.items())},
        "examples": dict(examples),
        "target_junk_by_op": dict(sorted(target_junk_by_op.items())),
        "target_total_by_op": dict(sorted(target_total_by_op.items())),
        "dry_run_by_lang": by_lang,
        "parenthetical_dry_run": {
            "strict_candidates": paren_strict,
            "accepted_clean": paren_accepted,
            "rejected_local_residue_or_stray_comma": paren_rejected,
            "examples_rejected": paren_reject_examples,
        },
    }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default=str(REPO_ROOT / "data/datasets/triplets-8lang-5docs-v2"))
    args = ap.parse_args()
    res = run_audit(Path(args.dataset))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
