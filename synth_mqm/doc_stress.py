"""Document-level stress variants (MetricX-24, xCOMET, DEMETR baseline style), deterministic.

Applied to the clean DEFAULT document; each variant is a whole-document failure mode with an exact
gold MQM label. Error spans are flagged `doc_level=True` (empty span at offset 0) because the whole
document is affected.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

from .scoring import make_error, score_errors

DOC_STRESS_OPS = [
    "doc_empty",
    "doc_gibberish",
    "doc_unrelated",
    "doc_duplicate",
    "doc_shuffle",
    "doc_tail_truncate",
]


def _doc_level_error(
    category: str, subcategory: str, severity: str, perturbation: str, note: str,
    source_inspiration: str, removed_text: Optional[str] = None,
) -> Dict[str, Any]:
    err = make_error(
        category, subcategory, severity, 0, 0, "",
        perturbation=perturbation, removed_text=removed_text, note=note,
        source_inspiration=source_inspiration,
    )
    err["doc_level"] = True
    return err


def _vocab_from_texts(texts: List[str], limit: int = 60000) -> List[str]:
    vocab = set()
    for t in texts:
        for w in t.split():
            w2 = w.strip(".,;:!?()[]{}\"'«»„“”…—–-")
            if len(w2) >= 2 and any(c.isalpha() for c in w2):
                vocab.add(w2)
                if len(vocab) >= limit:
                    return sorted(vocab)
    return sorted(vocab)


def make_doc_stress_variants(
    target_text: str,
    rng: random.Random,
    *,
    vocab: List[str],
    unrelated_candidates: List[Tuple[str, str]],  # (doc_id, target_text) of similar-length other docs
) -> List[Dict[str, Any]]:
    """Return list of {"op", "text", "error"} for all applicable doc-level variants."""
    out: List[Dict[str, Any]] = []
    words = target_text.split()
    n_words = len(words)

    # 1) empty
    out.append({
        "op": "doc_empty", "text": "",
        "error": _doc_level_error(
            "accuracy", "non-translation", "critical", "doc_empty",
            "whole document replaced by an empty string",
            "MetricX-24 empty translation (label 25); DEMETR #32 empty baseline",
        ),
    })

    # 2) gibberish: random target-language words, same word count
    if vocab and n_words > 0:
        gib = " ".join(rng.choices(vocab, k=n_words))
        out.append({
            "op": "doc_gibberish", "text": gib,
            "error": _doc_level_error(
                "accuracy", "non-translation", "critical", "doc_gibberish",
                f"whole document replaced by {n_words} random target-language words (gibberish)",
                "MetricX-24 gibberish (target-language vocabulary words, same length; label 25)",
            ),
        })

    # 3) fluent but unrelated: another document of similar length
    if unrelated_candidates:
        other_id, other_text = rng.choice(unrelated_candidates)
        out.append({
            "op": "doc_unrelated", "text": other_text,
            "error": _doc_level_error(
                "accuracy", "non-translation", "critical", "doc_unrelated",
                f"whole document replaced by an unrelated document of similar length (donor doc_id {other_id})",
                "MetricX-24 fluent-but-unrelated translation (label 25); xCOMET detached hallucination",
                removed_text=f"[original document of {n_words} words replaced by unrelated document of {len(other_text.split())} words]",
            ),
        })

    # 4) duplication of the whole document (MetricX: duplicated with a space in between)
    if n_words > 0:
        out.append({
            "op": "doc_duplicate", "text": target_text + " " + target_text,
            "error": _doc_level_error(
                "accuracy", "addition", "critical", "doc_duplicate",
                "whole document duplicated (original followed by a space and an identical copy)",
                "MetricX-24 duplication failure mode (Table 1 label 25)",
            ),
        })

    # 5) shuffled words (DEMETR #34 baseline / unintelligible)
    if n_words > 3:
        sh = words[:]
        rng.shuffle(sh)
        # guard against a no-op shuffle (rare but possible with many repeated tokens)
        if sh != words:
            out.append({
                "op": "doc_shuffle", "text": " ".join(sh),
                "error": _doc_level_error(
                    "accuracy", "non-translation", "critical", "doc_shuffle",
                    "words of the whole document randomly shuffled",
                    "DEMETR #34 shuffled-words baseline; MetricX/Robustness shuffled failure (label 25)",
                ),
            })

    # 6) undertranslation: drop trailing paragraph(s) totalling >= ~20% of the document
    paras = [p for p in target_text.split("\n\n") if p.strip()]
    if len(paras) >= 3:
        total = sum(len(p.split()) for p in paras)
        kept = paras[:]
        removed = 0
        while len(kept) > 2 and removed < 0.20 * total:
            popped = kept.pop()
            removed += len(popped.split())
        frac = removed / total if total else 0.0
        if 0.15 <= frac <= 0.75:
            dropped_paras = len(paras) - len(kept)
            out.append({
                "op": "doc_tail_truncate", "text": "\n\n".join(kept),
                "error": _doc_level_error(
                    "accuracy", "omission", "major", "doc_tail_truncate",
                    f"last {dropped_paras} paragraph(s) omitted ({removed} words, {frac:.0%} of the document)",
                    "MetricX-24 undertranslation failure mode (trailing content removed; labels 5-25; mapped major=5)",
                    removed_text=f"[{dropped_paras} trailing paragraphs, {removed} words, {frac:.0%} of document]",
                ),
            })
    return out


def make_doc_stress_rows(lp: str, docs: List[Dict[str, Any]], seed: int = 13) -> List[Dict[str, Any]]:
    """Build flat candidate rows (same shape as pilot_candidates.jsonl) for all pilot docs."""
    rows: List[Dict[str, Any]] = []
    by_id = {d["doc_id"]: d for d in docs}
    vocab_by_doc: Dict[str, List[str]] = {}
    for d in docs:
        other_texts = [x["target_text"] for x in docs if x["doc_id"] != d["doc_id"]]
        vocab_by_doc[d["doc_id"]] = _vocab_from_texts(other_texts)
    for d in docs:
        did = d["doc_id"]
        target_text = d["target_text"]
        meta = d.get("meta") or {}
        n_words = max(1, len(target_text.split()))
        unrelated = []
        for other in docs:
            if other["doc_id"] == did:
                continue
            ow = len(other["target_text"].split())
            if 0.5 <= ow / n_words <= 2.0:
                unrelated.append((other["doc_id"], other["target_text"]))
        rng = random.Random(f"{seed}:{did}:doc_stress")
        variants = make_doc_stress_variants(
            target_text, rng, vocab=vocab_by_doc[did], unrelated_candidates=unrelated
        )
        for v in variants:
            new_text = v["text"]
            err = v["error"]
            words_scored = max(1, len(new_text.split())) if new_text.strip() else 1
            scores = score_errors([err], words_scored)
            rows.append({
                "record_id": f"{lp}-{did}-{v['op']}",
                "doc_id": did,
                "lang_pair": lp,
                "source_lang": d["source_lang"],
                "target_lang": d["target_lang"],
                "source_title": meta.get("sourceTitle"),
                "target_title": meta.get("targetTitle"),
                "source_url": meta.get("sourceURL"),
                "target_url": meta.get("targetURL"),
                "published_date": meta.get("publishedDate"),
                "doc_stats": d["stats"],
                "candidate_kind": "doc_stress",
                "perturbation": v["op"],
                "candidate_text": new_text,
                "annotations": {
                    "label_status": "gold_by_construction",
                    "errors": [err],
                    "scores": scores,
                },
            })
    return rows
