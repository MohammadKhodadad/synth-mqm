"""BETTER tier: LLM minimal-edit improvement of the human post-edited translation (DEFAULT).

Shared prompt/schema/validation helpers used by the dataset pipeline (and compatible with the
earlier subagent-based `scripts/agent_improve.py` workflow).
"""

from __future__ import annotations

import difflib
from typing import Any

ALLOWED_CATEGORIES: list[str] = [
    "accuracy/mistranslation", "accuracy/omission", "accuracy/addition", "accuracy/untranslated",
    "fluency/grammar", "fluency/punctuation", "fluency/spelling", "fluency/register",
    "fluency/inconsistency", "terminology/inappropriate for context", "terminology/inconsistent use",
    "style/awkward",
]
ALLOWED_SEVERITIES: list[str] = ["minor", "major", "critical"]

IMPROVE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "doc_id": {"type": "string"},
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "original": {"type": "string"},
                    "improved": {"type": "string"},
                    "category": {"type": "string", "enum": ALLOWED_CATEGORIES},
                    "severity": {"type": "string", "enum": ALLOWED_SEVERITIES},
                    "reason": {"type": "string"},
                },
                "required": ["original", "improved", "category", "severity", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["doc_id", "edits"],
    "additionalProperties": False,
}


def _lang_name(code: str) -> str:
    return {"en": "English", "fr": "French", "de": "German", "pt": "Portuguese", "es": "Spanish",
            "zh": "Chinese", "ja": "Japanese", "ru": "Russian", "is": "Icelandic", "cs": "Czech",
            "da": "Danish", "sv": "Swedish", "nb": "Norwegian", "fi": "Finnish"}.get(code, code)


def build_improve_system_prompt(src_lang: str, tgt_lang: str) -> str:
    return (
        f"You are an expert {_lang_name(src_lang)}->{_lang_name(tgt_lang)} translation post-editor. "
        "You compare a published human post-edited translation (TARGET) against its source article (SOURCE) and "
        "propose a conservative, minimal-edit improvement as a list of small in-place substring edits. "
        "You never rewrite the document: the improved text is produced mechanically by applying your edits to "
        "TARGET. Reply with a single JSON object only."
    )


def build_improve_user_prompt(doc: dict[str, Any]) -> str:
    target = doc["target_text"]
    source = doc["source_text"]
    src_lang = doc.get("source_lang", "en")
    tgt_lang = doc.get("target_lang", "")
    return f"""Improve the TARGET translation below by listing only genuine, remaining translation problems relative to the SOURCE article, as small in-place edits to TARGET.

Rules:
- Each edit is {{"original": "...", "improved": "...", "category": "...", "severity": "...", "reason": "..."}}.
- "original" must be copied VERBATIM from TARGET (exact characters, punctuation and spacing) and must occur EXACTLY ONCE in TARGET. Keep it short (a phrase, at most one sentence) and make sure edits do not overlap.
- Only list real changes. Never emit an edit where original == improved (no "keep unchanged" entries).
- Do NOT add new information and do NOT remove correct content. Keep names, numbers and correct punctuation as in SOURCE/TARGET.
- Ignore infobox-like or template remnants unless they contain an obvious translation error.
- Do NOT change headings or paragraph structure; edits replace substrings in place, so the number of blank lines ("\\n\\n") must stay identical.
- Be conservative: minimal edits only, prefer 0-15 high-confidence edits. If a passage is acceptable, keep it verbatim. If nothing is clearly wrong, return edits: [].
- category must be one of: {", ".join(ALLOWED_CATEGORIES)}.
- severity: minor = does not impede understanding; major = meaning changed/lost or clearly disruptive; critical = incomprehensible.
- reason: short justification grounded in SOURCE vs TARGET.

doc_id: {doc["doc_id"]}
Source article title: {(doc.get("meta") or {}).get("sourceTitle")}
Target article title: {(doc.get("meta") or {}).get("targetTitle")}
Source language: {src_lang}
Target language: {tgt_lang}

=== SOURCE ({src_lang}) ===
{source}

=== TARGET ({tgt_lang}) ===
{target}

Return JSON: {{"doc_id": "{doc["doc_id"]}", "edits": [{{"original": "...", "improved": "...", "category": "...", "severity": "...", "reason": "..."}}]}}
"""


def _word_diff_stats(a: str, b: str) -> dict[str, Any]:
    wa, wb = a.split(), b.split()
    sm = difflib.SequenceMatcher(None, wa, wb, autojunk=False)
    changed = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal")
    return {"word_similarity": round(sm.ratio(), 4), "changed_words": changed,
            "target_words": len(wa), "improved_words": len(wb)}


NO_OP_BETTER_REASON = "no_op_better_rejected"
NO_OP_BETTER_PROBLEM = (
    "no_effective_edits: no_op_better_rejected — improvement made no effective edits "
    "(edits empty/all-no-op or improved_text equals TARGET)"
)


def is_eligible_better_row(row: dict[str, Any], *, human_text: str | None = None) -> bool:
    """Whether a BETTER row is eligible as a positive/source/negative base.

    Legacy datasets without ``no_op_better`` remain readable; zero-edit/no-op rows are ineligible
    when flagged ``no_op_better=True``, have empty/absent/ineffective edits (if present), have
    validation n_edits/valid_edits_applied == 0, or candidate_text equals default/base/human text.
    """
    if not isinstance(row, dict):
        return False
    kind = row.get("candidate_kind")
    if kind is not None and kind not in ("better", "agent_improved"):
        return False
    marker = row.get("no_op_better")
    if marker is True:
        return False
    if marker is not None and not isinstance(marker, bool):
        return False
    if "edits" in row:
        edits = row.get("edits")
        if not isinstance(edits, list) or not edits:
            return False
        effective = False
        for edit in edits:
            if not isinstance(edit, dict):
                continue
            orig, new = edit.get("original"), edit.get("improved")
            if isinstance(orig, str) and isinstance(new, str) and orig != new:
                effective = True
                break
        if not effective:
            return False
    val = row.get("validation")
    if isinstance(val, dict):
        if val.get("no_op_better") is True:
            return False
        for key in ("n_edits", "valid_edits_applied"):
            if key in val and (
                not isinstance(val.get(key), int) or isinstance(val.get(key), bool) or val.get(key) <= 0
            ):
                return False
    cand = row.get("candidate_text")
    if not isinstance(cand, str) or not cand:
        return False
    for key in ("default_text", "base_text"):
        ref = row.get(key)
        if isinstance(ref, str) and cand == ref:
            return False
    if isinstance(human_text, str) and cand == human_text:
        return False
    return True


def validate_improve_payload(
    payload: dict[str, Any],
    target_text: str,
    expected_doc_id: str,
    *,
    exclude_noop_better: bool = True,
) -> tuple[bool, Any, dict[str, Any]]:
    """Validate an improvement JSON payload against TARGET. Returns (ok, problems, info).

    Accepts the edit-only contract `{doc_id, edits}` (improved_text is reconstructed mechanically by
    applying the edits to TARGET) and the legacy contract with an explicit `improved_text` (which must
    then equal the reconstructed text). No-op edits (`original == improved`) are ignored for the
    effective edit count; a payload with zero effective edits / improved_text == TARGET is rejected
    (`no_effective_edits` / `no_op_better_rejected`) unless `exclude_noop_better` is False. Unknown/
    non-unique originals, bad category/severity/reason, paragraph-structure changes and rewrites
    (char similarity < 0.75) are validation problems.
    """
    problems: list[str] = []
    if not isinstance(payload, dict):
        return False, ["payload is not a JSON object"], {}
    if str(payload.get("doc_id")) != str(expected_doc_id):
        problems.append(f"doc_id mismatch: {payload.get('doc_id')!r} != {expected_doc_id!r}")
    raw_improved = payload.get("improved_text")
    if raw_improved is not None and not isinstance(raw_improved, str):
        problems.append("improved_text must be a string when provided")
        raw_improved = None
    edits = payload.get("edits")
    if not isinstance(edits, list):
        problems.append("edits must be a list")
        edits = []
    work = target_text
    valid_edits: list[dict[str, Any]] = []
    ignored_noop = 0
    for i, e in enumerate(edits):
        if not isinstance(e, dict):
            problems.append(f"edit {i}: not an object")
            continue
        o = e.get("original", "")
        n = e.get("improved", "")
        if not isinstance(o, str) or not o:
            problems.append(f"edit {i}: empty original")
            continue
        if not isinstance(n, str):
            problems.append(f"edit {i}: improved must be a string")
            continue
        cat_ok = e.get("category") in ALLOWED_CATEGORIES
        sev_ok = e.get("severity") in ALLOWED_SEVERITIES
        reason_ok = isinstance(e.get("reason"), str) and bool(e.get("reason").strip())
        if not cat_ok:
            problems.append(f"edit {i}: category not in allowed list: {e.get('category')!r}")
        if not sev_ok:
            problems.append(f"edit {i}: invalid severity: {e.get('severity')!r}")
        if not reason_ok:
            problems.append(f"edit {i}: missing reason")
        if o == n:
            # harmless "keep unchanged" entry from the model: ignored only when its metadata is valid
            if cat_ok and sev_ok and reason_ok:
                ignored_noop += 1
            continue
        if not (cat_ok and sev_ok and reason_ok):
            continue
        occurrences = work.count(o)
        if occurrences != 1:
            problems.append(f"edit {i}: original must occur exactly once in the current text (found {occurrences}): {o[:80]!r}")
            continue
        work = work.replace(o, n, 1)
        valid_edits.append({"original": o, "improved": n, "category": e["category"],
                            "severity": e["severity"], "reason": e["reason"]})
    if raw_improved is not None:
        if not raw_improved.strip():
            problems.append("improved_text is empty")
        elif work != raw_improved:
            problems.append("applying edits does not reproduce improved_text")
        final_text = raw_improved
    else:
        final_text = work
    # paragraph structure must be preserved (TARGET has X blank-line breaks)
    same_breaks = target_text.count("\n\n") == final_text.count("\n\n")
    if not same_breaks:
        problems.append(
            f"paragraph structure changed: target has {target_text.count(chr(10) + chr(10))} blank-line breaks, "
            f"improved has {final_text.count(chr(10) + chr(10))}"
        )
    char_sim = difflib.SequenceMatcher(None, target_text, work, autojunk=False).ratio()
    if char_sim < 0.75:
        problems.append(f"improved_text similarity too low ({char_sim:.2f} < 0.75) — looks like a rewrite, not a minimal-edit improvement")
    no_effective_edits = (len(valid_edits) == 0) or (final_text == target_text)
    if exclude_noop_better and no_effective_edits:
        problems.append(NO_OP_BETTER_PROBLEM)
    wd = _word_diff_stats(target_text, work)
    info = {
        "n_edits": len(valid_edits),
        "ignored_noop_edits": ignored_noop,
        "edits": valid_edits,
        "improved_text": work,
        "valid_edits_applied": len(valid_edits),
        "reconstructs_improved_text": (work == raw_improved) if raw_improved is not None else True,
        "same_paragraph_breaks": same_breaks,
        "char_similarity": round(char_sim, 4),
        "word_diff": wd,
        "no_effective_edits": bool(no_effective_edits),
        "no_op_better": bool(no_effective_edits),
        "rejection_reason": (NO_OP_BETTER_REASON if (exclude_noop_better and no_effective_edits) else None),
        "exclude_noop_better": bool(exclude_noop_better),
        "problems": problems,
    }
    return (len(problems) == 0), problems, info


def build_improved_row(
    lp: str,
    doc: dict[str, Any],
    payload: dict[str, Any],
    info: dict[str, Any],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Build the flat candidate row for the BETTER tier from a validated payload."""
    meta = doc.get("meta") or {}
    validation = {
        "n_edits": info["n_edits"],
        "ignored_noop_edits": info.get("ignored_noop_edits", 0),
        "valid_edits_applied": info["valid_edits_applied"],
        "reconstructs_improved_text": info["reconstructs_improved_text"],
        "same_paragraph_breaks": info["same_paragraph_breaks"],
        "char_similarity": info.get("char_similarity"),
        "word_diff": info["word_diff"],
        "problems": list(info.get("problems") or []),
    }
    no_op_better = bool(
        info.get("no_op_better")
        or info.get("no_effective_edits")
        or validation["n_edits"] == 0
        or payload.get("improved_text") == doc["target_text"]
    )
    prov = {
        "improver": provenance.get("provider", "openai"),
        "model": provenance.get("model"),
        "request_id": provenance.get("request_id"),
        "cached": provenance.get("cached", False),
        "label_status": "agent_claimed_improvement",
        "note": "Minimal-edit improvement over the CX human post-edit with MQM-typed edit rationales. "
                "Claimed, not yet verified by an independent judge or human audit.",
    }
    return {
        "record_id": f"{lp}-{doc['doc_id']}-better",
        "doc_id": doc["doc_id"],
        "lang_pair": lp,
        "source_lang": doc["source_lang"],
        "target_lang": doc["target_lang"],
        "source_title": meta.get("sourceTitle"),
        "target_title": meta.get("targetTitle"),
        "source_url": meta.get("sourceURL"),
        "target_url": meta.get("targetURL"),
        "published_date": meta.get("publishedDate"),
        "doc_stats": doc["stats"],
        "candidate_kind": "agent_improved",
        "tier": "better",
        "perturbation": None,
        "candidate_text": payload["improved_text"],
        "default_text": doc["target_text"],
        "edits": payload.get("edits") or [],
        "no_op_better": no_op_better,
        "validation": validation,
        "provenance": prov,
        "annotations": {
            "label_status": "agent_claimed_improvement",
            "errors": [],
            "scores": None,
            "note": "BETTER tier: claimed minimal-edit improvement over DEFAULT; edits carry rationales, pending independent audit.",
        },
    }
