"""BETTER tier: LLM minimal-edit improvement of the human post-edited translation (DEFAULT).

Shared prompt/schema/validation helpers used by the dataset pipeline (and compatible with the
earlier subagent-based `scripts/agent_improve.py` workflow).
"""

from __future__ import annotations

import difflib
from typing import Any

from . import cx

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
        "improved_text": {"type": "string"},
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
    "required": ["doc_id", "improved_text", "edits"],
    "additionalProperties": False,
}


def _lang_name(code: str) -> str:
    return {"en": "English", "is": "Icelandic", "cs": "Czech", "de": "German", "da": "Danish",
            "sv": "Swedish", "nb": "Norwegian", "fi": "Finnish"}.get(code, code)


def build_improve_system_prompt(src_lang: str, tgt_lang: str) -> str:
    return (
        f"You are an expert {_lang_name(src_lang)}->{_lang_name(tgt_lang)} translation post-editor. "
        "You compare a published human post-edited translation against its source article and propose a "
        "conservative, minimal-edit improvement. Reply with a single JSON object only."
    )


def build_improve_user_prompt(doc: dict[str, Any]) -> str:
    target = doc["target_text"]
    source = doc["source_text"]
    src_lang = doc.get("source_lang", "en")
    tgt_lang = doc.get("target_lang", "")
    return f"""Improve the TARGET translation below by fixing only genuine, remaining translation problems relative to the SOURCE article.

Rules:
- Minimal edits only: change text only where TARGET clearly deviates from SOURCE (mistranslation, omission of source content, added content not in SOURCE, untranslated text, wrong name/number/term, broken grammar) or is clearly awkward/unnatural enough to be a style/fluency issue. If a passage is acceptable, keep it verbatim.
- Do not add new information and do not remove correct content. Keep names, numbers and correct punctuation as in SOURCE/TARGET.
- Ignore infobox-like or template remnants unless they contain an obvious translation error.
- Keep the paragraph/section structure identical to TARGET: the number of blank-line breaks ("\\n\\n") must be the same.
- Each edit's "original" must be an EXACT substring of TARGET that occurs exactly ONCE; "improved" is its replacement. Edit spans should be small (a phrase or one sentence at most) and must not overlap.
- improved_text must equal TARGET after applying all edits in order. Write the FULL improved translation without truncation.
- Be conservative and defensible: prefer 0-15 high-confidence edits. If nothing is clearly wrong, return edits: [] and improved_text == TARGET.
- category must be one of: {", ".join(ALLOWED_CATEGORIES)}.
- severity: minor = does not impede understanding; major = meaning changed/lost or clearly disruptive; critical = incomprehensible.

doc_id: {doc["doc_id"]}
Source article title: {(doc.get("meta") or {}).get("sourceTitle")}
Target article title: {(doc.get("meta") or {}).get("targetTitle")}
Source language: {src_lang}
Target language: {tgt_lang}

=== SOURCE ({src_lang}) ===
{source}

=== TARGET ({tgt_lang}) ===
{target}

Return JSON: {{"doc_id": "{doc["doc_id"]}", "improved_text": "...", "edits": [{{"original": "...", "improved": "...", "category": "...", "severity": "...", "reason": "..."}}]}}
"""


def _word_diff_stats(a: str, b: str) -> dict[str, Any]:
    wa, wb = a.split(), b.split()
    sm = difflib.SequenceMatcher(None, wa, wb, autojunk=False)
    changed = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal")
    return {"word_similarity": round(sm.ratio(), 4), "changed_words": changed,
            "target_words": len(wa), "improved_words": len(wb)}


def validate_improve_payload(payload: dict[str, Any], target_text: str, expected_doc_id: str) -> tuple[bool, Any, dict[str, Any]]:
    """Validate an improvement JSON payload against TARGET. Returns (ok, problems, info)."""
    problems: list[str] = []
    if not isinstance(payload, dict):
        return False, ["payload is not a JSON object"], {}
    if str(payload.get("doc_id")) != str(expected_doc_id):
        problems.append(f"doc_id mismatch: {payload.get('doc_id')!r} != {expected_doc_id!r}")
    improved = payload.get("improved_text")
    edits = payload.get("edits")
    if not isinstance(improved, str) or not improved.strip():
        problems.append("improved_text missing/empty")
        improved = target_text
    if not isinstance(edits, list):
        problems.append("edits must be a list")
        edits = []
    work = target_text
    valid_edits = 0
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
        if o == n:
            problems.append(f"edit {i}: original and improved are identical (no-op)")
            continue
        if work.count(o) != 1:
            problems.append(f"edit {i}: original occurs {work.count(o)} times in the text")
            continue
        work = work.replace(o, n, 1)
        valid_edits += 1
        if e.get("category") not in ALLOWED_CATEGORIES:
            problems.append(f"edit {i}: category not in allowed list: {e.get('category')!r}")
        if e.get("severity") not in ALLOWED_SEVERITIES:
            problems.append(f"edit {i}: invalid severity: {e.get('severity')!r}")
        if not isinstance(e.get("reason"), str) or not e.get("reason").strip():
            problems.append(f"edit {i}: missing reason")
    reconstructs = (work == improved)
    if not reconstructs:
        problems.append("applying edits does not reproduce improved_text")
    if not edits and improved != target_text:
        problems.append("edits is empty but improved_text differs from the target text")
    same_breaks = target_text.count("\n\n") == improved.count("\n\n")
    if not same_breaks:
        problems.append(f"paragraph structure changed: target has {target_text.count(chr(10)+chr(10))} blank-line breaks, improved has {improved.count(chr(10)+chr(10))}")
    char_sim = difflib.SequenceMatcher(None, target_text, improved, autojunk=False).ratio()
    if char_sim < 0.75:
        problems.append(f"improved_text similarity too low ({char_sim:.2f} < 0.75) — looks like a rewrite, not a minimal-edit improvement")
    wd = _word_diff_stats(target_text, improved)
    info = {
        "n_edits": len(edits),
        "valid_edits_applied": valid_edits,
        "reconstructs_improved_text": reconstructs,
        "same_paragraph_breaks": same_breaks,
        "char_similarity": round(char_sim, 4),
        "word_diff": wd,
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
        "valid_edits_applied": info["valid_edits_applied"],
        "reconstructs_improved_text": info["reconstructs_improved_text"],
        "same_paragraph_breaks": info["same_paragraph_breaks"],
        "char_similarity": info.get("char_similarity"),
        "word_diff": info["word_diff"],
        "problems": list(info.get("problems") or []),
    }
    prov = {
        "improver": provenance.get("provider", "openai"),
        "model": provenance.get("model"),
        "request_id": provenance.get("request_id"),
        "cached": provenance.get("cached", False),
        "created_utc": cx.utc_now_iso(),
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
        "validation": validation,
        "provenance": prov,
        "annotations": {
            "label_status": "agent_claimed_improvement",
            "errors": [],
            "scores": None,
            "note": "BETTER tier: claimed minimal-edit improvement over DEFAULT; edits carry rationales, pending independent audit.",
        },
    }
