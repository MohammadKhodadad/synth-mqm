"""LLM-perturber catalogue (batch 3): language-dependent DEMETR / SMAUG ops.

Deterministic language-agnostic ops live in `perturb.py`. The ops here need language knowledge
(negation, antonym, tense/aspect, case, pronoun gender, ...) and are produced by an LLM agent:
the agent receives one prose target sentence + one op instruction and returns the edited sentence;
the exact changed span is then computed mechanically by diff and validated (single contiguous edit,
characters/similarity checks copied from SMAUG's validators).

Candidate rows produced from these results are tagged `label_status = "llm_generated_pending_audit"`:
the span is exact by construction, but whether the model really introduced the requested error type
(and nothing else) still needs an audit / second judge.
"""

from __future__ import annotations

import difflib
import random
from collections import Counter
from typing import Any

from .perturb import prose_sentences
from .scoring import make_error, score_errors

# op -> MQM mapping, severity, instruction, research origin
LLM_OPS: dict[str, dict[str, Any]] = {
    "negation": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "critical",
        "description": "polarity flipped (affirmative <-> negative)",
        "instruction": "Flip the polarity of the sentence (affirmative <-> negative) with the smallest edit "
                       "(add or remove a negation word, or switch a negated verb form). Keep everything else identical.",
        "research": "DEMETR #8 change to negation (critical); SMAUG transf-neg (Polyjuice)",
    },
    "antonym": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "critical",
        "description": "one content word replaced by its antonym",
        "instruction": "Replace ONE content word (noun, verb, adjective or adverb) with its antonym so the sentence "
                       "remains grammatical; keep everything else identical.",
        "research": "DEMETR #7 change to antonym (critical)",
    },
    "hypernym": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "major",
        "description": "one specific word replaced by a too-general term (undertranslation)",
        "instruction": "Replace ONE specific content word with a clearly more general term (hypernym) so the sentence "
                       "stays fluent but loses a relevant detail; keep everything else identical.",
        "research": "DEMETR #3 too general word / undertranslation (major)",
    },
    "gender_pronoun": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "critical",
        "description": "one gendered pronoun/possessive switched to the opposite gender",
        "instruction": "Change exactly ONE gendered pronoun or possessive (including reflexives) to the opposite "
                       "gender; keep everything else identical.",
        "research": "DEMETR #11 incorrect gender pronoun (critical)",
    },
    "tense": {
        "category": "fluency", "subcategory": "grammar", "severity": "major",
        "description": "one verb changed to an incorrect tense",
        "instruction": "Change the tense of ONE verb to an incorrect tense (e.g. past -> present or present -> future); "
                       "keep all other words identical.",
        "research": "DEMETR #17 incorrect tense (major)",
    },
    "aspect": {
        "category": "fluency", "subcategory": "grammar", "severity": "major",
        "description": "one verb changed to an incorrect aspect",
        "instruction": "Change the grammatical aspect of ONE verb (e.g. perfective <-> progressive) without changing "
                       "its tense; keep everything else identical.",
        "research": "DEMETR #18 incorrect aspect (major)",
    },
    "case": {
        "category": "fluency", "subcategory": "grammar", "severity": "minor",
        "description": "one pronoun/noun phrase in an incorrect case",
        "instruction": "Change ONE pronoun (or noun phrase) to an incorrect grammatical case; keep everything else identical.",
        "research": "DEMETR #15 incorrect case (minor)",
    },
    "preposition_article": {
        "category": "fluency", "subcategory": "grammar", "severity": "minor",
        "description": "one preposition or article replaced by an incorrect one",
        "instruction": "Replace ONE preposition or article with an incorrect one; keep everything else identical.",
        "research": "DEMETR #16 incorrect preposition or article (minor-major)",
    },
    "pos_shift": {
        "category": "fluency", "subcategory": "grammar", "severity": "minor",
        "description": "one word's suffix changed so its part of speech shifts",
        "instruction": "Change the suffix of ONE word so its part of speech shifts while keeping the stem "
                       "(e.g. adjective -> adverb); keep everything else identical.",
        "research": "DEMETR #13 part of speech shift (minor)",
    },
    "interrogative": {
        "category": "fluency", "subcategory": "grammar", "severity": "major",
        "description": "affirmative sentence turned into a question",
        "instruction": "Turn the affirmative sentence into a question (interrogative mood) without changing its "
                       "content; change only what the mood requires.",
        "research": "DEMETR #19 change to interrogative (major)",
    },
    "omit_conjunction": {
        "category": "fluency", "subcategory": "grammar", "severity": "minor",
        "description": "one conjunction/connective deleted",
        "instruction": "Delete ONE conjunction or connective (e.g. 'therefore', 'however', 'and so') from the sentence; "
                       "leave the rest identical.",
        "research": "DEMETR #12 omitted conjunction (minor)",
    },
    "omit_subject": {
        "category": "accuracy", "subcategory": "omission", "severity": "critical",
        "description": "grammatical subject phrase deleted",
        "instruction": "Delete the grammatical subject of the sentence (just the subject phrase), leaving the rest of "
                       "the sentence unchanged.",
        "research": "DEMETR #23 omitted subject (critical)",
    },
    "omit_ne": {
        "category": "accuracy", "subcategory": "omission", "severity": "critical",
        "description": "one non-subject named entity deleted",
        "instruction": "Delete ONE named entity that is not the subject of the sentence; leave the rest unchanged.",
        "research": "DEMETR #24 omitted named entity (critical)",
    },
    "plausible_insert": {
        "category": "accuracy", "subcategory": "addition", "severity": "critical",
        "description": "one plausible word/phrase inserted that changes the meaning",
        "instruction": "Insert ONE word or short phrase that keeps the sentence grammatical but clearly changes its "
                       "meaning in a plausible way; leave everything else identical.",
        "research": "DEMETR #6 incorrect word added (critical)",
    },
    "mask_infill": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "major",
        "description": "one short fluent span replaced by a plausible but wrong phrase",
        "instruction": "Replace ONE short content span (1-4 words) with a different fluent phrase that keeps the "
                       "grammar but changes the meaning (fluent mask in-fill / hallucination); keep the rest identical.",
        "research": "SMAUG transf-swp-poisson-span / mask in-fill (mT5)",
    },
    "unit_substitution": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "major",
        "description": "one measurement unit replaced by a different or wrong unit",
        "instruction": "Replace ONE measurement unit (e.g. km -> miles, kg -> pounds, °C -> °F) with a different "
                       "unit while keeping the number and the rest of the sentence identical, so the stated quantity "
                       "becomes wrong.",
        "research": "Semantic unit/quantity substitution from the perturbation synthesis table (major)",
    },
    "terminology_substitution": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "major",
        "description": "one domain/technical term replaced by an incorrect or inconsistent term",
        "instruction": "Replace ONE domain-specific or technical term with a plausible but incorrect or inconsistent "
                       "term for this context; keep everything else identical.",
        "research": "Terminology inconsistency / mistranslation from the perturbation synthesis table (major)",
    },
    "modality_change": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "major",
        "description": "one modal verb/expression changed so possibility, obligation or ability is altered",
        "instruction": "Change ONE modal verb or modal expression (e.g. can -> must, may -> will, should -> could) so "
                       "the modality of the sentence changes; keep everything else identical.",
        "research": "Modality/commitment shift from the perturbation synthesis table (major)",
    },
}

INSTRUCTIONS_TEMPLATE = """# Perturber task — introduce exactly ONE error of a given type into one target sentence

You are an expert {src_name}→{tgt_name} translation post-editor working on published human post-edited
translations (Wikipedia Content Translation). For each task in `input/tasks.jsonl`, introduce **exactly one**
error of the requested type into the given target-language sentence.

## Files
- Input: `input/tasks.jsonl` — one JSON object per line with keys:
  `task_id, doc_id, lang_pair, op, category, severity, instruction, target_language, target_sentence`
  (`instruction` tells you which single edit to make).
- Output: write ONE JSONL file `output/results.jsonl` (UTF-8, one JSON object per task line):
  ```
  {{"task_id": "<same task_id>", "edited_sentence": "<the full sentence after your single edit>", "note": "<one short line saying what you changed>"}}
  ```

## Rules
1. Apply **only** the requested edit described in `instruction`, as a **single minimal edit**; keep every other
   word, name, number and punctuation mark of `target_sentence` verbatim.
2. Write in the same target language as `target_sentence`; keep it a single sentence with no line breaks.
3. `edited_sentence` must differ from `target_sentence` and remain plausible as a translation error
   (fluent unless the requested error inherently breaks grammar).
4. Do not add explanations, markdown, or any text outside the JSON lines.
5. Every `task_id` from `tasks.jsonl` must appear exactly once in `results.jsonl`. If the requested
   error type genuinely has no possible locus in the sentence (e.g. a gender-pronoun swap in a sentence
   with no pronoun), do not force it: output `{{"task_id": "...", "skip": true, "reason": "..."}}` instead.

Before finishing, verify with a small Python script that: every line parses as JSON, all task_ids are covered,
`edited_sentence` differs from the input sentence, is non-empty and has no newline; and that the two sentences
differ only in one contiguous changed region (e.g. compare common prefix and common suffix).

Op catalogue (for reference):
{catalogue}

When done, reply with the number of tasks completed and any tasks you were unsure about.
"""


def lang_name(code: str) -> str:
    return {"en": "English", "is": "Icelandic", "cs": "Czech", "de": "German", "da": "Danish",
            "sv": "Swedish", "nb": "Norwegian", "fi": "Finnish", "fr": "French", "pt": "Portuguese",
            "es": "Spanish", "zh": "Chinese", "ja": "Japanese", "ru": "Russian"}.get(code, code)


def catalogue_markdown() -> str:
    lines = []
    for op, spec in LLM_OPS.items():
        lines.append(f"- `{op}` — MQM {spec['category']}/{spec['subcategory']} · {spec['severity']} · {spec['description']}")
    return "\n".join(lines)


def build_instructions(src: str, tgt: str) -> str:
    return INSTRUCTIONS_TEMPLATE.format(src_name=lang_name(src), tgt_name=lang_name(tgt), catalogue=catalogue_markdown())


_SIMILARITY_MIN = 0.55
_BRACKET_CHARS = "<>{}[]_"


_WORD_CHARS = set("_'’-")


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch in _WORD_CHARS


def single_edit_region(original: str, edited: str) -> tuple[int, int, int, int]:
    """Return (orig_start, orig_end, edit_start, edit_end) for the single changed region.

    For substitutions (both sides non-empty) the region is expanded to whole-word boundaries so an
    error span covers the complete changed words (e.g. `Heyrnarfræðingur` -> `Sérfræðingur` rather
    than the character-minimal `Heyrna` -> `Sé`). Pure insertions/deletions keep the minimal region.
    """
    n, m = len(original), len(edited)
    prefix = 0
    while prefix < n and prefix < m and original[prefix] == edited[prefix]:
        prefix += 1
    suffix = 0
    while suffix < (n - prefix) and suffix < (m - prefix) and original[n - 1 - suffix] == edited[m - 1 - suffix]:
        suffix += 1
    o_s, o_e = prefix, n - suffix
    e_s, e_e = prefix, m - suffix
    orig_mid, edit_mid = original[o_s:o_e], edited[e_s:e_e]
    if orig_mid and edit_mid:
        # Substitution: expand to whole-word boundaries only when the changed fragment touches word
        # characters. Pure punctuation substitutions (e.g. "," -> ";") keep their minimal span.
        expand = any(_is_word_char(c) for c in orig_mid) or any(_is_word_char(c) for c in edit_mid)
    elif edit_mid:
        # Pure insertion: expand to the whole word when it is attached to the inside or end of a
        # word (e.g. "ger|ist" -> "gerðist", "jafn" -> "jafnt"). Inserting a word after a space
        # ("eru |ekki ") stays minimal.
        expand = o_s > 0 and _is_word_char(original[o_s - 1])
    else:
        # Pure deletion: expand to the whole word when the deleted text touches word characters
        # (e.g. "Fyrst|i" -> "Fyrst" or a deleted word), so a span is never a bare sub-word letter.
        wordy = any(_is_word_char(c) for c in orig_mid)
        expand = wordy and ((o_s > 0 and _is_word_char(original[o_s - 1])) or (o_e < n and _is_word_char(original[o_e])))
    if expand:
        while o_s > 0 and _is_word_char(original[o_s - 1]):
            o_s -= 1
        while o_e < n and _is_word_char(original[o_e]):
            o_e += 1
        while e_s > 0 and _is_word_char(edited[e_s - 1]):
            e_s -= 1
        while e_e < m and _is_word_char(edited[e_e]):
            e_e += 1
    return o_s, o_e, e_s, e_e


def validate_edited_sentence(original_sentence: str, edited_sentence: Any) -> tuple[bool, list[str], dict[str, Any] | None]:
    """Validate one LLM edit. Returns (ok, problems, diff_info)."""
    problems: list[str] = []
    if not isinstance(edited_sentence, str) or not edited_sentence.strip():
        return False, ["edited_sentence missing/empty"], None
    edited = edited_sentence.strip()
    orig = original_sentence.strip()
    if edited == orig:
        problems.append("edited_sentence equals the original sentence")
    if "\n" in edited or "\r" in edited:
        problems.append("edited_sentence contains a line break")
    sim = difflib.SequenceMatcher(None, orig, edited, autojunk=False).ratio()
    if sim < _SIMILARITY_MIN:
        problems.append(f"similarity too low ({sim:.2f} < {_SIMILARITY_MIN}) — looks like a rewrite")
    for ch in _BRACKET_CHARS:
        if edited.count(ch) > orig.count(ch):
            problems.append(f"new bracket/mask character inserted: {ch!r}")
    # token count sanity: single-edit ops should not blow up or shrink the sentence drastically
    if len(edited.split()) == 0:
        problems.append("edited sentence has no words")
    o_s, o_e, e_s, e_e = single_edit_region(orig, edited)
    orig_mid, edit_mid = orig[o_s:o_e], edited[e_s:e_e]
    if not edit_mid and not orig_mid:
        problems.append("no changed region found")
    if len(edited.split()) > 3 * max(1, len(orig.split())) + 5:
        problems.append("edited sentence is implausibly long")
    info = {
        "similarity": round(sim, 4),
        "orig_mid": orig_mid, "edit_mid": edit_mid,
        "edit_start_in_sentence": e_s, "edit_end_in_sentence": e_e,
    }
    return (len(problems) == 0), problems, info


# --------------------------------------------------------------------------------------
# Pipeline helpers: JSON schema, prompts, sentence selection, validation, row building.
# --------------------------------------------------------------------------------------

PERTURB_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "edited_sentence": {"type": ["string", "null"]},
        "note": {"type": ["string", "null"]},
        "skip": {"type": "boolean"},
        "reason": {"type": ["string", "null"]},
    },
    "required": ["edited_sentence", "note", "skip", "reason"],
    "additionalProperties": False,
}


def build_perturb_system_prompt(src_lang: str, tgt_lang: str) -> str:
    return (
        f"You are an expert {lang_name(src_lang)}->{lang_name(tgt_lang)} translation post-editor. "
        "You receive ONE sentence from a published human post-edited translation. Introduce exactly ONE error "
        "of the requested type using the smallest possible edit, keeping every other word, name, number and "
        "punctuation mark verbatim. Return a single JSON object only."
    )


def build_perturb_user_prompt(op: str, target_sentence: str, tgt_lang: str) -> str:
    spec = LLM_OPS[op]
    return f"""Target sentence ({lang_name(tgt_lang)}): "{target_sentence}"

Requested error to introduce: {op} — {spec['description']}.
Instruction: {spec['instruction']}
The edited sentence will be labelled as MQM {spec['category']}/{spec['subcategory']} ({spec['severity']}).

Rules:
- Apply only this error, as one minimal edit; keep everything else in the sentence verbatim.
- The result must remain in {lang_name(tgt_lang)} and be a single line (no line breaks), non-empty and different from the target sentence.
- If the requested error type has no possible locus in this sentence (e.g. no gendered pronoun exists), do not force it: return skip=true and a reason.

Return JSON object: {{"edited_sentence": "<full edited sentence or null>", "note": "<short note on what you changed or null>", "skip": false, "reason": null}}
or, if inapplicable: {{"edited_sentence": null, "note": null, "skip": true, "reason": "<why>"}}"""


def select_op_sentences(
    target_text: str, ops: list[str], seed: int, doc_id: str, *, min_words: int = 10, max_words: int = 40
) -> dict[str, str | None]:
    """Deterministically pick one unique prose sentence per op (different ops rotate through the list)."""
    rng = random.Random(f"{seed}:{doc_id}:llm_perturb")
    sents = prose_sentences(target_text, min_words=8)
    seen = Counter(s.text for s in sents)
    uniq = [s for s in sents if seen[s.text] == 1 and target_text.count(s.text) == 1]
    uniq = [s for s in uniq if min_words <= len(s.text.split()) <= max_words]
    order = uniq[:]
    rng.shuffle(order)
    if not order:
        return {op: None for op in ops}
    return {op: order[i % len(order)].text for i, op in enumerate(ops)}


def validate_llm_perturb_payload(op: str, orig_sentence: str, payload: dict[str, Any]) -> tuple[bool, Any, dict[str, Any]]:
    """Validate a perturber JSON payload. For backend validators use (ok, problems)."""
    if op not in LLM_OPS:
        return False, [f"unknown op {op!r}"], {}
    if not isinstance(payload, dict):
        return False, ["payload is not a JSON object"], {}
    if payload.get("skip") is True:
        reason = str(payload.get("reason") or "").strip()
        if not reason:
            return False, ["skip=true requires a non-empty reason"], {"skip": True}
        if payload.get("edited_sentence"):
            return False, ["skip=true must not include an edited_sentence"], {"skip": True}
        return True, [], {"skip": True, "reason": reason[:300]}
    ok, problems, info = validate_edited_sentence(orig_sentence, payload.get("edited_sentence"))
    if not ok:
        return False, problems, {"skip": False}
    out = dict(info or {})
    out.update({"skip": False, "edited_sentence": str(payload.get("edited_sentence")).strip(),
                "note": str(payload.get("note") or "")[:500]})
    return True, [], out


def build_llm_perturb_row(
    lp: str,
    doc: dict[str, Any],
    op: str,
    orig_sentence: str,
    payload: dict[str, Any],
    provenance: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Build a flat candidate row (same schema as pilot candidates) from a validated payload."""
    spec = LLM_OPS[op]
    target_text = doc["target_text"]
    edited_sent = str(payload.get("edited_sentence") or "").strip()
    if not edited_sent:
        return None, "edited_sentence missing"
    if target_text.count(orig_sentence) != 1:
        return None, f"original sentence not unique in target_text ({target_text.count(orig_sentence)} matches)"
    pos = target_text.find(orig_sentence)
    new_text = target_text[:pos] + edited_sent + target_text[pos + len(orig_sentence):]
    o_s, o_e, e_s, e_e = single_edit_region(orig_sentence, edited_sent)
    span_start, span_end = pos + e_s, pos + e_e
    span_text = edited_sent[e_s:e_e]
    orig_mid = orig_sentence[o_s:o_e]
    if new_text[span_start:span_end] != span_text:
        return None, "span check failed after splicing"
    removed = orig_mid if (not span_text and orig_mid) else None
    note = spec["description"]
    if payload.get("note"):
        note += f" | model note: {str(payload.get('note'))[:200]}"
    err = make_error(
        spec["category"], spec["subcategory"], spec["severity"],
        span_start, span_end, span_text,
        perturbation=f"llm_{op}",
        original_span_text=orig_mid or None,
        removed_text=removed,
        note=note,
        source_inspiration=f"LLM perturber · {spec['research']}",
    )
    words = max(1, len(new_text.split()))
    scores = score_errors([err], words)
    meta = doc.get("meta") or {}
    sim = round(difflib.SequenceMatcher(None, orig_sentence, edited_sent, autojunk=False).ratio(), 4)
    return {
        "record_id": f"{lp}-{doc['doc_id']}-llm_{op}",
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
        "candidate_kind": "llm_perturbed",
        "perturbation": f"llm_{op}",
        "op": op,
        "candidate_text": new_text,
        "annotations": {
            "label_status": "llm_generated_pending_audit",
            "errors": [err],
            "scores": scores,
            "llm": {
                "op": op,
                "original_sentence": orig_sentence,
                "edited_sentence": edited_sent,
                "note": payload.get("note"),
                "similarity": sim,
                "provenance": dict(provenance or {}),
            },
        },
    }, None
