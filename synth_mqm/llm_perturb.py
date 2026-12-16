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
import re
from typing import Any, Dict, List, Optional, Tuple

# op -> MQM mapping, severity, instruction, research origin
LLM_OPS: Dict[str, Dict[str, Any]] = {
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
            "sv": "Swedish", "nb": "Norwegian", "fi": "Finnish"}.get(code, code)


def catalogue_markdown() -> str:
    lines = []
    for op, spec in LLM_OPS.items():
        lines.append(f"- `{op}` — MQM {spec['category']}/{spec['subcategory']} · {spec['severity']} · {spec['description']}")
    return "\n".join(lines)


def build_instructions(src: str, tgt: str) -> str:
    return INSTRUCTIONS_TEMPLATE.format(src_name=lang_name(src), tgt_name=lang_name(tgt), catalogue=catalogue_markdown())


_SIMILARITY_MIN = 0.55
_BRACKET_CHARS = "<>{}[]_"


def single_edit_region(original: str, edited: str) -> Tuple[int, int, int, int]:
    """Return (orig_start, orig_end, edit_start, edit_end) for the single contiguous changed region."""
    n, m = len(original), len(edited)
    prefix = 0
    while prefix < n and prefix < m and original[prefix] == edited[prefix]:
        prefix += 1
    suffix = 0
    while suffix < (n - prefix) and suffix < (m - prefix) and original[n - 1 - suffix] == edited[m - 1 - suffix]:
        suffix += 1
    return prefix, n - suffix, prefix, m - suffix


def validate_edited_sentence(original_sentence: str, edited_sentence: Any) -> Tuple[bool, List[str], Optional[Dict[str, Any]]]:
    """Validate one LLM edit. Returns (ok, problems, diff_info)."""
    problems: List[str] = []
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
