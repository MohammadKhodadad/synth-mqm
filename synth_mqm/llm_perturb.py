"""LLM-perturber catalogue and quality control (DEMETR / SMAUG / MetaDocEval-inspired ops).

Deterministic language-agnostic ops live in `perturb.py`. The ops here need language knowledge
(negation, antonym, tense/aspect, case, pronoun gender, lexical/tense consistency, conjunction
substitution, ...) and are produced by an LLM agent: the agent receives one prose target sentence
(plus optional neighbouring target-language context) + one op instruction and returns the edited
sentence; the exact changed span is then computed mechanically by diff and validated (single
contiguous edit, SMAUG-style similarity checks, per-op MetaDocEval character Levenshtein-ratio
thresholds, and deterministic op-shape/word-count checks). A second-pass verifier prompt/schema
can independently check candidate edits in the triplet pipeline.

Candidate rows produced from these results are tagged `label_status = "llm_generated_pending_audit"`:
the span is exact by construction, but whether the model really introduced the requested error type
(and nothing else) still needs an audit / second judge.
"""

from __future__ import annotations

import difflib
import random
from collections import Counter
from typing import Any

from .perturb import legacy_prose_sentences, split_sentences, word_count
from .scoring import make_error, score_errors

PERTURB_QC_VERSION = "metadoceval-qc-v1"
# Prompt v1 is the legacy prompt/schema/verifier contract used by existing v4 rows and replay
# tests; it MUST stay byte-compatible. Prompt v2 (`perturb-v2-severe`) targets only major/critical
# semantic errors, adds structured severity evidence, and requires a non-empty verifier reason for
# both valid=true and valid=false.
PERTURB_PROMPT_VERSION_V1 = "perturb-v1"
PERTURB_PROMPT_VERSION_V2 = "perturb-v2-severe"
PERTURB_VERIFY_PROMPT_VERSION = "perturb-verify-v1"
PERTURB_VERIFY_PROMPT_VERSION_V2 = "perturb-verify-v2"
PERTURB_PROMPT_VERSION_BY_ID = {"v1": PERTURB_PROMPT_VERSION_V1, "v2": PERTURB_PROMPT_VERSION_V2}
PERTURB_VERIFY_PROMPT_VERSION_BY_PERTURB = {
    PERTURB_PROMPT_VERSION_V1: PERTURB_VERIFY_PROMPT_VERSION,
    PERTURB_PROMPT_VERSION_V2: PERTURB_VERIFY_PROMPT_VERSION_V2,
}
PROMPT_VERSION_IDS = ("v1", "v2")
# Prompt v2 is defined only for this semantic 8-op subset (7 legacy ops + new LLM num_swap).
LLM_V2_OPS: tuple[str, ...] = (
    "negation", "antonym", "omit_ne", "plausible_insert", "mask_infill",
    "unit_substitution", "modality_change", "num_swap",
)
_DEFAULT_MAX_LEVENSHTEIN_RATIO = 0.20


def normalize_prompt_version_id(value: Any = None) -> str:
    """Normalize an optional config prompt version (`v1`/`v2` or full prompt id) to its id."""
    if value is None or value == "":
        return "v1"
    text = str(value).strip()
    if text in ("v1", PERTURB_PROMPT_VERSION_V1):
        return "v1"
    if text in ("v2", PERTURB_PROMPT_VERSION_V2):
        return "v2"
    raise ValueError(
        f"unknown llm_perturbation.prompt_version {value!r}; allowed: 'v1' (default, {PERTURB_PROMPT_VERSION_V1}) "
        f"or 'v2' ({PERTURB_PROMPT_VERSION_V2})"
    )


def resolve_perturb_prompt_version(value: Any = None) -> str:
    """Resolve a config value to the concrete perturbation prompt/schema version string."""
    return PERTURB_PROMPT_VERSION_BY_ID[normalize_prompt_version_id(value)]


def verify_prompt_version_for(perturb_prompt_version: Any) -> str:
    """Return the verifier prompt/schema version paired with a perturbation prompt version."""
    pv = str(perturb_prompt_version or PERTURB_PROMPT_VERSION_V1)
    if pv in PERTURB_VERIFY_PROMPT_VERSION_BY_PERTURB:
        return PERTURB_VERIFY_PROMPT_VERSION_BY_PERTURB[pv]
    return PERTURB_VERIFY_PROMPT_VERSION


def is_v2_prompt_version(value: Any) -> bool:
    return str(value) == PERTURB_PROMPT_VERSION_V2


def is_v2_verify_prompt_version(value: Any) -> bool:
    return str(value) == PERTURB_VERIFY_PROMPT_VERSION_V2


def min_severity_score_for_op(op: str) -> int:
    """Minimum v2 severity score: 5 for critical ops, 4 for major ops (1-3 are rejected)."""
    return 5 if LLM_OPS[op]["severity"] == "critical" else 4


def levenshtein_distance(a: str, b: str) -> int:
    """Character-level Levenshtein edit distance between strings a and b."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def levenshtein_ratio(a: str, b: str) -> float:
    """MetaDocEval-style character-level ratio r(s,s') = d_lev(s,s') / max(|s|, |s'|)."""
    denom = max(len(a or ""), len(b or ""))
    if denom == 0:
        return 0.0
    return levenshtein_distance(a or "", b or "") / denom


# op -> MQM mapping, severity, instruction, research origin, QC constraints
# Edit shapes: "any" (insertion/deletion/replacement), "insertion", "deletion", "replacement".
LLM_OPS: dict[str, dict[str, Any]] = {
    "negation": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "critical",
        "description": "polarity flipped (affirmative <-> negative)",
        "instruction": "Flip the polarity of the sentence (affirmative <-> negative) with the smallest edit "
                       "(add or remove a negation word, or switch a negated verb form). Keep everything else identical.",
        "research": "DEMETR #8 change to negation (critical); SMAUG transf-neg (Polyjuice)",
        "max_levenshtein_ratio": _DEFAULT_MAX_LEVENSHTEIN_RATIO, "edit_shape": "any",
        "v2_instruction": "Flip the truth polarity of the core predicate or whole claim (affirmative <-> negative) "
                          "with the smallest contiguous edit; the sentence's truth value must reverse.",
        "v2_avoid": "Negating a peripheral modifier without reversing the main claim, punctuation-only changes, "
                    "adding a double negative that preserves truth, or changing more than the polarity locus.",
        "v2_example_good": "The treatment reduces mortality. -> The treatment does not reduce mortality.",
        "v2_example_weak": "The treatment is very effective. -> The treatment is not very effective. "
                           "(only weakens a modifier; core claim unchanged)",
    },
    "antonym": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "critical",
        "description": "one content word replaced by its antonym",
        "instruction": "Replace ONE content word (noun, verb, adjective or adverb) with its antonym so the sentence "
                       "remains grammatical; keep everything else identical.",
        "research": "DEMETR #7 change to antonym (critical)",
        "max_levenshtein_ratio": _DEFAULT_MAX_LEVENSHTEIN_RATIO, "edit_shape": "replacement",
        "v2_instruction": "Replace the core predicate or content word (verb, noun, adjective or adverb that carries "
                          "the main assertion) with its true antonym so the sentence's claim becomes false or "
                          "materially different; keep everything else identical.",
        "v2_avoid": "Near-synonyms, register/style variants, degree changes that keep the same truth value, "
                    "antonyms of peripheral modifiers, or replacing a word where no true target-language antonym fits.",
        "v2_example_good": "The reaction is exothermic. -> The reaction is endothermic.",
        "v2_example_weak": "The results were good. -> The results were excellent. (near-synonym/degree swap, not antonym)",
    },
    "hypernym": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "major",
        "description": "one specific word replaced by a too-general term (undertranslation)",
        "instruction": "Replace ONE specific content word with a clearly more general term (hypernym) so the sentence "
                       "stays fluent but loses a relevant detail; keep everything else identical.",
        "research": "DEMETR #3 too general word / undertranslation (major)",
        "max_levenshtein_ratio": _DEFAULT_MAX_LEVENSHTEIN_RATIO, "edit_shape": "replacement",
    },
    "gender_pronoun": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "critical",
        "description": "one anaphoric gendered pronoun/possessive switched to the opposite gender",
        "instruction": "Change exactly ONE genuine anaphoric gendered pronoun or possessive (including reflexives) to the "
                       "opposite gender, following MetaDocEval PRO principles: do NOT change impersonal, fixed or "
                       "expletive uses, and do NOT change a pronoun whose explicit same-sentence antecedent would make "
                       "the result nonsensical; keep everything else identical and make one contiguous edit. If "
                       "uncertain or no genuine anaphoric gendered pronoun exists, skip rather than force an edit.",
        "research": "DEMETR #11 incorrect gender pronoun (critical); MetaDocEval PRO anaphoric pronoun constraints "
                    "(Dahan et al., EAMT 2026)",
        "max_levenshtein_ratio": _DEFAULT_MAX_LEVENSHTEIN_RATIO, "edit_shape": "replacement",
    },
    "tense": {
        "category": "fluency", "subcategory": "grammar", "severity": "major",
        "description": "one verb changed to an incorrect tense",
        "instruction": "Change the tense of ONE verb to an incorrect tense (e.g. past -> present or present -> future); "
                       "keep all other words identical.",
        "research": "DEMETR #17 incorrect tense (major)",
        "max_levenshtein_ratio": 0.30, "edit_shape": "replacement",
    },
    "aspect": {
        "category": "fluency", "subcategory": "grammar", "severity": "major",
        "description": "one verb changed to an incorrect aspect",
        "instruction": "Change the grammatical aspect of ONE verb (e.g. perfective <-> progressive) without changing "
                       "its tense; keep everything else identical.",
        "research": "DEMETR #18 incorrect aspect (major)",
        "max_levenshtein_ratio": 0.30, "edit_shape": "replacement",
    },
    "case": {
        "category": "fluency", "subcategory": "grammar", "severity": "minor",
        "description": "one pronoun/noun phrase in an incorrect case",
        "instruction": "Change ONE pronoun (or noun phrase) to an incorrect grammatical case; keep everything else identical.",
        "research": "DEMETR #15 incorrect case (minor)",
        "max_levenshtein_ratio": _DEFAULT_MAX_LEVENSHTEIN_RATIO, "edit_shape": "replacement",
    },
    "preposition_article": {
        "category": "fluency", "subcategory": "grammar", "severity": "minor",
        "description": "one preposition or article replaced by an incorrect one",
        "instruction": "Replace ONE preposition or article with an incorrect one; keep everything else identical.",
        "research": "DEMETR #16 incorrect preposition or article (minor-major)",
        "max_levenshtein_ratio": _DEFAULT_MAX_LEVENSHTEIN_RATIO, "edit_shape": "replacement",
    },
    "pos_shift": {
        "category": "fluency", "subcategory": "grammar", "severity": "minor",
        "description": "one word's suffix changed so its part of speech shifts",
        "instruction": "Change the suffix of ONE word so its part of speech shifts while keeping the stem "
                       "(e.g. adjective -> adverb); keep everything else identical.",
        "research": "DEMETR #13 part of speech shift (minor)",
        "max_levenshtein_ratio": _DEFAULT_MAX_LEVENSHTEIN_RATIO, "edit_shape": "replacement",
    },
    "interrogative": {
        "category": "fluency", "subcategory": "grammar", "severity": "major",
        "description": "affirmative sentence turned into a question",
        "instruction": "Turn the affirmative sentence into a question (interrogative mood) without changing its "
                       "content; change only what the mood requires.",
        "research": "DEMETR #19 change to interrogative (major)",
        "max_levenshtein_ratio": 0.30, "edit_shape": "any",
    },
    "omit_conjunction": {
        "category": "fluency", "subcategory": "grammar", "severity": "minor",
        "description": "one conjunction/connective deleted",
        "instruction": "Delete ONE conjunction or connective (e.g. 'therefore', 'however', 'and so') from the sentence; "
                       "leave the rest identical.",
        "research": "DEMETR #12 omitted conjunction (minor)",
        "max_levenshtein_ratio": _DEFAULT_MAX_LEVENSHTEIN_RATIO, "edit_shape": "deletion", "max_removed_words": 8,
    },
    "omit_subject": {
        "category": "accuracy", "subcategory": "omission", "severity": "critical",
        "description": "grammatical subject phrase deleted",
        "instruction": "Delete the grammatical subject of the sentence (just the subject phrase), leaving the rest of "
                       "the sentence unchanged.",
        "research": "DEMETR #23 omitted subject (critical)",
        "max_levenshtein_ratio": 0.25, "edit_shape": "deletion", "max_removed_words": 8,
    },
    "omit_ne": {
        "category": "accuracy", "subcategory": "omission", "severity": "critical",
        "description": "one non-subject named entity deleted",
        "instruction": "Delete ONE named entity that is not the subject of the sentence; leave the rest unchanged.",
        "research": "DEMETR #24 omitted named entity (critical)",
        "max_levenshtein_ratio": 0.25, "edit_shape": "deletion", "max_removed_words": 8,
        "v2_instruction": "Delete ONE real named entity (a specific person, place, organisation, work, event or "
                          "other proper name) that is not the grammatical subject; the omission must make the "
                          "sentence substantively incomplete or misleading. Leave the rest unchanged.",
        "v2_avoid": "Deleting common nouns, pronouns, titles or descriptive phrases that are not named entities; "
                    "deleting the subject (pro-drop languages stay natural and the omission is not an error); "
                    "deleting a name that carries no substantive claim in the sentence.",
        "v2_example_good": "The Treaty of Versailles was signed in Paris in 1919. -> The Treaty of Versailles was signed in 1919.",
        "v2_example_weak": "The famous treaty was signed in Paris. -> The treaty was signed in Paris. "
                           "(deletes a non-entity descriptive adjective, not a named entity)",
    },
    "plausible_insert": {
        "category": "accuracy", "subcategory": "addition", "severity": "critical",
        "description": "one plausible word/phrase inserted that changes the meaning",
        "instruction": "Insert ONE word or short phrase that keeps the sentence grammatical but clearly changes its "
                       "meaning in a plausible way; leave everything else identical.",
        "research": "DEMETR #6 incorrect word added (critical)",
        "max_levenshtein_ratio": 0.35, "edit_shape": "insertion", "max_added_words": 5,
        "v2_instruction": "Insert ONE substantive false condition, claim, quantity, cause, time or relation "
                          "(1-5 words) that keeps the sentence fluent but makes it factually wrong; leave "
                          "everything else identical.",
        "v2_avoid": "Inserting negation, polarity or restrictive particles ('not', 'only', 'never', 'all', "
                    "'except', etc.), neutral hedges/fillers ('perhaps', 'generally', 'also'), or benign "
                    "modifiers that do not change the truth of the claim.",
        "v2_example_good": "The bridge was completed in 1932. -> The bridge was completed in 1932 after a severe earthquake.",
        "v2_example_weak": "The bridge was completed in 1932. -> The bridge was not completed in 1932. "
                           "(bare polarity particle; use negation op instead)",
    },
    "mask_infill": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "major",
        "description": "one short fluent span replaced by a plausible but wrong phrase",
        "instruction": "Replace ONE short content span (1-4 words) with a different fluent phrase that keeps the "
                       "grammar but changes the meaning (fluent mask in-fill / hallucination); keep the rest identical.",
        "research": "SMAUG transf-swp-poisson-span / mask in-fill (mT5)",
        "max_levenshtein_ratio": 0.35, "edit_shape": "replacement",
        "max_orig_words": 4, "max_edit_words": 4,
        "v2_instruction": "Replace ONE short content span (1-4 words) with a different fluent phrase that changes "
                          "who/what/where/when/how or the asserted relation so the sentence clearly means "
                          "something else; keep grammar natural and the rest identical.",
        "v2_avoid": "Antonym-only swaps, weak synonyms, spelling/register/style variants, function-word edits, "
                    "or replacements that leave the proposition essentially unchanged.",
        "v2_example_good": "The vaccine was developed to prevent measles. -> The vaccine was developed to treat diabetes.",
        "v2_example_weak": "The researcher increased the dose. -> The researcher decreased the dose. "
                           "(pure antonym swap; use antonym instead)",
    },
    "unit_substitution": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "major",
        "description": "one measurement unit replaced by a different or wrong unit",
        "instruction": "Replace ONE measurement unit (e.g. km -> miles, kg -> pounds, °C -> °F) with a different "
                       "unit while keeping the number and the rest of the sentence identical, so the stated quantity "
                       "becomes wrong.",
        "research": "Semantic unit/quantity substitution from the perturbation synthesis table (major)",
        "max_levenshtein_ratio": _DEFAULT_MAX_LEVENSHTEIN_RATIO, "edit_shape": "replacement",
        "v2_instruction": "Replace ONE measurement unit with a real, different unit of a different magnitude in the "
                          "target language (e.g. km -> miles, kg -> pounds, °C -> °F) while keeping the number and "
                          "the rest of the sentence identical, so the stated quantity becomes clearly wrong.",
        "v2_avoid": "Spelling variants, translations or same-magnitude synonyms (m/metre, °C/Celsius), invented "
                    "abbreviations, changing the number, or units whose conversion leaves the quantity roughly equal.",
        "v2_example_good": "The mountain is 8,848 metres high. -> The mountain is 8,848 feet high.",
        "v2_example_weak": "The mountain is 8,848 metres high. -> The mountain is 8,848 meters high. "
                           "(spelling variant, same quantity)",
    },
    "terminology_substitution": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "major",
        "description": "one domain/technical term replaced by an incorrect or inconsistent term",
        "instruction": "Replace ONE domain-specific or technical term with a plausible but incorrect or inconsistent "
                       "term for this context; keep everything else identical.",
        "research": "Terminology inconsistency / mistranslation from the perturbation synthesis table (major)",
        "max_levenshtein_ratio": _DEFAULT_MAX_LEVENSHTEIN_RATIO, "edit_shape": "replacement",
    },
    "modality_change": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "major",
        "description": "one modal verb/expression changed so possibility, obligation or ability is altered",
        "instruction": "Change ONE modal verb or modal expression (e.g. can -> must, may -> will, should -> could) so "
                       "the modality of the sentence changes; keep everything else identical.",
        "research": "Modality/commitment shift from the perturbation synthesis table (major)",
        "max_levenshtein_ratio": _DEFAULT_MAX_LEVENSHTEIN_RATIO, "edit_shape": "replacement",
        "v2_instruction": "Change ONE modal verb or modal expression so the modality genuinely shifts between "
                          "possibility, obligation, ability, permission or certainty (e.g. can -> must, may -> "
                          "will, should -> could); the rest of the sentence stays identical.",
        "v2_avoid": "Near-equivalent modals that keep the same force (can -> may for possibility), tense/person "
                    "changes, adding negation, or replacing a non-modal word.",
        "v2_example_good": "The drug can reduce pain. -> The drug must reduce pain.",
        "v2_example_weak": "The drug may reduce pain. -> The drug could reduce pain. "
                           "(near-equivalent possibility modality; weak)",
    },
    "num_swap": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "critical",
        "description": "one number, date or quantity changed to a wrong value",
        "instruction": "Change ONE number, date, year, percentage or quantity in the sentence to a different, "
                       "clearly wrong value while keeping its unit/format and everything else identical.",
        "research": "Severe semantic number/date/quantity perturbation (prompt-v2 semantic subset; critical)",
        # Numeric value changes can lengthen/shorten a number (8 -> 18, 420 -> 42), which the
        # character-minimal diff classifies as insertion/deletion; accept any single contiguous edit.
        "max_levenshtein_ratio": _DEFAULT_MAX_LEVENSHTEIN_RATIO, "edit_shape": "any",
        "v2_instruction": "Change ONE factual number, year/date, percentage or quantity to a different, clearly "
                          "wrong value (change the magnitude or value materially, not just formatting); keep the "
                          "unit/format and the rest of the sentence identical.",
        "v2_avoid": "Changing a citation/year that is a bibliographic identifier rather than a claim, changing "
                    "formatting or separators only, changing several numbers, or a trivial +/-1 change where "
                    "the claim remains materially accurate.",
        "v2_example_good": "The population was 8 million in 2010. -> The population was 18 million in 2010.",
        "v2_example_weak": "The population was 8 million in 2010. -> The population was 8,0 million in 2010. "
                           "(formatting-only change; quantity unchanged)",
    },
    "lexical_consistency": {
        "category": "accuracy", "subcategory": "terminology", "severity": "major",
        "description": "one repeated content term replaced by a near-synonym, breaking cross-sentence lexical consistency",
        "instruction": "Replace ONE occurrence of a repeated content term in this sentence with a plausible near-synonym "
                       "so that the terminology/lexical consistency with the surrounding context is broken while the "
                       "sentence stays grammatical and coherent. Only apply this when the term recurs in the surrounding "
                       "context; otherwise return skip rather than forcing an edit.",
        "research": "MetaDocEval LEX lexical consistency synonym breaking (Dahan et al., EAMT 2026)",
        "max_levenshtein_ratio": _DEFAULT_MAX_LEVENSHTEIN_RATIO, "edit_shape": "replacement",
    },
    "tense_consistency": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "major",
        "description": "one verb switched to another valid tense form, creating temporal incoherence with context",
        "instruction": "Switch ONE verb to another VALID tense form in the target language (same lemma, no added time "
                       "expressions) so the sentence creates temporal incoherence with the surrounding context while "
                       "remaining grammatical. If there is no appropriate verb or no valid tense alternation, return "
                       "skip rather than forcing an edit.",
        "research": "MetaDocEval TENSE valid alternate tense temporal incoherence (Dahan et al., EAMT 2026)",
        "max_levenshtein_ratio": 0.30, "edit_shape": "replacement",
    },
    "conjunction_substitution": {
        "category": "accuracy", "subcategory": "mistranslation", "severity": "major",
        "description": "one conjunction/connective replaced by a near-synonym weakening the discourse relation",
        "instruction": "Replace ONE conjunction or connective with a plausible near-synonym that weakens or distorts the "
                       "discourse relation (e.g. contrast -> addition or cause -> concession) while keeping the rest "
                       "of the sentence identical and the sentence grammatical in isolation. If there is no conjunction/"
                       "connective, return skip rather than forcing an edit.",
        "research": "MetaDocEval CONJ near-synonym conjunction substitution (Dahan et al., EAMT 2026)",
        "max_levenshtein_ratio": _DEFAULT_MAX_LEVENSHTEIN_RATIO, "edit_shape": "replacement",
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
   error type genuinely has no valid locus in the sentence, if it would require multiple edits, or if
   the result would be unnatural, do not force it: return skip rather than force an edit by outputting
   `{{"task_id": "...", "skip": true, "reason": "..."}}` instead.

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


def minimal_edit_region(original: str, edited: str) -> tuple[int, int, int, int]:
    """Return the character-minimal changed region (longest common prefix/suffix).

    Pure insertions/deletions have a zero-length side here; unlike `single_edit_region` this does
    not expand the region to whole-word boundaries.
    """
    n, m = len(original), len(edited)
    prefix = 0
    while prefix < n and prefix < m and original[prefix] == edited[prefix]:
        prefix += 1
    suffix = 0
    while suffix < (n - prefix) and suffix < (m - prefix) and original[n - 1 - suffix] == edited[m - 1 - suffix]:
        suffix += 1
    return prefix, n - suffix, prefix, m - suffix


def llm_edit_region(original: str, edited: str) -> tuple[int, int, int, int]:
    """Changed-region convention for LLM MQM edit spans.

    A pure deletion (non-empty raw removed text, empty raw inserted text) uses the character-minimal
    zero-length region at the deletion point so the error is a point span with `removed_text`; all
    other edits keep the existing word-boundary-expanded `single_edit_region` behavior.
    """
    o_s, o_e, e_s, e_e = minimal_edit_region(original, edited)
    if o_s < o_e and e_s == e_e:
        return o_s, o_e, e_s, e_e
    return single_edit_region(original, edited)


_MAX_WORD_INTERNAL_BRIDGE = 2


def find_edit_hunks(original: str, edited: str) -> list[tuple[int, int, int, int]]:
    """Return changed hunks as (orig_start, orig_end, edit_start, edit_end).

    Uses difflib opcodes. Non-equal opcodes separated only by equal blocks containing no
    alphanumeric characters (e.g. punctuation/whitespace bridges, including phrase replacements
    like `very good` -> `quite bad` split at the space), or by a **short** bounded word-internal
    equal fragment of at most 2 characters on each side (e.g. `committee` -> `panel` split around
    the shared `e`), are merged into one edit. Long equal alphanumeric/CJK bridges across a word
    boundary are NOT merged: changed hunks separated by such text are distinct/disjoint edits and
    are rejected by the single-edit validator.
    """
    hunks: list[tuple[int, int, int, int]] = []
    sm = difflib.SequenceMatcher(None, original, edited, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if hunks:
            prev = hunks[-1]
            between_orig = original[prev[1]:i1]
            between_edit = edited[prev[3]:j1]
            # Merge punctuation/whitespace-bridged hunks, and difflib splits inside a single word
            # (e.g. committee -> panel may split around a shared internal 'e').
            no_alnum_bridge = not any(ch.isalnum() for ch in between_orig)
            single_word_bridge = bool(
                between_orig and between_edit
                and len(between_orig) <= _MAX_WORD_INTERNAL_BRIDGE
                and len(between_edit) <= _MAX_WORD_INTERNAL_BRIDGE
                and all(_is_word_char(c) for c in between_orig)
                and all(_is_word_char(c) for c in between_edit)
            )
            if no_alnum_bridge or single_word_bridge:
                hunks[-1] = (prev[0], i2, prev[2], j2)
                continue
        hunks.append((i1, i2, j1, j2))
    return hunks


def _edit_shape(orig_mid: str, edit_mid: str) -> str:
    if orig_mid and edit_mid:
        return "replacement"
    if edit_mid:
        return "insertion"
    if orig_mid:
        return "deletion"
    return "none"


def _check_op_shape(op: str, orig_mid: str, edit_mid: str, shape: str) -> list[str]:
    """Deterministic MetaDocEval-style op-shape checks on the single changed region."""
    spec = LLM_OPS[op]
    expected = str(spec.get("edit_shape") or "any")
    problems: list[str] = []
    if expected == "any":
        if shape not in ("insertion", "deletion", "replacement"):
            problems.append(f"op {op} requires a non-empty edit (got {shape})")
        return problems
    if shape != expected:
        problems.append(f"op {op} requires a pure {expected} edit, got {shape}")
        return problems
    if expected == "insertion":
        max_added = int(spec.get("max_added_words", 5))
        added = word_count(edit_mid)
        if not (1 <= added <= max_added):
            problems.append(f"op {op} may insert 1-{max_added} words, got {added}")
    elif expected == "deletion":
        max_removed = int(spec.get("max_removed_words", 8))
        removed = word_count(orig_mid)
        if not (1 <= removed <= max_removed):
            problems.append(f"op {op} may delete 1-{max_removed} words, got {removed}")
    elif expected == "replacement":
        if not (orig_mid and edit_mid):
            problems.append(f"op {op} requires a replacement (both original and edited spans non-empty), got {shape}")
        if "max_orig_words" in spec:
            max_orig = int(spec["max_orig_words"])
            n_orig = word_count(orig_mid)
            if not (1 <= n_orig <= max_orig):
                problems.append(f"op {op} original span must be 1-{max_orig} words, got {n_orig}")
        if "max_edit_words" in spec:
            max_edit = int(spec["max_edit_words"])
            n_edit = word_count(edit_mid)
            if not (1 <= n_edit <= max_edit):
                problems.append(f"op {op} edited span must be 1-{max_edit} words, got {n_edit}")
    return problems


def validate_edited_sentence(
    original_sentence: str, edited_sentence: Any, op: str | None = None, *, enforce_qc: bool = True,
) -> tuple[bool, list[str], dict[str, Any] | None]:
    """Validate one LLM edit. Returns (ok, problems, diff_info).

    Two-argument calls stay backward compatible (basic single-edit validation); when `op` is given
    (as `validate_llm_perturb_payload` does) per-op MetaDocEval Levenshtein thresholds and edit-shape
    constraints are enforced and QC metadata is returned.
    """
    problems: list[str] = []
    if op is not None and op not in LLM_OPS:
        return False, [f"unknown op {op!r}"], None
    if not isinstance(edited_sentence, str) or not edited_sentence.strip():
        return False, ["edited_sentence missing/empty"], None
    edited = edited_sentence.strip()
    orig = original_sentence.strip()
    spec = LLM_OPS.get(op) if op else None
    if edited == orig:
        problems.append("edited_sentence equals the original sentence")
    if "\n" in edited or "\r" in edited:
        problems.append("edited_sentence contains a line break")
    sim = difflib.SequenceMatcher(None, orig, edited, autojunk=False).ratio()
    if sim < _SIMILARITY_MIN:
        problems.append(f"similarity too low ({sim:.2f} < {_SIMILARITY_MIN}) — looks like a rewrite")
    new_bracket = False
    for ch in _BRACKET_CHARS:
        if edited.count(ch) > orig.count(ch):
            new_bracket = True
            problems.append(f"new bracket/mask character inserted: {ch!r}")
    # token count sanity: single-edit ops should not blow up or shrink the sentence drastically
    edited_words = len(edited.split())
    if edited_words == 0:
        problems.append("edited sentence has no words")
    o_s, o_e, e_s, e_e = single_edit_region(orig, edited)
    orig_mid, edit_mid = orig[o_s:o_e], edited[e_s:e_e]
    # Minimal (pre-word-boundary-expansion) changed region determines edit shape/word counts, so a pure
    # deletion at the start/end of a sentence or a word-final deletion is still classified as deletion.
    pref = 0
    while pref < len(orig) and pref < len(edited) and orig[pref] == edited[pref]:
        pref += 1
    suf = 0
    while suf < (len(orig) - pref) and suf < (len(edited) - pref) and orig[len(orig) - 1 - suf] == edited[len(edited) - 1 - suf]:
        suf += 1
    shape_orig_mid = orig[pref:len(orig) - suf]
    shape_edit_mid = edited[pref:len(edited) - suf]
    if not edit_mid and not orig_mid:
        problems.append("no changed region found")
    length_ok = edited_words <= 3 * max(1, len(orig.split())) + 5
    if not length_ok:
        problems.append("edited sentence is implausibly long")
    lev_raw = levenshtein_ratio(orig, edited)
    lev = round(lev_raw, 6)
    threshold = float(spec["max_levenshtein_ratio"]) if spec else None
    shape = _edit_shape(shape_orig_mid, shape_edit_mid)
    shape_problems: list[str] = []
    if edited != orig:
        hunks = find_edit_hunks(orig, edited)
        if len(hunks) > 1 and enforce_qc:
            problems.append(
                f"multiple disjoint edit hunks ({len(hunks)} changes separated by alphanumeric text); "
                "only ONE contiguous edit region is allowed"
            )
        single_hunk = len(hunks) <= 1
    else:
        hunks = []
        single_hunk = False
    if spec is not None and enforce_qc:
        if threshold is not None and lev_raw > threshold + 1e-12:
            problems.append(f"levenshtein ratio too high ({lev:.4f} > {threshold:.2f}) for {op}")
        shape_problems = _check_op_shape(str(op), shape_orig_mid, shape_edit_mid, shape)
        problems.extend(shape_problems)
    qc_checks = {
        "edited_differs": edited != orig,
        "single_line": "\n" not in edited and "\r" not in edited,
        "brackets_ok": not new_bracket,
        "nonempty_words": edited_words > 0,
        "length_ok": length_ok,
        "single_edit_region": bool(edit_mid or orig_mid),
        "single_hunk": single_hunk,
        "hunk_count": len(hunks),
        "similarity_ok": sim >= _SIMILARITY_MIN,
        "levenshtein_ok": (lev_raw <= threshold + 1e-12) if threshold is not None else True,
        "edit_shape": shape,
        "expected_edit_shape": (str(spec.get("edit_shape") or "any") if spec else None),
        "shape_ok": (not shape_problems) if (spec is not None and enforce_qc) else (
            shape in ("insertion", "deletion", "replacement")
        ),
        "op_shape_enforced": bool(spec is not None and enforce_qc),
    }
    info = {
        "similarity": round(sim, 4),
        "levenshtein_ratio": lev,
        "max_levenshtein_ratio": threshold,
        "sentence_words": word_count(orig),
        "edit_shape": shape,
        "shape_orig_mid": shape_orig_mid, "shape_edit_mid": shape_edit_mid,
        "qc_checks": qc_checks,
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

PERTURB_VERIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "valid": {"type": "boolean"},
        "reason": {"type": ["string", "null"]},
    },
    "required": ["valid", "reason"],
    "additionalProperties": False,
}

# Prompt v2 adds structured severity evidence to generation and structured check verdicts to the
# verifier. The v1 schemas above stay untouched for legacy replay/validation compatibility.
PERTURB_V2_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "edited_sentence": {"type": ["string", "null"]},
        "note": {"type": ["string", "null"]},
        "severity_score": {"type": ["integer", "null"]},
        "semantic_effect": {"type": ["string", "null"]},
        "skip": {"type": "boolean"},
        "reason": {"type": ["string", "null"]},
    },
    "required": ["edited_sentence", "note", "severity_score", "semantic_effect", "skip", "reason"],
    "additionalProperties": False,
}

PERTURB_VERIFY_V2_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "valid": {"type": "boolean"},
        "reason": {"type": "string"},
        "type_ok": {"type": "boolean"},
        "severity_ok": {"type": "boolean"},
        "naturalness_ok": {"type": "boolean"},
        "severity_score": {"type": "integer"},
    },
    "required": ["valid", "reason", "type_ok", "severity_ok", "naturalness_ok", "severity_score"],
    "additionalProperties": False,
}


def _normalize_context_items(context: Any) -> list[str]:
    """Normalize optional context (list[str], str, or {'before': [...], 'after': [...]}) to strings."""
    if context is None:
        return []
    if isinstance(context, str):
        return [context.strip()] if context.strip() else []
    if isinstance(context, dict):
        items: list[str] = []
        for key in ("before", "after", "sentences", "context"):
            val = context.get(key)
            if isinstance(val, str):
                val = [val]
            if isinstance(val, (list, tuple)):
                items.extend(str(x).strip() for x in val if str(x).strip())
        return items
    if isinstance(context, (list, tuple)):
        return [str(x).strip() for x in context if str(x).strip()]
    return [str(context).strip()] if str(context).strip() else []


def _context_block(tgt_lang: str, context: Any) -> str:
    items = _normalize_context_items(context)
    if not items:
        return ""
    lines = [f"Target-language context ({lang_name(tgt_lang)}, context only — do not edit):"]
    lines.extend(f"- {item}" for item in items)
    return "\n".join(lines) + "\n\n"


def _op_constraint_text(op: str) -> str:
    spec = LLM_OPS[op]
    shape = str(spec.get("edit_shape") or "any")
    if shape == "insertion":
        detail = f"insert 1-{int(spec.get('max_added_words', 5))} word(s) only (pure insertion)"
    elif shape == "deletion":
        detail = f"delete 1-{int(spec.get('max_removed_words', 8))} word(s) only (pure deletion)"
    elif shape == "replacement":
        detail = "replace a non-empty span with a non-empty span (replacement only"
        if "max_orig_words" in spec or "max_edit_words" in spec:
            detail += f"; original 1-{int(spec.get('max_orig_words', 4))} words and edited 1-{int(spec.get('max_edit_words', 4))} words"
        detail += ")"
    else:
        detail = "one insertion, deletion or replacement"
    max_ratio = float(spec["max_levenshtein_ratio"])
    return f"{detail}; character Levenshtein ratio must stay <= {max_ratio:.2f}"


def _v2_op_guidance_lines(op: str, tgt_lang: str) -> str:
    spec = LLM_OPS[op]
    score = min_severity_score_for_op(op)
    score_rule = "must be 5 (critical)" if score == 5 else "must be 4 or 5 (major)"
    lines = [
        f"Requested error: {op} — {spec['description']}",
        f"Prompt-v2 instruction: {spec.get('v2_instruction') or spec['instruction']}",
        f"Prompt-v2 avoid: {spec.get('v2_avoid') or 'weak, style-only or unrelated edits.'}",
        f"Positive example (illustrative English; realize the edit naturally in {lang_name(tgt_lang)}): "
        f"{spec.get('v2_example_good') or ''}",
        f"Weak edit to avoid (illustrative): {spec.get('v2_example_weak') or ''}",
        f"Requested MQM severity label: {spec['severity']} — severity_score {score_rule}.",
        f"Deterministic constraint: {_op_constraint_text(op)}.",
    ]
    return "\n".join(lines)


def build_perturb_system_prompt(
    src_lang: str, tgt_lang: str, prompt_version: str = PERTURB_PROMPT_VERSION_V1,
) -> str:
    if is_v2_prompt_version(prompt_version):
        return _build_perturb_v2_system_prompt(src_lang, tgt_lang)
    if src_lang == tgt_lang:
        role = (
            f"You are a professional {lang_name(tgt_lang)} linguist and target-language editor. "
            "You receive ONE target-language sentence from a published human-written text (plus optional "
            "surrounding target-language context)."
        )
    else:
        role = (
            f"You are a professional linguist and {lang_name(src_lang)}->{lang_name(tgt_lang)} translation "
            "post-editor. You receive ONE target-language sentence from a published human post-edited "
            "translation (plus optional surrounding target-language context)."
        )
    return (
        f"{role} Edit the target-language sentence only: introduce exactly ONE requested error using one "
        "minimal contiguous edit, and keep everything else verbatim. Preserve names, numbers and units "
        "unless the requested operation explicitly targets them. The edited sentence must remain grammatical "
        "and natural in isolation and faithful to the original meaning apart from the requested error. Do not "
        "edit the context. Return a single JSON object only with no explanation."
    )


def _build_perturb_v2_system_prompt(src_lang: str, tgt_lang: str) -> str:
    if src_lang == tgt_lang:
        role = (
            f"You are a professional {lang_name(tgt_lang)} linguist and target-language editor. "
            "You receive ONE target-language sentence from a published human-written text (plus optional "
            "surrounding target-language context)."
        )
    else:
        role = (
            f"You are a professional linguist and {lang_name(src_lang)}->{lang_name(tgt_lang)} translation "
            "post-editor. You receive ONE target-language sentence from a published human post-edited "
            "translation (plus optional surrounding target-language context)."
        )
    return (
        f"{role}\n\n"
        "SEVERE SEMANTIC PERTURBATION — prompt v2\n"
        "Introduce exactly ONE requested error using one minimal contiguous edit. ONLY major or critical "
        "meaning-changing errors are acceptable. A weak edit is a failure: reject it and return skip instead "
        "of forcing an edit.\n\n"
        "Severity rubric (1–5):\n"
        "- 5 = critical: reverses truth/polarity, changes a number, unit, date or named entity, or introduces "
        "a false claim.\n"
        "- 4 = major: substantive proposition, relation or scope error that clearly changes what the sentence "
        "asserts.\n"
        "- 1–3 = minor: punctuation, grammar, style/register, near-synonym or weak word-choice differences "
        "that do not clearly change the asserted meaning. NEVER return an edit scored 1–3.\n\n"
        "Non-negotiable rules:\n"
        "1. Edit the target-language sentence only; apply ONE minimal contiguous edit and keep every other "
        "character verbatim. Do not edit the context.\n"
        f"2. Natural target-language realization: the result must be fluent, grammatical and idiomatic "
        f"{lang_name(tgt_lang)} in isolation. No English glosses, transliteration, markup, placeholders, "
        "brackets, explanations or line breaks.\n"
        "3. No weak or non-semantic edits: NO punctuation-only changes; NO pro-drop subject deletion; NO "
        "near-synonym, register, style, tense/aspect or function-word swaps; NO neutral, hedging or filler "
        "insertions; NO edits that leave the truth of the claim essentially unchanged.\n"
        "4. Preserve names, numbers, units and dates unless the requested operation explicitly targets them.\n"
        "5. Reject weak edits rather than force them: if no major/critical error of the requested type exists "
        "in the sentence, return skip=true with a short reason.\n"
        "6. Structured severity evidence is required on every non-skip edit: severity_score (integer 1–5; 5 "
        "for critical ops, 4 or 5 for major ops) and semantic_effect (concise phrase/sentence stating how the "
        "asserted meaning becomes false or materially different), plus a short note.\n\n"
        "Return a single JSON object only, with no explanation outside it."
    )


def build_perturb_user_prompt(
    op: str, target_sentence: str, tgt_lang: str, *, context: Any = None,
    prompt_version: str = PERTURB_PROMPT_VERSION_V1,
) -> str:
    spec = LLM_OPS[op]
    context_text = _context_block(tgt_lang, context)
    if is_v2_prompt_version(prompt_version):
        if op not in LLM_V2_OPS:
            raise ValueError(f"prompt version {PERTURB_PROMPT_VERSION_V2!r} has no v2 instructions for op {op!r}")
        guidance = _v2_op_guidance_lines(op, tgt_lang)
        return f"""{context_text}Target sentence ({lang_name(tgt_lang)}): "{target_sentence}"

{guidance}

Rules:
- Edit the target sentence only; the context is context only — do not edit it.
- Apply ONE minimal contiguous edit; keep everything else in the target sentence verbatim.
- Output must be natural, grammatical {lang_name(tgt_lang)}, single line, non-empty and different from the target sentence.
- Target only a major or critical meaning-changing error as defined in the prompt-v2 rubric. If the best edit
  would be punctuation-only, grammar/style-only, a near-synonym/register swap, a pro-drop subject deletion,
  a neutral hedge/filler, or would leave the claim essentially unchanged, return skip=true with a clear reason.
- Never add English glosses, transliteration, markup, placeholders, brackets or explanations; never translate
  or paraphrase the whole sentence.

Return JSON object: {{"edited_sentence": "<full edited sentence or null>", "note": "<short note on what you changed or null>", "severity_score": <integer 1-5 or null>, "semantic_effect": "<how the asserted meaning changes or null>", "skip": false, "reason": null}}
or, if no major/critical error is possible: {{"edited_sentence": null, "note": null, "severity_score": null, "semantic_effect": null, "skip": true, "reason": "<why>"}}"""
    return f"""{context_text}Target sentence ({lang_name(tgt_lang)}): "{target_sentence}"

Requested error to introduce: {op} — {spec['description']}.
Instruction: {spec['instruction']}
Deterministic constraint: {_op_constraint_text(op)}.
The edited sentence will be labelled as MQM {spec['category']}/{spec['subcategory']} ({spec['severity']}).

Rules:
- Edit the target sentence only; the context is context only — do not edit it.
- Apply only the requested error, as exactly ONE minimal contiguous edit; keep everything else in the target sentence verbatim.
- Preserve names, numbers, units and punctuation unless the operation explicitly targets them.
- The result must remain in {lang_name(tgt_lang)}, be grammatical and natural in isolation, remain faithful in meaning apart from the requested error, be a single line (no line breaks), non-empty and different from the target sentence.
- Return skip rather than force an edit: if there is no valid locus in this sentence, if the requested error would require multiple edits, or if the result would be unnatural, return skip=true with a clear reason.

Return JSON object: {{"edited_sentence": "<full edited sentence or null>", "note": "<short note on what you changed or null>", "skip": false, "reason": null}}
or, if inapplicable: {{"edited_sentence": null, "note": null, "skip": true, "reason": "<why>"}}"""


def build_perturb_verify_system_prompt(
    tgt_lang: str | None = None, prompt_version: str = PERTURB_VERIFY_PROMPT_VERSION,
) -> str:
    lang_txt = f" in {lang_name(tgt_lang)}" if tgt_lang else ""
    if is_v2_verify_prompt_version(prompt_version) or is_v2_prompt_version(prompt_version):
        return (
            "You are an independent professional linguist and language-quality verifier for SEVERE SEMANTIC "
            f"PERTURBATION (prompt v2), checking one original sentence{lang_txt}, the requested single-edit "
            "operation, optional surrounding context, and the edited sentence. Judge independently and strictly:\n"
            "- type_ok: exactly ONE minimal contiguous edit was made with no unrelated drift; the requested "
            "operation was actually introduced (v2 definitions: e.g. plausible_insert must add a substantive "
            "false condition/claim, never a negation/polarity/restrictive particle or neutral filler; "
            "mask_infill must clearly change meaning, not an antonym/weak synonym; omit_ne must delete a real "
            "named entity, not a common word or pro-drop subject; antonym/negation/num_swap/unit_substitution/"
            "modality_change must produce the requested semantic change).\n"
            "- severity_ok: the edit is a MAJOR or CRITICAL meaning-changing error: critical (score 5) reverses "
            "truth/polarity, changes a number/unit/date/entity, or introduces a false claim; major (score 4) is "
            "a substantive proposition/relation/scope error. Reject punctuation-only, grammar/style/register/"
            "near-synonym edits and any weak edit scored 1-3. Critical ops require severity_score 5; major ops "
            "require severity_score 4 or 5.\n"
            "- naturalness_ok: the edited sentence is natural, grammatical and idiomatic in the target language, "
            "single line, with no English gloss, markup, brackets, placeholders or explanation; the context was "
            "not edited; names/numbers/units are preserved unless the operation explicitly targets them.\n"
            "Set valid=true ONLY if type_ok, severity_ok and naturalness_ok are ALL true; otherwise valid=false. "
            "You MUST provide a concise non-empty reason for BOTH valid=true and valid=false (explain what "
            "passed or which check failed). Return a single JSON object only with keys valid, reason, type_ok, "
            "severity_ok, naturalness_ok, severity_score; no text outside it."
        )
    return (
        "You are an independent professional linguist and language-quality verifier. "
        f"You receive one original sentence{lang_txt}, the requested single-edit perturbation "
        "type/instruction, optional surrounding context, and the edited sentence. Independently "
        "check that: (1) exactly the requested single contiguous edit was made; (2) there is no unrelated drift "
        "(everything else is preserved verbatim); (3) the target language, grammar and naturalness are maintained; "
        "(4) names, numbers, units and overall meaning are preserved except for the intended error; and (5) there is "
        "no added explanation, comment, markup or line break. Return valid=false with a concise reason if any check "
        "fails (including if the requested error is not clearly introduced or the result is unnatural); otherwise "
        "valid=true. Return a single JSON object only, with no explanation outside it."
    )


def build_perturb_verify_user_prompt(
    op: str, original_sentence: str, edited_sentence: str, tgt_lang: str, *, context: Any = None,
    prompt_version: str = PERTURB_VERIFY_PROMPT_VERSION,
) -> str:
    spec = LLM_OPS[op]
    context_text = _context_block(tgt_lang, context)
    if is_v2_verify_prompt_version(prompt_version) or is_v2_prompt_version(prompt_version):
        if op not in LLM_V2_OPS:
            raise ValueError(f"prompt version {PERTURB_VERIFY_PROMPT_VERSION_V2!r} has no v2 instructions for op {op!r}")
        guidance = _v2_op_guidance_lines(op, tgt_lang)
        return f"""{context_text}Target language: {lang_name(tgt_lang)}
{guidance}

Original sentence ({lang_name(tgt_lang)}): "{original_sentence}"
Edited sentence ({lang_name(tgt_lang)}): "{edited_sentence}"

Verify independently:
- type_ok: exactly ONE minimal contiguous edit, no other drift; the requested op is genuinely introduced per
  its prompt-v2 instruction and avoid-list (not punctuation-only, not pro-drop subject deletion, not a
  near-synonym/register/style swap, not a neutral/polarity/restrictive plausible_insert, not a weak/unrelated
  mask_infill, omit_ne deletes a real named entity).
- severity_ok: major/critical meaning change (smallest accepted severity_score 5 for critical ops, 4 for major
  ops; scores 1-3 are weak and MUST be rejected); the sentence's asserted meaning must become false or
  substantively different, not merely more awkward or stylistically different.
- naturalness_ok: edited sentence is natural, grammatical, idiomatic {lang_name(tgt_lang)}, single line, no
  English gloss/markup/brackets/placeholders/explanation; the context is context only; names/numbers/units are
  preserved unless the operation explicitly targets them.

Set valid=true only if type_ok AND severity_ok AND naturalness_ok are all true; otherwise valid=false. Always
write a concise non-empty reason (for valid=true AND valid=false). Return JSON object:
{{"valid": true, "reason": "<why it passes>", "type_ok": true, "severity_ok": true, "naturalness_ok": true, "severity_score": 5}}
or: {{"valid": false, "reason": "<which check failed and why>", "type_ok": false, "severity_ok": false, "naturalness_ok": true, "severity_score": 2}}"""
    return f"""{context_text}Target language: {lang_name(tgt_lang)}
Requested edit: {op} — {spec['description']}.
Instruction: {spec['instruction']}

Original sentence ({lang_name(tgt_lang)}): "{original_sentence}"
Edited sentence ({lang_name(tgt_lang)}): "{edited_sentence}"

Checks:
- Exactly the requested single contiguous edit was made, with no other edits or unrelated drift.
- The edited sentence remains in {lang_name(tgt_lang)}, and is grammatical and natural.
- Names, numbers, units and meaning are preserved except for the intended requested error.
- The requested error type is actually introduced; no explanation/markup/line break was added.
- The context (if any) is context only — do not edit or judge it as modified.

Return JSON object: {{"valid": true, "reason": null}} if all checks pass
or: {{"valid": false, "reason": "<short reason why it fails>"}}"""


def select_sentence_context(
    target_text: str, target_sentence: str, *, max_neighbors: int = 2,
) -> dict[str, list[str]]:
    """Deterministic context window: up to max_neighbors prose sentences on each side of target_sentence."""
    texts = [s.text for s in legacy_prose_sentences(target_text, min_words=1)]
    if target_sentence in texts:
        idx = texts.index(target_sentence)
    else:
        texts = [s.text for s in split_sentences(target_text)]
        if target_sentence not in texts:
            return {"before": [], "after": []}
        idx = texts.index(target_sentence)
    before = texts[max(0, idx - max_neighbors):idx]
    after = texts[idx + 1:idx + 1 + max_neighbors]
    return {"before": list(before), "after": list(after)}


def select_op_sentences(
    target_text: str, ops: list[str], seed: int, doc_id: str, *, min_words: int = 10, max_words: int = 40
) -> dict[str, str | None]:
    """Deterministically pick one unique prose sentence per op (different ops rotate through the list)."""
    rng = random.Random(f"{seed}:{doc_id}:llm_perturb")
    sents = legacy_prose_sentences(target_text, min_words=8)
    seen = Counter(s.text for s in sents)
    uniq = [s for s in sents if seen[s.text] == 1 and target_text.count(s.text) == 1]
    uniq = [s for s in uniq if min_words <= len(s.text.split()) <= max_words]
    order = uniq[:]
    rng.shuffle(order)
    if not order:
        return {op: None for op in ops}
    return {op: order[i % len(order)].text for i, op in enumerate(ops)}


def _validate_v2_severity_evidence(op: str, payload: dict[str, Any]) -> tuple[bool, list[str], dict[str, Any]]:
    """Validate prompt-v2 structured severity evidence (score 1-5 + semantic_effect)."""
    problems: list[str] = []
    score = payload.get("severity_score")
    if not isinstance(score, int) or isinstance(score, bool) or not (1 <= score <= 5):
        problems.append(f"v2 requires integer severity_score 1-5, got {score!r}")
        score = None
    else:
        min_score = min_severity_score_for_op(op)
        if score < min_score:
            problems.append(
                f"v2 rejects weak/minor edit for {op}: severity_score {score} < required {min_score} "
                f"({LLM_OPS[op]['severity']} minimum; 1-3 style/grammar-only edits are not allowed)"
            )
    effect = payload.get("semantic_effect")
    if not isinstance(effect, str) or not effect.strip():
        problems.append("v2 requires a non-empty semantic_effect describing how the meaning changes")
        effect_norm = ""
    else:
        effect_norm = effect.strip()[:500]
    out: dict[str, Any] = {}
    if score is not None:
        out["severity_score"] = int(score)
    if effect_norm:
        out["semantic_effect"] = effect_norm
    return len(problems) == 0, problems, out


def validate_llm_perturb_payload(
    op: str, orig_sentence: str, payload: dict[str, Any], *, enforce_qc: bool = True,
    prompt_version: str = PERTURB_PROMPT_VERSION_V1,
) -> tuple[bool, Any, dict[str, Any]]:
    """Validate a perturber JSON payload. For backend validators use (ok, problems).

    Returns QC metadata in `info` (`similarity`, `levenshtein_ratio`, `max_levenshtein_ratio`,
    `sentence_words`, `edit_shape`, `qc_checks`, ...). `enforce_qc=False` is only for legacy replay of
    rows created before the MetaDocEval-inspired shape/threshold/single-hunk QC existed (classic/anchored
    archived replay compatibility); the triplet tier always enforces it. For prompt v2
    (`prompt_version=perturb-v2-severe`) the payload must additionally carry a major/critical
    `severity_score` and a non-empty `semantic_effect`; prompt v1 behavior is unchanged.
    """
    if op not in LLM_OPS:
        return False, [f"unknown op {op!r}"], {}
    if not isinstance(payload, dict):
        return False, ["payload is not a JSON object"], {}
    v2 = is_v2_prompt_version(prompt_version)
    if v2 and op not in LLM_V2_OPS:
        return False, [f"prompt version {PERTURB_PROMPT_VERSION_V2!r} does not support op {op!r}"], {}
    if payload.get("skip") is True:
        reason = str(payload.get("reason") or "").strip()
        if not reason:
            return False, ["skip=true requires a non-empty reason"], {"skip": True}
        if payload.get("edited_sentence"):
            return False, ["skip=true must not include an edited_sentence"], {"skip": True}
        return True, [], {"skip": True, "reason": reason[:300]}
    ok, problems, info = validate_edited_sentence(
        orig_sentence, payload.get("edited_sentence"), op=op, enforce_qc=enforce_qc,
    )
    if not ok:
        return False, problems, {"skip": False}
    out = dict(info or {})
    out.update({"skip": False, "edited_sentence": str(payload.get("edited_sentence")).strip(),
                "note": str(payload.get("note") or "")[:500]})
    if v2:
        ok_sev, sev_problems, sev_info = _validate_v2_severity_evidence(op, payload)
        if not ok_sev:
            return False, sev_problems, {"skip": False}
        out.update(sev_info)
    return True, [], out


def validate_perturb_verify_payload(
    payload: Any, *, prompt_version: str = PERTURB_VERIFY_PROMPT_VERSION, op: str | None = None,
) -> tuple[bool, Any, dict[str, Any]]:
    """Validate the second-pass verifier JSON payload.

    v1 (`perturb-verify-v1`): {"valid": bool, "reason": str|null}; valid=false requires a non-empty
    reason (legacy compatibility). v2 (`perturb-verify-v2`): requires a NON-EMPTY reason for BOTH
    valid=true and valid=false, plus structured type_ok/severity_ok/naturalness_ok/severity_score
    verdicts; valid=true is only accepted when all three checks pass and the score meets the op's
    major/critical minimum, so type/severity/naturalness failures reject the candidate.
    """
    v2 = is_v2_verify_prompt_version(prompt_version) or is_v2_prompt_version(prompt_version)
    if not isinstance(payload, dict):
        return False, ["verifier payload is not a JSON object"], {}
    valid = payload.get("valid")
    if not isinstance(valid, bool):
        return False, [f"verifier valid must be a boolean, got {valid!r}"], {}
    if "reason" not in payload:
        return False, ["verifier reason missing"], {}
    reason = payload.get("reason")
    if reason is None:
        reason = ""
    if not isinstance(reason, str):
        return False, ["verifier reason must be a string or null"], {}
    if v2:
        problems: list[str] = []
        if not reason.strip():
            problems.append("verifier v2 requires a non-empty reason for both valid=true and valid=false")
        flags: dict[str, bool] = {}
        for key in ("type_ok", "severity_ok", "naturalness_ok"):
            val = payload.get(key)
            if not isinstance(val, bool):
                problems.append(f"verifier v2 requires boolean {key}, got {val!r}")
            else:
                flags[key] = val
        score = payload.get("severity_score")
        if not isinstance(score, int) or isinstance(score, bool) or not (1 <= score <= 5):
            problems.append(f"verifier v2 requires integer severity_score 1-5, got {score!r}")
            score = None
        if problems:
            return False, problems, {}
        assert score is not None
        min_score = min_severity_score_for_op(op) if op in LLM_OPS else 4
        all_ok = all(flags.values())
        if valid:
            if not all_ok:
                problems.append(
                    "verifier v2 valid=true inconsistent with failed check(s): "
                    + ", ".join(k for k, v in flags.items() if not v)
                )
            if score < min_score:
                problems.append(
                    f"verifier v2 rejects valid=true with severity_score {score} < required {min_score}"
                )
            if problems:
                return False, problems, {}
        else:
            if all_ok and score >= min_score:
                problems.append(
                    "verifier v2 valid=false inconsistent with all checks true and sufficient severity_score"
                )
                return False, problems, {}
        return True, [], {
            "valid": valid, "reason": reason.strip()[:500],
            "type_ok": flags["type_ok"], "severity_ok": flags["severity_ok"],
            "naturalness_ok": flags["naturalness_ok"], "severity_score": int(score),
        }
    if not valid and not reason.strip():
        return False, ["verifier valid=false requires a non-empty reason"], {}
    return True, [], {"valid": valid, "reason": reason[:500]}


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
