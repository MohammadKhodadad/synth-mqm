# Perturbation taxonomy — what the literature adds, and what we have implemented

Research notes for the perturbation catalogue of synth-mqm. Checked 2026-12-16.
**Companion deep-dive:** `05-perturbation-methods-and-prompts.md` documents the exact algorithms, models, decoding parameters, validators and verbatim prompts from each original paper + official code repo (DEMETR, SMAUG, xCOMET, MetricX-24, MQMQE/CBSQE/DCSQE, InstructScore).
Sources: DEMETR (Karpinska et al., EMNLP 2022), SMAUG (Alves et al., WMT 2022), xCOMET (Guerreiro et al., TACL 2024), MetricX-24 (Juraska et al., WMT 2024), plus synthetic-QE generation families (MQMQE, DCSQE, InstructScore) for generation methods.

**Status summary:** 15 deterministic, language-agnostic ops are implemented in `synth_mqm/perturb.py` (9 from the first pilot batch + 6 added in batch 2). They cover typography/spelling, punctuation, lexical/entity/number corruption, repetition/duplication, omission/truncation, untranslated fragments and unrelated insertions. The remaining DEMETR/SMAUG phenomena are grammar/morphology/lexical-semantics edits (negation, antonym, hypernym, gender pronoun, tense/aspect, case, preposition/article, part-of-speech shift, clause/subject omission, mask in-fill) that need language-aware models or an LLM "perturber" — planned as batch 3.

---

## 1. DEMETR — 35 MQM-aligned perturbations with severities

Karpinska et al. (EMNLP 2022), `marzenakrp/demetr` (MIT). 31K English examples translated from 10 source languages; perturbations are minimal pairs of a machine translation, labelled with category + severity per the MQM schema. The table below is the paper's Table 1 mapped to our inventory.

| DEMETR # | DEMETR category | Perturbation | DEMETR severity | Our coverage today | Notes / mapping |
|---:|---|---|---|---|---|
| 1 | accuracy | word repetition (twice) | minor | `span_repeat` (3×) | ours repeats a 2–4 word span 3 times; mapped to accuracy/addition major |
| 2 | accuracy | word repetition (four times) | minor | `span_repeat` | same |
| 3 | accuracy | too general word (undertranslation / hypernym) | major | **planned** (LLM / WordNet-style) | needs lexical resource or LLM |
| 4 | accuracy | untranslated word (codemix) | major | `untranslated_insert` ✓ | ours inserts a 3–7 word source-language chunk at a sentence boundary; a word-level replace is planned |
| 5 | accuracy | omitted prepositional phrase | major | partial: `parenthetical_delete`, `sentence_truncate` | dropping parentheticals/final clauses covers some omission cases; PP-specific drop needs parsing |
| 6 | accuracy | incorrect word added | critical | `span_repeat`, `sentence_duplicate`, `unrelated_insert` | addition family covered in three forms |
| 7 | accuracy | change to antonym | critical | **planned** (LLM / thesaurus) | |
| 8 | accuracy | change to negation | critical | **planned** (LLM; SMAUG `transf-neg`) | key missing high-severity op; language-specific |
| 9 | accuracy | replaced named entity | critical | `ne_swap` ✓ (mapped **major**) | DEMETR says critical; we use major for localized content errors by default — adjustable in one table (see §5) |
| 10 | accuracy | incorrect numeric | critical | `num_swap` ✓ (mapped **major**) | same severity note; skips citations/URLs |
| 11 | accuracy | incorrect gender pronoun | critical | **planned** (LLM) | language-dependent |
| 12 | fluency | omitted conjunction | minor | **planned** (LLM / parser) | |
| 13 | fluency | part of speech shift | minor | **planned** (LLM / tagger + inflection) | |
| 14 | fluency | switched word order (word swap) | minor | `word_swap` ✓ | mapped to fluency/grammar minor |
| 15 | fluency | incorrect case (pronouns) | minor | **planned** (LLM; relevant for Icelandic) | |
| 16 | fluency | incorrect preposition or article | minor-major | **planned** (LLM) | |
| 17 | fluency | incorrect tense | major | **planned** (LLM) | |
| 18 | fluency | incorrect aspect | major | **planned** (LLM) | |
| 19 | fluency | change to interrogative | major | **planned** (LLM) | |
| 20 | mixed | omitted adj/adv | minor-major | partial: `word_drop` (any long word) | |
| 21 | mixed | omitted content verb | critical | partial: `word_drop` (mapped major) | DEMETR critical vs our major |
| 22 | mixed | omitted noun | critical | partial: `word_drop` | same |
| 23 | mixed | omitted subject | critical | **planned** (LLM) | |
| 24 | mixed | omitted named entity | critical | **planned** (LLM / source alignment) | |
| 25 | typography | misspelled word | minor | `char_typo` ✓ (transposition) | mapped to fluency/spelling minor |
| 26 | typography | deleted character | minor | `char_typo` ✓ (deletion) | mapped to fluency/spelling minor |
| 27 | typography | omitted final punctuation | minor | `punct_delete` ✓ | weight 0.1 under WMT minor Fluency/Punctuation rule |
| 28 | typography | added punctuation | minor | `punct_add` ✓ | duplicates an existing comma; weight 0.1 |
| 29 | typography | tokenized sentence | minor | **planned** (trivial deterministic) | e.g. space every token / split punctuation |
| 30 | typography | lowercased sentence | minor | `case_error` ✓ | sentence-initial capital → lowercase; mapped fluency/spelling minor |
| 31 | typography | first word lowercased | minor | `case_error` ✓ | same |
| 32 | baseline | empty string | base | **planned** (doc-level stress variant) | MetricX uses score 25 |
| 33 | baseline | unrelated translation | base | partial: `unrelated_insert` ✓ | ours inserts an unrelated sentence from another doc (detached hallucination) instead of replacing the whole doc |
| 34 | baseline | shuffled words | base | **planned** (trivial deterministic) | |
| 35 | baseline | reference as translation | base | n/a | no external reference in our setup; PE target itself plays this role (score 0) |

---

## 2. SMAUG, xCOMET, MetricX — other perturbation families

### SMAUG (Alves et al., WMT 2022; `Unbabel/smaug`, Apache-2.0)
Multilingual sentence augmentation with Stanza NER + mT5 generation and validation filters. Transforms in the package: `transf-swp-ne`, `transf-swp-num`, `transf-swp-poisson-span`, `transf-neg`, `transf-ins-text`, `transf-del-punct-span`. Phenomena used in the WMT22 challenge set: deviation in named entities (NE), numbers (NUM), meaning (MEAN / mask in-fill), insertion of content (INS), removal of content (DEL). xCOMET's stress test uses addition of text, negation errors, mask in-filling, named entity errors, number errors.

| SMAUG transform / phenomenon | Our coverage | Notes |
|---|---|---|
| `transf-swp-ne` (NE swapped for a plausible new entity, mT5) | `ne_swap` ✓ (deterministic: another entity from the doc/pool) | mT5 version gives more plausible replacements; planned if torch/mT5 available |
| `transf-swp-num` (number replaced, mT5) | `num_swap` ✓ (one digit mutated) | same |
| `transf-swp-poisson-span` / mask in-fill (mask a span, regenerate fluently) | **planned** (mT5 mask in-fill or LLM) | produces fluent meaning-change errors; cannot be done deterministically |
| `transf-neg` (negation flip) | **planned** (LLM; language-specific) | high-value missing op |
| `transf-ins-text` (insert generated content) | `unrelated_insert`, `span_repeat`, `sentence_duplicate` ✓ | generated-but-plausible insert is planned |
| `transf-del-punct-span` (delete punctuation) | `punct_delete` ✓ | |
| DEL / removal of content | `sentence_delete`, `parenthetical_delete`, `word_drop`, `sentence_truncate` ✓ | |

### xCOMET (Guerreiro et al., TACL 2024)
Synthetic training-data pathologies: **detached hallucinations** (replace with a random/unrelated sentence; score 0) and **oscillatory hallucinations** (sample an n-gram, n∈{2,3,4}, and repeat it 1–10 times). Also uses DEMETR (22K), IndicMT, WMT data and MLQE-PE hallucinations in its 194K-sample MQM corpus.

| xCOMET pathology | Our coverage | Notes |
|---|---|---|
| Detached hallucination | `unrelated_insert` ✓ (inserts unrelated sentence from another doc, critical 25) | whole-doc replacement variant planned as doc-level stress case |
| Oscillatory hallucination | `span_repeat` ✓ (2–4 word span repeated 3 times) | could randomise repeat count 2–5 |

### MetricX-24 synthetic failure modes (Juraska et al., WMT 2024)
Table 1 of the paper: failure mode → construction → MQM score (0 best, higher worse).

| MetricX failure mode | Construction | MQM score there | Our coverage |
|---|---|---:|---|
| Empty translation | empty string | 25 | planned doc-level stress variant |
| Gibberish | random words sampled from target-language vocabulary, similar length | 25 | planned doc-level stress variant (cheap: sample words from other docs) |
| Fluent but unrelated translation | arbitrary reference from same language, similar length | 25 | `unrelated_insert` (sentence-level) ✓; whole-doc unrelated planned |
| Undertranslation | remove an arbitrary sentence (multi-sentence) or 20–80% words from the end | 5–25 | `sentence_delete` ✓, `sentence_truncate` ✓ (final clause, 15–55% words), `parenthetical_delete` ✓ |
| Duplication | translation duplicated (or sentence duplicated) | 25 | `sentence_duplicate` ✓, `span_repeat` ✓ |
| Missing punctuation | remove end punctuation | 1 | `punct_delete` ✓ (weight 0.1 under WMT punctuation rule) |
| Reference-matching translation | reference itself | 0 | n/a; DEFAULT = human PE seed is our score-0 anchor |

---

## 3. Batch 2 added to `synth_mqm/perturb.py` (6 new deterministic ops)

All ops edit one locus in the clean DEFAULT text, return exact offsets, and are validated by `apply_perturbation` (`new_text[span_start:span_end] == span_text`, non-empty diff).

| Op | MQM type | Severity / weight | Applicability en→is (21 docs) | Applicability en→cs (12 docs) | Research origin |
|---|---|---|---:|---:|---|
| `char_typo` | fluency/spelling | minor / 1 | 21 | 12 | DEMETR #25 misspelled word, #26 deleted character |
| `punct_add` | fluency/punctuation | minor / 0.1 | 21 | 12 | DEMETR #28 added punctuation |
| `case_error` | fluency/spelling | minor / 1 | 21 | 12 | DEMETR #30 lowercased sentence, #31 first word lowercased |
| `parenthetical_delete` | accuracy/omission | major / 5 | 15 | 8 | DEMETR #5 omitted PP / #20 omitted adj-adv; coverage deletion |
| `word_drop` | accuracy/omission | major / 5 | 21 | 12 | DEMETR #21–#24 omitted content verb/noun/subject/NE |
| `sentence_truncate` | accuracy/omission | major / 5 | 20 | 11 | MetricX undertranslation (words removed from end) |

Batch 1 (unchanged): `num_swap`, `ne_swap`, `punct_delete`, `word_swap`, `span_repeat`, `sentence_duplicate`, `sentence_delete`, `untranslated_insert`, `unrelated_insert` — all applicable to 21/21 (en→is) and 12/12 (en→cs) docs.

Implementation notes:
- New ops are appended at the end of `PERTURBATIONS`, so per-kind RNG seeds of batch-1 candidates are stable across reruns.
- Targets are non-citation, capitalised prose sentences (`_eligible_sents`); `num_swap` works inside eligible sentences only (so citation markers like `[1]` and URLs are skipped).
- `sentence_truncate` cuts at the last top-level punctuation boundary before a clause starter (multilingual relative/conjunction list) so the kept prefix is usually well-formed; `parenthetical_delete` skips year/range-only parentheses.
- Deterministic & language-agnostic: no model dependency.

### Pilot totals after batch 2 (CX dump 2026-12-11)

| | en→is | en→cs |
|---|---:|---:|
| Docs in pilot | 21 | 12 |
| Total candidate rows | 350 | 199 |
| — clean PE (`cx_pe`) | 21 | 12 |
| — raw MT (`cx_mt`, unlabeled proxy) | 21 | 12 |
| — perturbed gold candidates | 308 | 175 |
| Perturbed ops fully applicable | 13 / 15 | 13 / 15 |
| Perturbed ops partially applicable | `parenthetical_delete` 15/21, `sentence_truncate` 20/21 | `parenthetical_delete` 8/12, `sentence_truncate` 11/12 |

---

## 4. What is still missing — batch 3 priorities

1. **LLM "perturber" for grammar/semantics ops** (highest value): one call per (sentence, op) asking for a *single minimal fluent edit* of a specified kind, returning the edited sentence + exact changed span; then verify the span mechanically and diff against the original. Ops: negation flip, antonym, hypernym/too-general word, gender pronoun, tense, aspect, case, preposition/article, part-of-speech shift, interrogative change, omitted conjunction/subject/NE, plausible inserted content, mask in-fill (fluent replacement of a content span). Use prompts with 2–3 few-shot examples per op and validate heavily; mark these as `gold_by_construction` only after validation (the edit span is exact by diff).
2. **SMAUG package** (`pip install unbabel-smaug`; needs Stanza + mT5/torch) for multilingual NER/number swaps and mask in-fill with its own validators; compare its outputs to our deterministic `ne_swap`/`num_swap`.
3. **Trivial typography/stress variants** (cheap deterministic): tokenized sentence, shuffled words, no-punctuation sentence, gibberish doc, empty doc, whole-doc unrelated translation, whole-doc duplication.
4. **Multi-error candidates**: currently every perturbed candidate has exactly 1 error; add candidates with 2–4 mixed-category errors (sampled without replacement) so document scores span a realistic range and the judge learns error aggregation.
5. **Natural error candidates**: raw CX MT is already in the data (unlabeled) — needs the LLM judge tier (GEMBA-MQM V2-style) to turn it into natural-error supervision; optionally derive "worse" variants by reverting PE edits back to MT spans.
6. **Severity calibration**: decide final severity/weights per op (DEMETR critical vs WMT major/minor practice) and encode it in the `PERTURBATIONS` table.

## 5. Severity / weight policy in the pilot

- WMT/Google weights implemented in `scoring.py`: major = 5, critical / non-translation = 25, minor = 1, minor fluency/punctuation = 0.1, neutral = 0.
- DEMETR's severities are recorded in `source_inspiration`; the pilot intentionally maps localized content ops (num/NE) to major (5) and reserves critical (25) for unrelated-sentence insertion. Changing this is a one-field edit in the `PERTURBATIONS` table and a rerun.
- Every error record carries `category`, `subcategory`, `type`, `severity`, `weight`, `span_start`, `span_end`, `span_text`, `original_span_text`, `perturbation`, `source_inspiration`, `note`; doc score rolls up to `penalty_total`, `penalty_per_1k_words`, `raw_quality_score_0_100` (and clipped variant), plus additive WMT-like `-penalty_total`.
- Scores are length-normalised variants stored next to the additive score because WMT-style additive scores scale with document length (see `research/01-mqm-research.md` §2).

## 6. How to add a new operation

In `synth_mqm/perturb.py`:
1. Write `op_<name>(text, rng, ctx) -> Optional[Tuple[str, dict]]` returning `(new_text, error)`. Use `make_error(category, subcategory, severity, span_start, span_end, span_text, perturbation="<name>", original_span_text=..., removed_text=..., note=..., source_inspiration=...)`. `span_text` must equal `new_text[span_start:span_end]` (empty string for pure deletions; offsets at the insertion point).
2. Append an entry to `PERTURBATIONS` (keep order stable to preserve RNG seeds): `fn`, `mqm`, `severity`, `description`, `research`.
3. Rerun the pilot (`python scripts/run_pilot.py --src en --tgt is`, `--src en --tgt cs ...`), check the `report.md` applicability row, and regenerate the reader (`python scripts/make_reader.py --lp en2is`).

## 7. References

- Karpinska, Raj, Thai, Song, Gupta, Iyyer (2022). DEMETR: Diagnosing Evaluation Metrics for Translation. EMNLP 2022. https://aclanthology.org/2022.emnlp-main.649/ ; code/data: https://github.com/marzenakrp/demetr (MIT)
- Alves, Guerreiro, Rei, Farinhas, de Souza, Glushkova, Martins (2022). Robust MT Evaluation with Sentence-level Multilingual Augmentation (SMAUG). WMT 2022. https://aclanthology.org/2022.wmt-1.43/ ; code: https://github.com/Unbabel/smaug (Apache-2.0)
- Guerreiro, Rei, van Stigt, Coheur, Colombo, Martins (2024). xCOMET: Transparent MT Evaluation through Fine-grained Error Detection. TACL 12. https://aclanthology.org/2024.tacl-1.54.pdf
- Juraska, Deutsch, Finkelstein, Freitag (2024). MetricX-24: The Google Submission to the WMT 2024 Metrics Shared Task. https://aclanthology.org/2024.wmt-1.35.pdf (synthetic failure modes: Table 1)
- Geng et al. (2023) MQMQE; Xu et al. (2023) InstructScore; DCSQE (ACL 2025) https://aclanthology.org/2025.acl-long.373.pdf — generation families for synthetic MQM/QE data (mask-and-replace with NMT negatives; LLM error generation with specified severity; reference-guided constrained decoding with separate generator/annotator).
- As Little as Possible, as Much as Necessary (ACL 2022) — coverage/over- and under-translation via constituent deletion. https://aclanthology.org/2022.acl-short.53.pdf
