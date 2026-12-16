# Exact perturbation / synthetic-MQM recipes from the literature (papers + code)

Deep dive into how the original works actually generate their perturbations and synthetic MQM data:
exact algorithms, models, decoding parameters, validators, scoring rules, and verbatim prompts where they exist.
Written for synth-mqm batch-3 design (language-aware perturbations, LLM perturber, stronger validators).

What was inspected: the papers **and** the official repositories (cloned at the commits listed in §8).
Where paper and code disagree, both are reported. If a prompt/script is not published, that is stated explicitly.

---

## 0. At a glance

| Work | Mechanism | Models / tools | Severity / scoring | Verbatim prompts available? | Code |
|---|---|---|---|---|---|
| **DEMETR** (2022) | 35 hand-/rule-/GPT-3-assisted minimal edits of an English MT sentence | Stanza, spaCy, GPT-3 *suggestions*, human freelancers; Google Translate for base MT | MQM-aligned: minor / major / critical / base; no numeric score | **No** (GPT-3 prompt for suggestions not published; many perturbations manual) | `marzenakrp/demetr` — dataset + docs only ("contact us for scripts") |
| **SMAUG** (2022) | 6 transforms: NE swap, number swap, Poisson-span mask-fill, negation, text insertion, punctuation-span deletion | Stanza NER/POS, `google/mt5-large`, Polyjuice (`uw-hai/polyjuice`), `roberta-large-mnli` | No per-error MQM score; transforms produce localized critical/other errors; validators only | **No natural-language prompts**; special-token prompts for Polyjuice and mT5 sentinel masks (documented below) | `Unbabel/smaug` (Apache-2.0) |
| **xCOMET** (2024) | Detached + oscillatory hallucinations for training; SMAUG for stress tests | XLM-R XL/XXL encoder; LaBSE cosine for "semantically similar" unrelated sentence | Word tags {OK, MIN, MAJ, CRIT}; `e(S)=cMIN+5cMAJ+10cCRIT`, `y=(25−e)/25` capped at 0; hallucinations = score 0 | **No prompts** (fine-tuned encoder) | `Unbabel/COMET` (metric code); synthetic-data scripts not public → paper §4.3 + App. A |
| **MetricX-24** (2024) | 7 doc/segment-level synthetic failure modes (empty, gibberish, unrelated, undertranslation, duplication, missing punctuation, reference-match) | mT5-XXL regression model; data sampled from WMT15–22 DA (49 LPs) | Raw MQM 0–25 labels (e.g. empty/unrelated/gibberish 25, duplication 15, missing punct 1, ref-match 0, undertranslation 5–25) | **No prompts** | `google-research/metricx` (models only; constructions in paper Table 1 + App. A) |
| **MQMQE / CBSQE / DCSQE** (2022–2025) | Reference-based synthetic MT: mask-and-fill spans (MQMQE), constrained beam search (CBSQE), Generator + Annotator + phrase-covering annotations (DCSQE) | NMT / conditional masked LM (fairseq), TERCOM, Stanza dependency parser, separate Annotator NMT | Token tags from annotator-probability top-k ranks; span = dependency phrase covering BAD tokens; MQM-like score `1 − Σw/n` | **No prompts** (NMT/fairseq) | `NJUNLP/njuqe` |
| **InstructScore** (2023) | GPT-4 generates a candidate with N errors of specified type/severity + pseudo-reference + explanation; distill into LLaMA-7B evaluator | GPT-4 (data synthesis + feedback), LLaMA-7B (Exp-Generator) | Minor −1, major −5, up to 5 errors/sentence | **Yes** — generation prompt (Table 1/12) and inference prompt (repo `InstructScore.py`) reproduced verbatim below | `xu1998hz/InstructScore_SEScore3` |

LLM-as-judge prompts (GEMBA-MQM, GEMBA-MQM V2, AutoMQM, PPbMQM) are documented separately in `01-mqm-research.md` §4.
The catalog of "what exists vs what we implemented" is in `04-perturbation-taxonomy.md`.

---

## 1. DEMETR — 35 MQM-aligned minimal-pair perturbations

**Paper:** Karpinska, Raj, Thai, Song, Gupta, Iyyer (EMNLP 2022), *DEMETR: Diagnosing Evaluation Metrics for Translation*, https://aclanthology.org/2022.emnlp-main.649/ (arXiv 2210.13746).
**Repo:** `marzenakrp/demetr` (MIT), snapshot `9b31cfe` (2022-11-29). README: "Please contact us for scripts used for automatic perturbations" → the perturbation code is **not public**; the steps below come from the paper's §2.2–2.3, Table 2, and Appendix Tables A1/A2.

### 1.1 Base data and quality control
- Source–human-translation pairs: **FLORES + WMT test sets only** (to avoid train leaks), 10 source languages: fr, it, es, de, cs, pl, ru, hi, zh, ja; **target always English**.
- **100 sentences per language** (50 FLORES + 50 WMT), filtered to **15–25 words** (tokenized reference length) so multiple phenomena can be present; sentences with translationese / artefacts / errors were rejected or resampled.
- Machine translation: **Google Translate API (May 2022)**, with DeepL / GPT-3 substitutes when Google output was exceptionally poor; **every triplet was manually checked** and edited (human MT edit = `mt_sent`, `eng_sent` = human translation).
- Result: 1K curated base triplets (100 × 10 languages); each perturbed example is `{source, human reference, MT, perturbed MT}` with **exactly one controlled error**. Dataset JSON fields: `id, src_sent, eng_sent, mt_sent, pert_sent, lang_tag, data_source, pert_check, severity, pert_id, pert_desc, pert_name`.

### 1.2 How the perturbations were produced (tools and manual effort)
- "Most perturbations were performed **semi-automatically** by utilizing **Stanza, spaCy or GPT-3**, applying hand-crafted rules and then **manually correcting any errors**."
- "Some of the more elaborate perturbations (e.g., translation by a too general term …) were performed **manually by the authors or linguistically-savvy freelancers** hired on Upwork (\$15/hour)."
- Special care for plausibility: replacement numbers chosen from plausible ranges (months 1–12; percentages 0–100) and not creating logical contradictions; added words must stay grammatical but change meaning; entity replacements same category (person/location/organization).
- **No prompt is published** for the GPT-3 suggestions (only noted as "suggestions from GPT-3" for hypernym and antonym); no GPT-3 generation settings are given.
- Automatic perturbations were checked so the rest of the sentence was left unperturbed; `pert_check=true` marks validated items.

### 1.3 Full 35-perturbation list with implementation and severity (Appendix Tables A1/A2 + Table 2)

| # | Category | Type | Severity | How it is made (tool / rule) |
|---:|---|---|---|---|
| 1 | accuracy | word repetition (twice) | minor | automatic: repeat the last word twice, add punctuation after the final repeated word |
| 2 | accuracy | word repetition (four times) | minor | automatic: repeat the last word four times, punctuation after it |
| 3 | accuracy | too general word (undertranslation / hypernym) | major | manual, with suggestions from GPT-3; ensure the replacement is more general and wrong in context |
| 4 | accuracy | untranslated word (codemix) | major | manual: leave exactly one word in the source language |
| 5 | accuracy | omitted prepositional phrase | major | automatic (Stanza) + manual check: remove the shortest PP, so the sentence is not much shorter |
| 6 | accuracy | incorrect word added | critical | manual: add one word that keeps grammaticality but significantly changes meaning |
| 7 | accuracy | change to antonym | critical | manual, suggestions from GPT-3; change one noun/verb/adj/adv to its antonym |
| 8 | accuracy | change to negation | critical | manual: affirmative → negation; rare negations → affirmative |
| 9 | accuracy | replaced named entity | critical | automatic (Stanza NER) + manual check: replace with another NE of the same category |
| 10 | accuracy | incorrect numeric | critical | manual: replace number with plausible wrong one (range-aware, avoids logical inconsistency) |
| 11 | accuracy | incorrect gender pronoun | critical | automatic + manual check: swap exactly one feminine pronoun for masculine or vice-versa (incl. reflexive/possessive) |
| 12 | fluency | omitted conjunction | minor | automatic (spaCy) + manual check: remove a conjunction such as "thus"/"therefore" |
| 13 | fluency | part of speech shift | minor | manual: change the suffix while keeping the stem (e.g. "bad" → "badly") |
| 14 | fluency | switched word order (word swap) | minor | automatic (spaCy): swap two neighboring words |
| 15 | fluency | incorrect case (pronouns) | minor | automatic (spaCy) + manual check: change one pronoun's case (e.g. "he" → "him") |
| 16 | fluency | incorrect preposition or article | minor–major | automatic + manual check: change a preposition/article to an incorrect one |
| 17 | fluency | incorrect tense | major | manual: change tense (past/present/future) |
| 18 | fluency | incorrect aspect | major | manual: e.g. perfective → progressive without changing tense |
| 19 | fluency | change to interrogative | major | manual: affirmative → interrogative mood |
| 20 | mixed | omitted adj/adv | minor–major | automatic + manual check: remove one adjective/adverb |
| 21 | mixed | omitted content verb | critical | automatic + manual check: remove a content verb (not aux/copula) |
| 22 | mixed | omitted noun | critical | automatic (spaCy) + manual check: remove head of an NP incl. compound nouns; not NE or subject |
| 23 | mixed | omitted subject | critical | automatic (spaCy) + manual check: remove subject NP head incl. compound nouns |
| 24 | mixed | omitted named entity | critical | automatic (Stanza) + manual check: remove a non-subject NE |
| 25 | typography | misspelled word | minor | automatic: misspell one word using Wikipedia's list of common misspellings (candidate only if ≤ 10 occurrences) |
| 26 | typography | deleted character | minor | automatic: delete a character in a noun/verb/adj/adv (e.g. "realize" → "realie") |
| 27 | typography | omitted final punctuation | minor | automatic: remove sentence-final punctuation |
| 28 | typography | added punctuation | minor | automatic: add a punctuation mark (e.g. comma after a word) |
| 29 | typography | tokenized sentence | minor | automatic: add spaces before punctuation (tokenized output) |
| 30 | typography | lowercased sentence | minor | automatic: lowercase the whole sentence |
| 31 | typography | first word lowercased | minor | automatic: lowercase only the first word |
| 32 | baseline | empty string | base | automatic: empty output (a full stop is passed to metrics that reject empty strings) |
| 33 | baseline | unrelated translation | base | automatic: swap in a different sentence's translation |
| 34 | baseline | shuffled words | base | automatic: shuffle the sentence's words |
| 35 | baseline | reference as translation | base | automatic: use the human reference as the candidate (upper bound) |

**Severity definitions used by DEMETR:** minor = meaning easily recovered; major = mostly fluent but missing details / undertranslation / untranslated word; critical = crucial information missing or wrong information added, often disfluent (subject deletion, NE replacement, negation, number, gender, antonym, added word).
**Metric sensitivity formula** (for completeness): `z_i = (SCORE(r_i,t_i) − SCORE(r_i,t'_i)) / (SCORE(r_i,t_i) − SCORE(r_i, empty))`, averaged per perturbation.

### 1.4 What is reusable for us
- The *table itself* is the best severity/recipe checklist (we adapted 13 of the 35 into deterministic ops; see `04-perturbation-taxonomy.md`).
- Plausibility rules: number ranges (months 1–12, percentages 0–100), same-category entity swaps, avoid logical contradictions, only one locus changed.
- For the remaining 20 language-dependent types, DEMETR is the argument for using an LLM/human-style minimal-edit generator rather than random rules.

---

## 2. SMAUG — sentence-level multilingual augmentation (code-exact)

**Paper:** Alves, Rei, Farinha, et al. (WMT 2022), *Robust MT Evaluation with Sentence-level Multilingual Augmentation*, https://aclanthology.org/2022.wmt-1.43/.
**Repo:** `Unbabel/smaug` (Apache-2.0), snapshot `2bcb683` (2023-02-15); package `pip install unbabel-smaug`. Dependencies: `stanza ^1.3`, `torch ^1.8`, `transformers ^4.15`.

### 2.1 Models and defaults (from `smaug/models/` and `ops/lang_model.py`)
| Component | Model | Loading / settings |
|---|---|---|
| Mask-fill generation | **`google/mt5-large`** (`mT5_load()`) | `model.generate(..., max_new_tokens=model.config.max_length, do_sample=True, top_k=50)` |
| NER + POS | Stanza | `stanza.Pipeline(lang, processors="tokenize,ner")` for NE swap; `processors="tokenize,pos"` for negation (English only) |
| Negation generation | **Polyjuice** `uw-hai/polyjuice` | `generate(num_beams=5, early_stopping=True, max_length=1024, do_sample=False, no_repeat_ngram_size=2)`, `pad_token_id=eos` |
| Contradiction check | **`roberta-large-mnli`** | `argmax(predict(original, transformed)) == contradiction_id` |
| Randomness | numpy `default_rng` | seeded pipeline (`seed:` in YAML) |

mT5 masking function: `mT5_masking_function(i) = "<extra_id_{i}>"`; after generation, spans split on `<extra_id_i>` are substituted back into the source sentence, stripping a preceding space when the filled span does not start with one, then leading `.,!?`/spaces and trailing whitespace are cleaned.

### 2.2 The 6 CLI transforms (source: `smaug/perturb/*.py`, `smaug/ops/*.py`, `smaug/cli/transform.py`)

**`transf-swp-num` — swap a number via regex + mT5** (`swap_number.py`)
- Detect all numbers with regex `[-+]?\.?(\d+[.,])*\d+`.
- `mask_detections(..., p=1, max_masks=1)` → pick one detection, replace its char span by `<extra_id_0>`; run mT5; fill back.
- Validations: output ≠ input; no leftover `<extra_id_\d{1,2}>`; **zero new insertions of characters from `<>()[]{}_`** compared to the original; **same number of regex-number matches** as the original. (Paper notes the model may fail to generate a new number; validators catch that.)

**`transf-swp-ne` — swap a named entity via Stanza NER + mT5** (`swap_named_entity.py`)
- Stanza detects NE char spans; mask one detection (`max_masks=1`), mT5 fills it.
- Validations: same general three + **same NE count** by re-running Stanza on the generated sentence.

**`transf-swp-poisson-span` — replace a Poisson-sized span via mT5** (`swap_poisson_span.py` + `ops/masking.py::_mask_poisson_spans`)
- Word-start indices = `[0] + [i+1 for each space]`; sample `num_masked_words = rng.poisson()` (numpy default **λ = 1**), sample a uniform start word index, reject/re-sample until the span fits.
- Mask from the start word to the end of the last masked word (or to sentence end if it reaches the end); if `num_masked_words == 0`, insert `<extra_id_0> ` at the chosen word boundary. Fill with mT5.
- Validations: output ≠ input; no `<extra_id_…>`; no new `<>()[]{}_` characters.

**`transf-ins-text` — insert generated text at random positions** (`insert_text_span.py` + `ops/masking.py::_mask_random_insert`)
- Defaults: **`p=0.1`, `max_masks=3`**. For each possible boundary (before first word, after each space, sentence end) draw Bernoulli(p) for mask insertion; if more than `max_masks` drawn, randomly keep `max_masks` positions. Insert `<extra_id_k> ` (space after mask) or ` <extra_id_k>` at sentence end; fill with mT5.
- Validations: output ≠ input; no `<extra_id_…>`; no new `<>()[]{}_` characters.

**`transf-del-punct-span` — delete a span between punctuation** (`delete_span_between_punctuation.py`)
- Regex `[!?.,]+` splits the sentence into inter-punctuation spans; choose one whose word count satisfies **`low=4 < words < high=10`** and start > 0; delete it.
- Clean-up: rstrip; if the result does not end in `.?!`, replace its last character with `.` ("to increase credibility").
- No model used.

**`transf-neg` — negate an English sentence with Polyjuice** (`negate.py` + `ops/text_generation.py`)
- **English only** ("…only available for to-english datasets"; code skips non-`en` languages).
- Stanza POS finds candidate mask intervals: a **VERB** or the **AUX…AUX VERB** sequence ending at a verb.
- Build the Polyjuice special-token prompt:
  ```
  {original_sentence} <|perturb|> [negation] {sentence_with_[BLANK]_replacing_the_chosen_interval} [SEP]
  ```
  (`_PERTURB_TOK="<|perturb|>"`, `_BLANK_TOK="[BLANK]"`, `_SEP_TOK="[SEP]"`, `_NEGATION="[negation]"`, `_EMPTY_TOK="[EMPTY]"`, `_ANSWER_TOK="[ANSWER]"`).
- Generate with beam 5 (settings above); take text after `[SEP]`, split answers by `[ANSWER]`, replace `[BLANK]` in the masked sentence with each answer.
- Validation: output ≠ original; must not contain `"EMPTY"`; **`roberta-large-mnli(original, transformed)` must predict contradiction**.

**Extra (in repo, not wired in CLI):** `delete_random_words` — delete each word independently with `p=0.2` (`delete_random_words.py`).

### 2.3 Validation framework (`smaug/cli/validation.py`, `CLI.md`)
- Each transform has default post-run validations (disable via `no-post-run: true`). Validations are composable in YAML pipelines:
  - `val-rm-equal`: output != input (string equality).
  - `val-rm-pattern`: remove outputs matching a regex (e.g. `<extra_id_\d{1,2}>`, `EMPTY`).
  - `val-keep-contradiction`: RoBERTa-MNLI contradiction.
  - `val-keep-eq-ne`: same Stanza NE count.
  - `val-keep-eq-num`: same regex number count.
  - `val-keep-leq-char-ins`: ≤ threshold new character insertions from a set (default used: 0 for `<>()[]{}_`).
  - `val-keep-geq-edit-dist`: minimum word/char edit distance above a threshold (example in CLI.md: `distance: 8, level: word`).
- Example YAML from README (runs all transforms in sequence, then writes JSON with original + each perturbation + metadata):
  ```yaml
  pipeline:
  - cmd: io-read-lines
    path: <input file>
    lang: <two-letter code>
  - cmd: transf-swp-ne
  - cmd: transf-swp-num
  - cmd: transf-swp-poisson-span
  - cmd: transf-neg
  - cmd: transf-ins-text
  - cmd: transf-del-punct-span
  - cmd: io-write-json
    path: <output file>
  seed: <seed>
  ```

### 2.4 Notes / limits
- The WMT22 **SMAUG challenge set** covers five phenomena (deviation in NE, numbers, meaning/mask in-fill, insertion of content, removal of content), each perturbation curated by the authors; the CLI transforms above are the released implementation. xCOMET notes the *full suite* of SMAUG transforms works only on English data (negation is English-only); other mT5 transforms are multilingual.
- No natural-language prompt exists; mT5 conditioning is purely sentinel-mask infilling, Polyjuice conditioning is its special-token string shown above.

### 2.5 What is reusable
- Validators are directly portable (we already skip citation-bracket numbers and enforce exact span match; we can add a `no-new-brackets` check and `roberta`-style contradiction check via an LLM judge).
- Exact mask/replace recipes for NE/number/Poisson span/insertion if we get torch + mT5 + Stanza (they generate more natural errors than deterministic swaps).
- Negation prompt = ready-made recipe for English targets via Polyjuice; for Icelandic/Czech we would need an LLM equivalent.

---

## 3. xCOMET — synthetic hallucinations, span scoring, training curriculum

**Paper:** Guerreiro, Rei, van Stigt, Coheur, Colombo, Martins (TACL 2024), *xCOMET: Transparent MT Evaluation through Fine-grained Error Detection*, https://aclanthology.org/2024.tacl-1.54.pdf (arXiv 2310.10482).
**Code snapshot:** `Unbabel/COMET` commit `499c9e1` (2026-12-14); model code at `comet/models/multitask/xcomet_metric.py`. Synthetic-data generation scripts are **not** in the public repo → recipe below from paper §4.3 + Appendix A/Table 7; training/scoring constants confirmed from code.

### 3.1 Synthetic hallucination recipes (paper §4.3, App. A)
To fix the MQM class imbalance (critical errors underrepresented), xCOMET augments its MQM corpus with synthetic critical errors; all synthetic hallucinations get **sentence-level score 0**.
1. **Detached hallucination (random):** replace the translation with a random sentence.
2. **Detached hallucination (semantically similar):** replace the translation with an unrelated translation that is semantically similar to the source; similarity measured by **cosine similarity of LaBSE sentence embeddings**.
3. **Oscillatory hallucination:** randomly sample an n-gram from the translation with **n ∈ {2, 3, 4}** and **repeat it between 1 and 10 times** (example from Table 7: "What is the situation on the island the island the island … now?").
- MQM training corpus composition (final paper Table 1, 194K samples, 14 LPs): WMT data 147K (76%; error severity mix MIN/MAJ/CRIT = 57/42/1%), IndicMT 7K (4%), DEMETR 22K (11%), MLQE-PE hallucinations 1.7K (1%), **Synthetic hallucinations 16K (8%, all CRIT)**. (arXiv v1 reports 176K total before the final additions.)

### 3.2 Label scheme and scoring (paper §4.2.2, eqs. 5–7; code `xcomet_metric.py`)
- Word-level tags per translation subword: `{OK, MIN, MAJ, CRIT}`. Error spans = groups of adjacent subwords tagged as errors; **span severity = most severe tag in the span**.
- Automated MQM score from predicted spans: `e(S) = c_MIN + 5·c_MAJ + 10·c_CRIT`;
  `ŷ_MQM = (25 − e(S)) / 25` if `e(S) < 25`, else `0`.
  ⚠ Note: xCOMET uses **critical = 10** (and maps critical → major when evaluating span F1 against WMT23 QE guidelines); WMT Google MQM uses critical/non-translation = 25 — do not mix the two conventions.
- Final sentence score: weighted sum of `[y_src, y_ref, y_src+ref, ŷ_MQM]`; paper §4.2.2 gives weights `[1/9, 1/3, 1/3, 2/9]`; code `score_weights = [0.12, 0.33, 0.33, 0.22]`. Word-level probabilities are averaged across the three input modes (`mt:src`, `mt:ref`, `mt:src:ref`) with weights `[0.1667, 0.3333, 0.5]` before decoding spans.
- Decoding: per subword take argmax class (or thresholded probabilities); aggregate subword tags into word/span level.

### 3.3 Training objective and curriculum (paper §4.2.1, §4.4; code defaults)
- Multi-task loss per input mode `input ∈ {src, ref, src+ref}`:
  `L_sl = (y_sl − ŷ_sl)^2`; `L_wl = −(1/n) Σ_i α_{y_i} log p(ŷ_i)`; `L = (1−λ)·L_sl + λ·L_wl`; total loss sums over the three modes.
- Code defaults: `loss_lambda = 0.055`, `cross_entropy_weights = [0.08, 0.486, 0.505, 0.533]` (four classes), backbone XLM-R XL (3.5B) / XXL (10.7B).
- 3-phase curriculum: **Phase I** DA data only (sentence-level regression; ~1M DA samples, 36 LPs, WMT17–20 + MLQE-PE with post-edits as references); **Phase II** MQM corpus with emphasis on word-level (`λ = 0.983`); **Phase III** high-quality MQM (~25K samples from Freitag et al. 2021, 3 annotations each) + synthetic hallucinations with more emphasis on sentence-level (`λ = 0.055`).
- DA scores min-max scaled to [0,1] using z-score anchors for all-0 / all-100 unanimous translations.

### 3.4 Stress-test usage of SMAUG (paper §7.1)
xCOMET is evaluated on SMAUG-corrupted synthetic references, with five pathologies: **addition of text, negation errors, mask in-filling, named entity errors, number errors**; the paper notes negation and number mismatches are the easiest to detect and that these localized perturbations often receive critical severity.

### 3.5 What is reusable
- Hallucination generators are trivially portable to long docs: oscillatory span repetition (we have `span_repeat`), whole-doc unrelated/random sentences (planned doc-level stress variants), semantically-similar unrelated via embeddings (optional).
- The span/tag scheme + `e(S)` formula; but keep our WMT-consistent weights (critical 25) and record the mapping.
- Class-imbalance insight: real MQM is ~1% critical → our synthetic corpus should deliberately oversample severe ops.

---

## 4. MetricX-24 — synthetic failure modes for regression metrics

**Paper:** Juraska, Deutsch, Finkelstein, Freitag (WMT 2024), *MetricX-24: The Google Submission to the WMT 2024 Metrics Shared Task*, https://aclanthology.org/2024.wmt-1.35.pdf (arXiv 2410.03983).
**Code:** `google-research/metricx` (snapshot `fc4978e`, 2024-12-12) contains model/predict/evaluate only; synthetic-data construction is documented in the paper Table 1 and Appendix A (no scripts released).

### 4.1 Failure modes, construction, labels (Table 1)
| Failure mode | Construction | MQM label (0 best, 25 worst) |
|---|---|---:|
| Empty translation | empty string | 25 |
| Gibberish | words sampled from a vocabulary built from target-language references, matching reference length | 25 |
| Fluent but unrelated translation | arbitrary reference from the dataset, similar length, same target language | 25 |
| Undertranslation | multi-sentence segment: remove an arbitrary sentence; single sentence: remove 20–80% of words from the end | 5–25 |
| Duplication | candidate translation duplicated with a space in between | 25 in Table 1 (App. Table 4 example has label 15) |
| Missing punctuation | remove the end punctuation from the reference; 11 punctuation symbols | 1 |
| Reference-matching translation | the reference itself (upper-bound / calibration examples) | 0 |

Appendix A examples (Table 4): gibberish `zh-en` is built from **corpus hypothesis vocabulary**; fluent-but-unrelated from **corpus references**; undertranslation from the hypothesis (example removes the final clause → label 12.75); duplication duplicates the hypothesis (fi-en example → 15); missing punctuation is built **from the reference** and labels vary by punctuation.

### 4.2 Sampling, mixing, and what they learned (App. A, §3.2.1, §5.1)
- **500 examples per language pair** for each failure mode (except missing punctuation: **stratified across 11 end-punctuation symbols**, **250 examples each**), sampling hypotheses from DA data across WMT15–22 (49 LPs).
- Synthetic data added in both fine-tuning stages; **mixed ratio 1:100 in stage 1** and **1:5000 in stage 2** per synthetic category.
- Models: mT5-XXL (13B) regression, input templates use `"source: …"`, `"reference: …"`, `"candidate: …"` prefixes (hybrid modes: src+hyp, hyp+ref, src+hyp+ref); raw MQM 0–25 is the regression target (clipped to [−1,1] for DA only).
- Findings: synthetic data strongly improves accuracy on gibberish / unrelated / undertranslation / duplication (e.g. undertranslation 57.75 → 98.75 for MetricX-24), but **duplication synthetic data was eventually not used** (models already learned it), and **missing punctuation / reference-match synthetic examples were not effective** (noisy positive labels for punctuation; references aren't always perfect).
- No prompts (regression model); the only "templates" are the input prefixes above.

### 4.3 What is reusable
- Doc-level stress variants we don't have yet: empty doc, gibberish doc (sample target-language words from a pooled vocab), whole-doc unrelated translation, whole-doc duplication, whole-doc word shuffle, truncated document.
- Undertranslation idea: drop a sentence or tail of a sentence (our `sentence_truncate` / `parenthetical_delete` are the localized versions); adding a "drop the last 20–80% of words in the final paragraph" doc-level variant is cheap.
- Caution: adding synthetic data may not help every category; keep it for robustness/stress tests rather than assuming uniform gains.

---

## 5. MQMQE / CBSQE / DCSQE — reference-guided synthetic MT with probability-derived labels

**Repos/papers:** `NJUNLP/njuqe` (snapshot `a9e1890`, 2025-09-10). Underlying works: NJUNLP WMT QE 2022/2023 systems (Geng et al., *Unify word-level and span-level tasks*, WMT 2023, https://arxiv.org/html/2309.13230v4), **CBSQE** (Geng et al., EMNLP 2023, *Improved Pseudo Data for MT Quality Estimation with Constrained Beam Search*, https://aclanthology.org/2023.emnlp-main.764/), **DCSQE** (Geng et al., ACL 2025, *Alleviating Distribution Shift in Synthetic Data for MT Quality Estimation*, https://aclanthology.org/2025.acl-long.373/), plus DirectQE (Cui et al., AAAI 2021) and CLQE (Geng et al., AAAI 2023). No LLM prompts; all fairseq/PyTorch NMT.

### 5.1 MQMQE "pseudo MQM data" (corrupt reference, then fill with a model) — WMT23 system description + AAAI'23
Given a parallel pair `(X, Y)`:
1. Sample the **number of error spans `t`** from the distribution of the WMT22 QE EN–DE valid set (MQM span counts per sentence).
2. Sample each **span length `n_i`** from the same valid-set distribution, ensuring total < reference length `n`.
3. Sample span start indices uniformly in `[EOL_i, n − Σ_{j≥i} n_j]` so spans lie in the sentence and are ordered (`EOL_i` = end of previous span, `EOL_0 = 0`).
4. Sample each span's **severity** from the WMT22 QE EN–DE valid-set distribution.
5. Randomly **insert or remove tokens** inside spans to simulate over- and under-translation.
6. Tokens to the right of omission errors and tokens not aligned with reference tokens are tagged **BAD**; all others OK. MQM score computed from sampled severities.
7. **Fixing/generation:** replace chosen error tokens with mask symbols, then fill them using an **NMT model** (left-to-right with teacher forcing) or a **conditional masked LM/TLM** (parallel). To create severity-graded errors, sample error tokens randomly from the **top-k** generation probabilities with **k = 2 (minor), 10 (major), 100 (critical)** — lower-probability tokens make graver errors. (NJUQE WMT23 system also uses thresholds on ensemble "OK" probabilities to convert word-level probs to spans/severities: `OK if p > ε_minor; Minor if ε_major < p ≤ ε_minor; Major if p ≤ ε_major`, worst severity in consecutive BAD tokens; probabilities → spans via thresholds.)
- MQM score formula in their papers (Eq. 1): `s = 1 − (n_MINOR + 5·n_MAJOR + 10·n_CRITICAL)/n`, `n` = translation length.

### 5.2 CBSQE — constrained beam search (EMNLP 2023; code `constrained_beam_search_translation.py`)
Goal: preserve reference tokens that the NMT model itself is confident about (prob > threshold) and otherwise let the NMT model generate freely, so synthetic MT looks like real MT and labels are not false negatives from synonyms.
- **Defaults in code:** `beam_size=5`, `threshold_prob=0.10`, `lamda_ratio=0.55`, `softmax_temperature=0.20` (README example uses these; `generate_dcsqe.sh` overrides them for DCSQE).
- At each decoding step, for the reference token aligned at the current step (`step_ref`):
  - compute `ref_prob = p_NMT(ref_token | prefix)`;
  - if `ref_prob > threshold_prob`: use mixed distribution `p = λ · p_NMT + (1 − λ) · weight`, else use plain `p_NMT`;
  - `weight` is a softmax over the reference vocabulary tokens of a distance-based weight: `distance_cal(dis) = 1/dis²` computed from the distance between the current step and each reference token position (with weights for the current and previous step averaged, `(w_add_cur + w_add_pre)/2`), `weight = softmax(weight / softmax_temperature)`; only reference tokens get non-zero weight.
- Tracking: `step_ref` walks through reference positions, `continuous_changes` counts mismatches since last reference match (reset on match), and the decoded hypothesis is compared against reference tokens along the way (used later for OK/BAD/severity labels).
- The generator is a translation model trained on the same parallel data; the reference guidance reduces semantically-empty synonym outputs.

### 5.3 DCSQE — distribution-controlled synthetic data (ACL 2025; `scripts/generate_dcsqe.sh`, `scripts/generate_dcsqe.py`)
Pipeline (script defaults):
- 500,000 parallel examples, seed 26, en→de; **CBS with beam 5, `threshold_prob=0.05`, `lamda_ratio=0.2`, `softmax_temperature=0.20`** (`generate.py` call).
- **Two separate NMT models**: a **Generator** (produces synthetic MT with CBS) and an **Annotator** (scores token probabilities), both trained on the same parallel pairs as the synthesis data (the "professional annotator" trick) — using the generator to annotate itself is shown to be overconfident.
- **Step 1 — generate** synthetic translations with the Generator + CBS; write source/generated text; run TERCOM (`tercom.7.25.jar -o pra`) between reference and generated to get token tags and `<EOS>` continuation; convert tags to BPE.
- **Step 2 — annotate severities with the Annotator** (`cbsqe_generate_prob.py` → `generate_dcsqe.py`): for each generated token take the Annotator's softmax probabilities, rank the tokens; map token's rank (top-30) to a severity tag: `tags` default = 3; top-4 ranked tokens → **OK(0)**, ranks 4–8 → **minor(1)**, ranks 8–30 → **major(2)**, the rest → **critical(3)**; then **any token the Generator marked OK is forced to OK(0)** (reduces false negatives). (`ok_mask = generator tag != BAD; tags[ok_mask] = 0`.)
- **Step 3 — phrase-level spans via dependency parsing**: Stanza (`tokenize,pos,lemma,depparse`) builds a dependency tree over the words (SentencePiece `@@` tokens merged first). For each maximal run of BAD tokens, `findSpanCoverSegment(nodes, {left,right})` (LCA/ancestor expansion; paper Algorithm 1 "Shortest Phrase Covering Errors") expands the interval to the **shortest dependency subtree/phrase** covering the run; all tokens in that phrase are marked BAD with the run's max severity.
- **Step 4 — score & write**: `mqm_score = 1 − Σ error_weight(severity) / num_words`; writes `hyp`, `tag` (OK/BAD), `dtag` (OK/minor/major/critical), source, target and also a no-span ablation. In `generate_dcsqe.py` code `error_weight_dict = {1: 0.1, 2: 1, 3: 5}` and `error_name_dict = {1: "minor", 2: "major", 3: "critical"}` — note this differs from the paper Eq. 1 `(1, 5, 10)` and from WMT weights; flag when reusing.
- **Thresholds** for inference severity are tuned greedily on the WMT23 QE validation set (paper App. A.7); threshold sensitivity is analyzed in App. G.
- Ablation highlights: removing SPCE (phrase covering), using an amateur annotator, or using the same model as generator drop Spearman/MCC; different generator models increase diversity and help.

### 5.4 What is reusable
- Severity assignment by annotator-model confidence ranks/thresholds (works when a strong local MT model is available).
- Shortest-phrase-covering-error grouping via dependency parse = excellent model-based replacement for our string heuristics when Stanza is available for Icelandic/Czech.
- "Generator OK tokens forced OK" + "separate generator vs annotator" + keep `<EOS>` tag: low-cost quality tricks.
- Logprob threshold hyperparameters (0.05–0.10 / λ 0.2–0.55 / temp 0.20) as starting points for a CBS pipeline; caveat: requires fairseq-era NMT checkpoints.

---

## 6. InstructScore — GPT-4 synthesizes errors with specified types/severities, LLaMA-7B is distilled

**Paper:** Xu, Wang, Pan, Song, Freitag, Wang, Li (EMNLP 2023), *INSTRUCTSCORE: Explainable Text Generation Evaluation with Fine-grained Feedback*, https://aclanthology.org/2023.emnlp-main.365/ (arXiv 2305.14282).
**Repo:** `xu1998hz/InstructScore_SEScore3` (snapshot `adf64eb`, 2025-03-03); model on HF `xu1998hz/InstructScore`. Languages/tasks: mt zh–en (primary), en–de, en–ru, en–es (beta), caption, d2t, commonsense, key-to-text.

### 6.1 Synthetic data creation (paper §4.1 + Appendix A; prompts verbatim in Tables 1, 12, Table 29)
- **Raw target sentences:** seed domains (News, Technical, Legal, Medical, …) → GPT-4 expands to **100 domains** → for each domain **100 topics** → for each topic **5 sentences of varied length/structure** → randomly select **one sentence per topic** ⇒ **10,000 raw target sentences**.
- **Error injection:** for each raw sentence, choose **1–5 errors**; for each error pick an error type from a predefined MQM-based list (Table 11: e.g. "Incorrect spelling or capitalization", "Incorrect translation is missing content from the correct translation", "Incorrect translation includes information not present in the correct translation", "Problems with grammar, other than orthography", …) and a **major/minor** label randomly.
- **Prompt (Table 12; variables: src/tgt language, correct translation, number/type/severity of errors):**
  ```text
  You are translating from {src_lang} to {tgt_lang}. The correct translation is, "{raw_text}". Your translation needs to contain {n} non-overlapping errors based on the given error types. Please give {n_minor} minor errors and {n_major} major errors. Major errors can significantly alter the meaning of the sentences, while minor errors will not change the meaning. For each error, give me an error type, a major/minor label, an error location, and an explanation. The format is
  Paraphrase correct translation:
  Incorrect Translation:
  Error type 1: {predefined_error_type_1}
  Major/minor: {major_or_minor}
  Error location 1:
  Explanation for error 1:
  Error type 2: {predefined_error_type_2}
  Major/minor: {major_or_minor}
  Error location 2:
  Explanation for error 2:
  ```
  (The paper's Table 1 example: "You are translating from Chinese to English. The correct translation is, "The art of writing for educational publications involves…". Please give 0 minor errors and 2 major errors. … Error type 1: Translation includes information not present in the correct translation / Major/minor: Major / … Error type 2: Problems with grammar, other than orthography / Major/minor: Major".)
- GPT-4 returns: a **paraphrased correct translation** (pseudo-reference, to prevent lexical-overlap shortcuts), the **incorrect translation** (pseudo candidate with the requested errors), and for each error: error type, major/minor, **error location** (quoted span), explanation.
- Training target: LLaMA-7B is fine-tuned on input `(pseudo reference, pseudo candidate)` → output diagnostic report `(error type, location, severity, explanation)`; loss `L = −log P_M(t, l, se, e | y, x)`.
- **Explanation feedback / alignment (RL-style):** GPT-4 critic prompts score diagnostic reports on failure modes (real error vs hallucinated; no duplicate errors; location contained in output; explanation consistent with error type/location/severity; alignment of incorrect/correct phrase; etc.); data are filtered/used for reward modeling (`code/prepare_gpt4_critics.py` builds prompts with Q1–Q7 about error locations, phrase parsing, alignment, severity, consistency, repetition; `code/reward_modeling.py`).

### 6.2 Inference prompt and output format (repo `InstructScore.py` + `data/english_llama_ref_data.json`)
Prompt for MT (shown for zh→en; same template with the task's language names):
```text
You are evaluating Chinese-to-English Machine translation task. The correct translation is "{ref}". The model generated translation is "{out}". Please identify all errors within each model output, up to a maximum of five. For each error, please give me the corresponding error type, major/minor label, error location of the model generated translation and explanation for the error. Major errors can confuse or mislead the reader due to significant change in meaning, while minor errors don't lead to loss of meaning but will be noticed.
```
Model output format (LLaMA fine-tuned; from the released `data/english_llama_ref_data.json` targets):
```text
Your Translation contains {k} errors:
Error type 1: {error_type}
Major/minor: {Minor|Major}
Error location 1: "{span}"
Explanation for error 1: {explanation}
...
```
Scoring: up to 5 errors per sentence; **minor = −1, major = −5**; final score = `(−1)·#minor + (−5)·#major` (InstructScore reports this negative penalty sum; paper Fig. 1: "counts the number of major errors (each worth −5) and minor errors (each worth −1), ultimately assigning a final score"). ⚠ InstructScore uses major=5 / minor=1 (no critical weight, no punctuation 0.1 special case, cap of 5 errors).

### 6.3 What is reusable
- This is the **only verbatim LLM generation prompt** among the perturbation works. Great structure for our batch-3 LLM perturber: give original + desired error type/severity, ask for **paraphrase + candidate + error location + explanation**, then convert to our strict JSON contract (`original`, `improved`, `category`, `severity`, `reason`).
- Lesson: ask for the error location explicitly and validate it mechanically; paraphrase the seed to avoid copy shortcuts (in our case keep DEFAULT fixed but paraphrase instruction not needed).
- Scoring cap of 5 errors/sentence is a useful guard against over-flagging; our pipeline has no cap yet.

---

## 7. Synthesis for synth-mqm (what we take into batch 3)

1. **LLM perturber agent (covers DEMETR's manual/GPT-3 ops + SMAUG negation):** one call per (prose sentence, op) with the op whitelist (`negation`, `antonym`, `hypernym`, `gender_pronoun`, `tense`, `aspect`, `case`, `preposition_article`, `pos_shift`, `interrogative`, `omitted_conjunction`, `omitted_subject`, `omitted_ne`, `plausible_insert`, `mask_infill`). Prompt skeleton (adapted from InstructScore Table 12 + our improver JSON contract):
   ```text
   You are an expert {src}→{tgt} translation post-editor. Below is one sentence from a published
   human post-edited translation, plus the corresponding source text for context.
   Introduce EXACTLY ONE error of type "{error_type}" and severity "{major|minor}" by making the
   smallest possible edit to the sentence. The error must be plausible for a machine translation
   system, must not add unrelated content, and the rest of the sentence must remain unchanged.
   Return JSON: {"original": "<exact substring of the sentence>", "perturbed": "<replacement>",
   "category": "<MQM type>", "severity": "<minor|major|critical>", "reason": "<one line>"}
   ```
   Validate: `original` occurs once, replacement differs, diff is a single contiguous locus, MQM mapping of the op matches, no new weird characters (SMAUG validators), optionally contradiction/NLI or a second-judge check; mark as `model_generated_pending_audit` until verified.
2. **Portable validators from SMAUG:** no leftover mask tokens, zero new `<>()[]{}_` chars, count-preserving (numbers/entities), contradiction check, min edit-distance option.
3. **Doc-level stress variants from MetricX-24/xCOMET:** empty doc, gibberish doc (vocab from target docs), whole-doc unrelated translation, whole-doc duplication, word shuffle, tail truncation of last paragraph; labels by construction.
4. **Phrase-covering + annotator-confidence severity from DCSQE/MQMQE** if we ever run a local MT model for Icelandic/Czech (Stanza dependency parser is lightweight): shortest dependency phrase covering bad tokens; severity from top-k probability ranks instead of hand thresholds.
5. **Keep prompt-injection-resistant / instruction-explicit scoring:** record the exact prompt text + model + version in each generated candidate's provenance (InstructScore/GEMA style).

**Implementation status (repo files):** item 1 → `synth_mqm/llm_perturb.py` (15-op catalogue + prompt + diff/validator logic) and `scripts/agent_perturb.py` (`prepare` / `ingest`, output `llm_perturbed_candidates.jsonl`, status `llm_generated_pending_audit`); items 2/3 → `synth_mqm/doc_stress.py` + `scripts/add_doc_stress.py` (6 doc-level ops, output `doc_stress_candidates.jsonl`); item 4 → not yet implemented (needs local NMT + Stanza); readers/statistics merge the additional files in `scripts/make_reader.py`. Validators copied from SMAUG/InstructScore: exact single-locus edit (common prefix/suffix diff), no rewrite (char similarity ≥ 0.55), no newline, no new bracket/mask characters, unique sentence in the document; skip allowed if an op has no locus in the sentence.

---

## 8. Sources inspected and snapshots

| Repo / paper | Snapshot | What was read |
|---|---|---|
| `Unbabel/smaug` | `2bcb683` (2023-02-15) | `smaug/perturb/*.py`, `smaug/ops/{masking,text_generation,lang_model,detection}.py`, `smaug/models/{stanza,transformers}.py`, `smaug/cli/{transform.py,validation.py}`, `CLI.md`, `README.md`, paper WMT 2022 |
| `marzenakrp/demetr` | `9b31cfe` (2022-11-29) | `README.md`, `datasheets/datasheets.md`, `dataset/*.json` layout; paper arXiv 2210.13746 (HTML: §2.2–2.3, Tables 1, 2, A1, A2) |
| `Unbabel/COMET` | `499c9e1` (2026-12-14) | `comet/models/multitask/xcomet_metric.py` (weights, loss λ, scoring); xCOMET paper arXiv 2310.10482 / TACL 2024 (§4.1–4.4, §7.1, App. A Table 7) |
| `google-research/metricx` | `fc4978e` (2024-12-12) | repo layout; MetricX-24 paper arXiv 2410.03983 (Table 1, §2.3, §3.2.1, §5.1, App. A) |
| `NJUNLP/njuqe` | `a9e1890` (2025-09-10) | `scripts/generate_dcsqe.sh`, `scripts/generate_dcsqe.py`, `njuqe/tasks/constrained_beam_search_translation.py`, `njuqe/tasks/cbsqe_generate_prob.py`, `README.md`; DCSQE paper arXiv 2502.19941; NJUNLP WMT23 QE paper arXiv 2309.13230 |
| `xu1998hz/InstructScore_SEScore3` | `adf64eb` (2025-03-03) | `InstructScore.py`, `code/prepare_gpt4_critics.py`, `code/prepare_mt_data.py`, `data/english_llama_ref_data.json`; InstructScore paper arXiv 2305.14282 / EMNLP 2023 (Tables 1, 12) |

External references in this note: DEMETR https://aclanthology.org/2022.emnlp-main.649/ ; SMAUG https://aclanthology.org/2022.wmt-1.43/ ; xCOMET https://aclanthology.org/2024.tacl-1.54.pdf ; MetricX-24 https://aclanthology.org/2024.wmt-1.35.pdf ; CBSQE https://aclanthology.org/2023.emnlp-main.764/ ; DCSQE https://aclanthology.org/2025.acl-long.373/ ; InstructScore https://aclanthology.org/2023.emnlp-main.365/ .
