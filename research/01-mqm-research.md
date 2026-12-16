# MQM research notes — for a synthetic long-text MQM dataset

Compiled: 2026-12-16. Scope: what MQM is, how it is scored, what public data exists, how LLM judges are prompted and which models work best, what breaks on long texts, and what prior work on synthetic MQM data teaches us.

---

## 0. TL;DR

1. **MQM is an error-annotation framework, not a single number.** You pick an error typology (category × severity), annotate spans, then *derive* a score with a formula. Any dataset must pin down the exact typology and weighting it uses.
2. **WMT's de-facto convention** (what metrics are trained/evaluated on): minor = 1, major = 5, critical = 25, minor fluency/punctuation = 0.1, non-translation = 25; segment score = −(sum of weights); system/document score = average over segments. The official MQM 2.0 model instead normalizes per word (raw quality score = 1 − APT / word count). **Long documents make the additive WMT score length-dependent**, so decide early whether to store raw additive and/or length-normalized scores.
3. **Best LLM-as-MQM-judge setup today** = error-first, JSON output, explicit severity + taxonomy definitions, in-context examples, full source-document context, judge segment-by-segment, sample multiple times and aggregate.
   - GEMBA-MQM (GPT-4, 3-shot fixed examples, 2023) → GEMBA-MQM V2 (GPT-4.1-mini, JSON, doc context, 10 runs, 2σ outlier removal, RRWA; 25/5/1 weights; 1st by avg corr on WMT24 MQM test sets).
   - Fine-tuned neural metrics (MetricX-24/25, XCOMET, MetaMetrics-MT) remain top-tier on WMT24 MQM; LLMs are strongest at system level, weaker at segment level and at precise span/severity prediction.
4. **LLMs are not length-invariant.** On whole documents they emit far fewer error spans and rank systems worse than on sentence-level input (~300 vs ~1000 output tokens for a doc; ranking accuracy drops). Fixes: **Focus Sentence Prompting (FSP)** (show the full doc, ask for one sentence at a time), fine-tuning on granularity-matched data (GMFT), segment+align pipelines (SEGALE / NVIDIA WMT25), or GEMBA-MQM V2's line-by-line JSON with full doc context.
5. **Synthetic MQM prior art** falls into three families: (a) perturbation/injection with exact known spans (SMAUG, xCOMET hallucinations, MetricX failure modes), (b) reference-conditioned generation with model-derived severity (MQMQE, DCSQE), (c) LLM-as-annotator producing MQM-style labels (PPbMQM, InstructScore, xCOMET curriculum, QUANTA). Core failure mode everywhere: **distribution shift / unnatural errors and over-flagging**; LLMs mark ~2× more errors than humans and have a much higher major/minor ratio.
6. **Biggest design risk for us:** circular labels (LLM judge generating the "ground truth" scores), length-dependent scores, and unnatural synthetic errors. Mitigations: controlled error injection on top of strong human/LLM translations, multi-model cross-checking, human spot-validation, calibration against WMT MQM gold, and reporting both raw and per-1k-word scores.

---

## 1. What MQM is

- **Definition.** MQM (Multidimensional Quality Metrics) is a framework for analytic Translation Quality Evaluation (human, MT, or AI translation), created in QTLaunchPad/QT21 (Lommel, Uszkoreit, Burchardt 2014) and now maintained by the MQM Council (`themqm.org`). MQM 2.0 is the current version; ISO 5060:2024 references MQM-style analytic evaluation.
- **Two pillars:** the **error typology** (hierarchical categories: dimension → error type → optional subtypes) and the **scoring model** (weights, severity multipliers, formula).
- **Seven core dimensions** (MQM-Core; old v1 names in parentheses):
  - **Accuracy** — target doesn't correspond to source propositional content (addition, omission, mistranslation, untranslated, …)
  - **Linguistic conventions** (*Fluency* in v1) — grammar, spelling, punctuation, register, inconsistency, character encoding, …
  - **Terminology** — non-standard term / inconsistent term use
  - **Style** — e.g. awkward, unidiomatic, organizational style
  - **Locale conventions** — date/currency/address/phone/name/time formats
  - **Audience appropriateness** (*Verity*) — content inappropriate/invalid for locale or audience
  - **Design and markup** — formatting, markup, UI integration
  - "MQM-Core" is the widely used 2-level subset; "MQM-Full" is the complete tree.
- **Severity levels** (MQM 2.0 example): Neutral (0), Minor (1), Major (5), Critical (25) penalty points. Neutral = preference or translator not at fault. **A single critical error often forces a FAIL.**
- **WMT practical typology** (Google/Unbabel MQM as used in WMT 2020–2024):
  - accuracy: addition, mistranslation, omission, untranslated
  - fluency: character encoding, grammar, inconsistency, punctuation, register, spelling
  - style: awkward
  - terminology: inappropriate for context, inconsistent use
  - locale convention: address/currency/date/name/telephone/time format
  - other; source error; **non-translation** (segment too garbled to annotate → weight 25)
  - Google limited annotators to **max 5 errors per segment** (choose the most severe).
- **How annotation looks in practice:** annotators see source + translation (with document context), highlight spans, assign category + severity, optionally comment; one rater per segment in WMT (professional translators); stored as TSV with spans (start/end, category, severity, comment) or JSONL error lists.
- **WMT's MQM variant:** only minor/major are actually used by Google (critical mapped to major; Unbabel has some criticals). ESA replaced MQM in WMT25 General MT for most LPs.

Sources: themqm.org (typology, scoring models, values & scores, concrete example); Lommel et al. 2014; Freitag et al. 2021 (`arxiv.org/pdf/2104.14478`); WMT24 metrics findings (§3.1, Table 3); AutoMQM (Table 8/9); Riley et al. 2024 (ESA).

---

## 2. Scoring: which formula to use

### 2.1 Official MQM 2.0 raw linear score
```
APT  = Σ_i Σ_j count(i,j) × SeverityMultiplier(j) × ErrorTypeWeight(i)
PWPT = APT / EWC                        (EWC = evaluation word count)
RQS  = 1 − PWPT        (or 100 − 100·PWPT on a 0–100 scale)
NPT  = PWPT × 1000                      (penalty points per 1,000 words)
```
- Calibrated score exists (maps the raw-score window around the passing threshold to a nicer scale using an Acceptable Penalty Points value). Only needed if we want human-readable 0–100 compliance scores; not what MT metrics are trained on.
- Source: themqm.org "The MQM Scoring Models" (MQM 2.0, April 2024 update); Lommel 2024 multi-range theory paper.

### 2.2 WMT / metrics-community "MQM-like" score
- Segment score (Freitag et al. 2021; AutoMQM; ESA paper):
  `score = −(5·#major + 1·#minor + 0.1·#minor_fluency_punct + 25·#non_translation [+ 25·#critical])`
  - No-error segments score 0. Range nominally 0 to −25 (uncapped in recent years).
  - MetricX trains on the raw 0–25 "badness" scale (0 best); metrics negate it so higher = better.
  - Note: AutoMQM/ESA weight table uses **critical/non-translation = 25**, **major = 5**, **minor = 1**, **minor fluency/punctuation = 0.1**, neutral = 0.
- **System-level MQM score = average of segment scores** (over all annotated segments across systems, or per system).
- **Length problem:** the WMT-style score is additive, not normalized. A document twice as long with the same error rate gets twice the penalty (ESA paper explicitly notes this; "does not scale with different text sizes"). For long-text triplets we must store at least:
  - `penalty_points` (additive, WMT-comparable per segment),
  - `mqm_score_per_1k_words` (= APT / words × 1000, lower is better),
  - `raw_quality_score` (0–100, = 100 − 100·APT/EWC), optionally calibrated.
- **Annotator noise is large** relative to the weights: recommend 10-pass aggregation for LLM judges (GEMBA-MQM V2) and/or multiple annotators for human subsets.

---

## 3. Public MQM data (gold references, calibration & eval)

| Resource | LPs | Notes |
|---|---|---|
| `google/wmt-mqm-human-evaluation` (Apache-2.0) | en-de, zh-en, en-ru, en-es, ja-zh, he-en, en-zh | WMT20–WMT24 expert MQM TSVs (newstest, TED, generalMT), ~147K segments for WMT20–22 across en-de/en-ru/zh-en (per xCOMET table). WMT24: en-de, en-es, ja-zh. |
| WMT QE shared-task MQM data (`WMT-QE-Task/wmt-qe-2022-data`, WMT23/24 QE data) | en-de, zh-en, en-es, en-hi, he-en | Train/dev/test with span-level MQM; used for word/span-level error detection tasks. |
| MLQE-PE (CC0 code; 11 LPs) | high/medium/low-resource | DA + post-edits + word-level good/bad for all; MQM subset for en-de, en-ru, zh-en, he-en (tens of thousands of segments). |
| `RicardoRei/wmt-mqm-error-spans` (HF) | en-de, zh-en, en-ru + xCOMET hallucinations | Convenience conversion of WMT MQM as spans: `src, mt, ref, annotations[{start,end,severity,text}], lp`. |
| Bio-MQM (`amazon-science/bio-mqm-dataset`) | 11 LPs, biomedical | 19k test + 6k dev, domain-shift study. |
| DEMETR, IndicMT | de-en, zh-en, en-de etc. / Indic | Challenge sets with error type labels (Karpinska et al. 2022); used by xCOMET (22K samples). |
| WMT25 | docs, mostly ESA | General MT human eval moved to document-level paragraphs + **ESA** (0–100 score + minor/major spans) for most LPs, MQM for 2 LPs. |

Notes:
- WMT MQM is **sparse and skewed**: mostly minor/major errors, few criticals, high-quality LLM outputs have few errors; en-es WMT24 triplets with multiple errors are rare (XQ-MEval).
- Always check the license of every source corpus before redistributing text (Google repo is Apache-2.0; other corpora vary).
- The Google repo's exact weights for `mt_metrics_eval.converters.score_mqm`: `"major:5 minor:1 No-error:0 minor/Fluency/Punctuation:0.1"`.

---

## 4. LLM-as-MQM-judge: prompts, models, evidence

### 4.1 GEMBA-MQM (Kocmi & Federmann, WMT 2023)
- GPT-4, **3 fixed few-shot examples** (en-de, en-cs, zh-en) usable for any language pair; no per-language prompt engineering.
- System: *"You are an annotator for the quality of machine translation…"*
- User template: source in triple backticks, translation in triple backticks, list of error categories (accuracy: addition, mistranslation, omission, untranslated text; fluency: character encoding, grammar, inconsistency, punctuation, register, spelling; style: awkward; terminology: inappropriate for context, inconsistent use; non-translation; other; no-error), severity definitions (critical blocks comprehension; major disrupts flow but meaning recoverable; minor doesn't hinder comprehension).
- Assistant answer format (plain text, severity header then `category - "quoted span"`):
  ```
  Critical:
  accuracy/addition - "of high-speed rail"
  Major:
  accuracy/mistranslation - "go to the reviews"
  Minor:
  style/awkward - "etc.,"
  ```
- Score = weighted sum of severities (25/5/1). Top system-level accuracy in WMT23 (96.5% pairwise acc per its table).
- Code: `MicrosoftTranslator/GEMBA` (CC BY-SA 4.0), `gemba/gemba_mqm_utils.py`.

### 4.2 GEMBA-MQM V2 (Junczys-Dowmunt, WMT 2025) — current best-known prompt
- Model: **GPT-4.1-mini**, temperature 0.4, JSON output enforced.
- System prompt defines severity + error types and includes the **full source-document context**; input is a JSON object `{source_language, source, target_language, target}`; one segment per call (segments split on newlines); output JSON has `errors` → `critical/major/minor` lists of `{type, desc}` (short error descriptions, **not** character spans — span marking is too hard for generative LLMs).
- Scoring: weights 25/5/1 (minor punctuation 0.1), negate for "higher is better"; "badness" = 25·crit + 5·major + 1·minor (+0.1 punct).
- **Variance reduction:** judge each segment **10 times**, drop outliers beyond 2σ, aggregate with reciprocal-rank weighted average (RRWA) — best score gets weight 1/1, next 1/2, etc.
- Results: **ranked 1st by average correlation on WMT24 MQM test sets** (en-de, en-es, ja-zh) in their evaluation; on WMT25 official Task 1 it was a top primary submission (avg corr 0.700, rank 3; LLMs strong at system level). Segment-level performance strong; system-level aggregation still open.
- Key idea for us: **JSON-first prompting + full document context + repeated sampling**.

### 4.3 AutoMQM (Fernandes et al., WMT 2023, Google)
- PaLM-2; asks the LLM to **identify and classify errors first**, then derives the score algorithmically (never ask the model for a score directly).
- Few-shot examples sampled from human MQM annotations; fine-tuning experiments; error-first prompting beats score-prediction prompting, especially for larger models.
- Span evaluation: span precision, major-error recall, MCC.
- Weight table (Table 9) is the cleanest published MQM weight spec (see §2.2).

### 4.4 Other evidence on what works
- **WMT24 metrics task** ("Are LLMs breaking MT metrics?"): fine-tuned neural metrics still top — MetaMetrics-MT 0.725, MetricX-24-Hybrid 0.721, XCOMET 0.719 avg corr; reference-free GEMBA-ESA 0.711. MQM is the gold standard used for official evaluation.
- **WMT25 metrics task** ("Linguistic diversity is challenging and references still help"): LLMs very strong at system level; reference-based baselines (YiSi-1, chrF, BERTScore) outperform LLMs at segment level; **auto-raters still struggle with precise error detection, span annotation, severity classification**, with big variation across LPs. Task 2 (span-level error annotation) remains hard.
- **NVIDIA WMT25** (open-weight judges, Qwen3): Qwen-MQM sys 0.736 / seg 0.356; GEMBA-MQM/ESA 0.809 / 0.362; Llama-MQM 0.674 / 0.230; Gemma failed to follow MQM instructions. Open-weight MQM judges are viable at system level, weaker at segment level.
- **FSP paper** (Domhan & Zhu, EMNLP 2025): Qwen2.5-14B/32B and DeepSeek-V3 respond well to FSP on long docs.
- **Error span explanations** (chain-of-thought style: explain the error, then assign category/severity) improve ranking accuracy (FSP paper App. B.2; Lu et al. 2023 EAPrompt).
- **PPbMQM** (Wang et al., 2026, GPT-4o annotator → train COMET): simplify typology to top-level categories + omission; prompt with a 1–5 severity scale and **discard low-severity** outputs; **LLMs over-flag**: gold 1.59 errors/segment vs GPT-4o 3.29; major/minor ratio 0.27 (gold) vs 0.66 (GPT-4o) / 1.24 (GPT-4 Turbo). COMET trained on synthetic labels matches human-labelled baselines on zh-en/en-de segment QE.
- **Human/LLM annotation study** (2026): both humans and LLMs are challenged; humans struggle with fine-grained MQM and low-resource LPs; LLMs struggle with minor errors, wrong language variants, and span annotation. LLM agreement can exceed human-human for some tasks but is unreliable overall.

---

## 5. Long-text / document-level MQM — the core challenge

- **LLMs are not length-invariant** (Domhan & Zhu, EMNLP 2025, "Same evaluation, more tokens"):
  - Whole-document evaluation produces ~300 output tokens vs ~1000 when concatenating segment-level annotations; far fewer error spans are detected.
  - System ranking accuracy drops with input length for GPT-4o and Claude 3.5 Haiku (and others).
  - **FSP (Focus Sentence Prompting):** put full source + target docs in the prompt, ask the model to evaluate **one sentence at a time** (iterate over sentences). No sentence alignment needed; improves ranking accuracy (+12% for Qwen2.5-14B on 5doc vs GEMBA 3-shot); FSP + GPT-4o ranks 2nd among WMT24 official submissions. Overhead mitigated by prompt caching. **Can't penalize omitted whole sentences** → pair with GMFT or alignment.
  - **GMFT:** fine-tune GPT-4o on 43,307 granularity-matched examples derived from WMT23 (35,472 seg / 6,530 doc / 1,305 5doc) → mitigates length bias with a little data.
  - **GMICL-5** (5 granularity-matched demos) gives only marginal gains. Direct-assessment prompts remain length-sensitive; DA + FSP works.
- **GEMBA-MQM V2** handles length by keeping the full source document in the system prompt but feeding one line/segment per request (no previous-segment history).
- **NVIDIA WMT25** for unsegmented docs: sentence segmentation + alignment + segment metrics works more robustly than raw long-context LLM judging; relative evaluation (all candidates at once) with Qwen3 + two-stage evaluate-then-refine improves correlations.
- **SEGALE** (NVIDIA, EMNLP 2025): sentence segmentation + alignment lets any metric evaluate arbitrary-length / book-length translations and handles over-/under-translation; many open-weight LLMs silently fail at their claimed max context.
- **WMT24 doc structure:** 8.8–75.9 segments per doc (news/literary/social/speech). Gold doc-level MQM = sum of segment-level annotations; system score = average over annotated segments.
- **Takeaway for triplets:** never ask a single whole-document call for a document MQM score as ground truth. Score at sentence/segment level (by construction with injected errors, or by FSP / GEMBA-V2 line-by-line), then roll up; store length-normalized metrics; make sure the sum matches visible errors (a judge trained on our data might learn to only look at the end / near the score point).

---

## 6. Synthetic MQM data — prior art and lessons

### 6.1 Perturbation / error injection (known ground truth)
- **SMAUG** (Unbabel): corrupts translations with addition of text, negation, mask in-filling, named-entity swap, number swap → used by xCOMET for stress tests; synthetic errors are localized with exact spans.
- **xCOMET** (Guerreiro et al., TACL 2024): 194K MQM training samples, 14 LPs — WMT 147K, IndicMT 7K, DEMETR 22K, MLQE-PE hallucinations 1.7K, synthetic hallucinations 16K. Synthetic: *detached* hallucinations (replace with random/unrelated sentence, score 0) and *oscillatory* hallucinations (repeat a 2–4-gram 1–10 times); trained with a 3-phase curriculum (DA → MQM span+score → high-quality MQM).
- **MetricX-23/24/25** (Google): synthetic training examples targeting failure modes — empty translation, gibberish, unrelated/fluent-but-wrong, undertranslation, duplication, missing punctuation, reference-match; plus DEMETR challenge set. Synthetic data clearly improves robustness (MetricX-24 table: big jumps on gibberish/unrelated/undertranslation/duplication).
- **Coverage synthetic data** (Bawden? / "As Little as Possible, as Much as Necessary", ACL 2022): delete constituents from source, translate full vs partial source → natural over-/under-translation pairs.

### 6.2 Reference-conditioned generation with model-derived severity
- **MQMQE** (Geng et al. 2023): randomly mask spans in the reference, replace with negative samples from a translation model, severity derived from generation probability thresholds.
- **DCSQE** (ACL 2025, "Alleviating Distribution Shift in Synthetic Data for MT QE"): constrained beam search + reference guidance; **separate generator and annotator models** (a model shouldn't annotate its own output); token-level OK/BAD from edit alignment → severity from annotator probability thresholds → **shortest phrase covering consecutive error tokens** (mimics human span-level annotation). Motivation: synthetic QE data suffers **distribution shift** (unnatural errors, labels misaligned with human preferences) — outperforms CometKiwi/InstructScore/MQMQE in their setting.
- **InstructScore** (Xu et al. 2023): GPT-4 generates errors with specified severities conditioned on the reference; LLaMA fine-tuned into an explainable metric (English–German; synthetic data later converted for other LPs by DCSQE authors). Its generated errors "look unnatural" compared to real MT errors (DCSQE observation), though fluent.

### 6.3 LLM as annotator / judge for synthetic labels
- **PPbMQM** (2026): GPT-4o generates MQM-style annotations for real translations → train COMET QE; simplified 6-category typology; severity scale trick to counter over-flagging; competitive with human-labelled training data.
- **QUANTA / MIZAN** (2026, Arabic): 9,032 instances = 738 real expert + 7,856 GPT-4o synthetic MQM-compatible error annotations with anchor-guided construction (error must be structurally realized), cross-vendor LLM audit, dual-annotator validation (ACW AC1 0.97 synthetic / 0.83 real). Findings: real data ≈12× more sample-efficient than synthetic; combining real + synthetic is best; anchor constraints are decisive.
- **XQ-MEval** (2026): synthetic controlled "triplets" spanning combinations of semantic error types to benchmark translation metrics cross-lingually; notes cross-lingual scoring bias in real MQM data.
- **MT-RewardTree / GRRM / ReMedy / fine-grained reward work** (2024–2026): MQM scores/labels used as reward signals; "GQM" (group/relative preference) beats pointwise MQM judging for LLM-as-judge; token-level supervision helps. Evidence that MQM-scored long-text triplets would be useful as reward-model / judge training data, but pointwise labels are noisy.

### 6.4 Lessons for a synthetic MQM generator
1. **Exact labels via injection, realism via generation.** Pure injection gives perfect spans/severities but unnatural errors; pure LLM generation is natural but labels are noisy. Best pipelines combine both and validate.
2. **Avoid self-annotation.** Generator ≠ annotator (DCSQE); cross-vendor LLM auditing (QUANTA) to limit self-preference bias.
3. **Calibrate the judge against real MQM gold** (WMT22–24) before trusting it as a labeler: check error counts/segment, severity mix, category mix, and correlation with human scores.
4. **Control class/severity balance.** Real MQM is dominated by minor/major with almost no criticals; LLMs over-flag minor errors and inflate major/minor ratio. Decide target distribution (e.g., match WMT-like distribution for eval realism vs balanced for training).
5. **Human audits on a stratified subset** (e.g., 200–500 segments/document excerpts) and report inter-annotator / annotator–LLM agreement (Krippendorff α, pairwise span/category/severity agreement).
6. **Keep provenance** for every candidate translation: which MT systems / LLMs / prompts / temperatures produced it; synthetic perturbations vs natural output.
7. **Long-text pipeline:** annotate segments with document context (FSP/GEMBA-V2), then roll up; include omissions and document-level errors separately (FSP can't see omitted sentences; use alignment / GMFT check).
8. **Leakage & contamination:** don't source documents from WMT test sets / benchmarks you'll evaluate on; record sources and licenses.

---

## 7. Implications for our dataset design (to discuss)

### 7.1 Possible meaning of "long-text triplets with MQM scores at the end"
- Option A — **quality contrast triplet**: `(source_doc, translation_A, translation_B)` + MQM annotation/score for each (e.g., A high quality, B degraded). Target output ends with the two scores (and optionally error lists/reasoning). Trains a judge/critic or preference reward model.
- Option B — **reference triplet**: `(source_doc, reference, hypothesis)` + MQM score/annotation. Standard metric-training / QE shape.
- Option C — **single translation + score**: `(source_doc, hypothesis)` → MQM score at end (most "scores at the end" prompting formats for LLM judges). "Triplet" would then be (system/template, source, target) or (src, tgt, label). **Needs confirmation.**

### 7.2 Sketch of a build pipeline (for discussion, not yet committed)
1. **Source docs:** long, multi-paragraph documents from permissively licensed corpora (news, literary, social, speech) in chosen LPs; 800–2,000+ source words; keep paragraph/sentence IDs.
2. **Candidates per doc:** 2–3 translations from diverse systems across quality tiers (strong LLM, mid MT, weak/older system, or LLM prompted with constrained quality), plus an optional human reference; dedupe.
3. **Labeling (two-track):**
   - *Track 1 — controlled errors:* start from a strong translation, inject MQM-typed errors per a planned matrix (category × severity × count), record exact spans and gold weights by construction. Verify fluency/naturalness and that no unintended errors exist (second judge / back-translation check).
   - *Track 2 — natural outputs:* annotate with GEMBA-MQM V2-style judge (JSON, full doc context, segment-by-segment/FSP), 5–10 samples + aggregation; cross-check with open-weight judge (Qwen3/DeepSeek) and xCOMET/MetricX scores; escalate disagreements to a second annotator / human audit.
4. **Roll-up:** per-segment MQM errors → document-level `penalty_total` (WMT additive), `penalty_per_1k_words`, `raw_quality_score` (0–100), error counts by category/severity, quality band.
5. **Rendering:** JSONL record + a text template ending with the score/annotation (as requested), e.g. `... Translation: ... MQM score: -37 (per 1k words: -12.4)` + error list or summary.
6. **Validation:** meta-evaluate on real WMT MQM (system/segment pairwise accuracy, Spearman/Kendall), human audit, label-distribution comparison, length-invariance check (score × word count correlation should be ~0).
7. **Splits & release:** train/dev/test by source document; decontaminate against WMT; document licenses.

### 7.3 Open questions for the user
1. What does "triplet" mean exactly (A/B/C above), and is "score at the end" just the SFT-style target format?
2. Primary purpose: training a judge/LLM critic, a reward model (RL/rerank), a trained metric (COMET-like), or a benchmark?
3. Languages / domains / target length (words or tokens) / dataset size?
4. Reference-free or reference-based? Source documents from public corpora or generated?
5. Which score convention: WMT additive (`−(5M+m+0.1p)`) vs length-normalized per-1k-words vs official 0–100 raw quality score vs all stored?
6. Error granularity in labels: score only, score + error spans, or full error list + explanation + score?
7. Budget & model access: API models (GPT/Claude/Gemini) vs open weights (Qwen3, DeepSeek-V3, etc.)? Can we do human audits?
8. Do we need segment-level / error-span supervision too, or only doc-level scores?

---

## 8. References (selected)

- MQM Council: typology, scoring models, values & scores — https://themqm.org/ ; https://themqm.org/error-types-2/the-mqm-scoring-models/ ; https://themqm.org/error-types-2/values-and-scores
- Lommel, Uszkoreit, Burchardt (2014). Multidimensional Quality Metrics (MQM): A Framework for Declaring and Describing Translation Quality Metrics. Tradumàtica.
- Freitag et al. (2021). Experts, Errors, and Context: A Large-Scale Study of Human Evaluation for Machine Translation. TACL. https://arxiv.org/pdf/2104.14478 — data: https://github.com/google/wmt-mqm-human-evaluation
- Kocmi & Federmann (2023). GEMBA-MQM: Detecting Translation Quality Error Spans with GPT-4. WMT 2023. https://aclanthology.org/2023.wmt-1.64/ — code: https://github.com/MicrosoftTranslator/GEMBA
- Junczys-Dowmunt (2025). GEMBA-MQM V2: Ten Judgments Are Better Than One. WMT 2025. https://aclanthology.org/2025.wmt-1.67/
- Fernandes et al. (2023). The Devil Is in the Errors: Leveraging LLMs for Fine-grained MT Evaluation (AutoMQM). WMT 2023. https://aclanthology.org/2023.wmt-1.100/
- Freitag et al. (2024). Are LLMs Breaking MT Metrics? Results of the WMT24 Metrics Shared Task. https://aclanthology.org/2024.wmt-1.2/
- Findings of the WMT25 Shared Task on Automated Translation Evaluation Systems. https://aclanthology.org/2025.wmt-1.24/
- Kocmi et al. (2024). Error Span Annotation: A Balanced Approach for Human Evaluation of MT. WMT 2024. https://www2.statmt.org/wmt24/pdf/2024.wmt-1.131.pdf
- Domhan & Zhu (2025). Same evaluation, more tokens: On the effect of input length for MT evaluation using LLMs. EMNLP 2025. https://arxiv.org/html/2505.01761v2
- Guerreiro et al. (2024). xCOMET: Transparent MT Evaluation through Fine-grained Error Detection. TACL. https://aclanthology.org/2024.tacl-1.54.pdf
- Juraska et al. (2024). MetricX-24: The Google Submission to the WMT 2024 Metrics Shared Task. https://aclanthology.org/2024.wmt-1.35.pdf
- Xu et al. (2023). InstructScore: Towards Explainable Text Generation Evaluation with Automatic Feedback. EMNLP 2023.
- Geng et al. (2023). MQMQE (synthetic MQM for QE) — as cited in DCSQE.
- DCSQE / "Alleviating Distribution Shift in Synthetic Data for Machine Translation Quality Estimation" (ACL 2025). https://aclanthology.org/2025.acl-long.373.pdf
- Wang, Arnoult, Kamran (2026). Large Language Models as Annotators for Machine Translation Quality Estimation (PPbMQM). https://arxiv.org/html/2603.10775
- QUANTA / MIZAN (2026). https://javierosorio.net/research/Alshammari_2026_Quanta.pdf
- NVIDIA-NeMo's WMT 2025 Metrics Shared Task Submission. https://aclanthology.org/2025.wmt-1.66.pdf
- SEGALE (2025). Extending Automatic Machine Translation Evaluation to Book-Length Documents. https://aclanthology.org/2025.emnlp-main.1645.pdf
- Fomicheva et al. (2022). MLQE-PE. LREC 2022. https://aclanthology.org/2022.lrec-1.530/
- wmt-mqm-error-spans: https://huggingface.co/datasets/RicardoRei/wmt-mqm-error-spans ; bio-mqm: https://github.com/amazon-science/bio-mqm-dataset
- ReMedy (EMNLP 2025) https://aclanthology.org/2025.emnlp-main.217.pdf ; GRRM (2026) https://arxiv.org/html/2602.14028v2 ; MT-RewardTree (2025) https://arxiv.org/html/2503.12123v2
