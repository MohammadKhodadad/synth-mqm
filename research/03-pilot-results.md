# Pilot results — long docs from Wikipedia CX + MQM-typed perturbations

Run date: 2026-12-16. CX dump snapshot: `20261211`. Code: `synth_mqm/cx.py`, `synth_mqm/perturb.py`, `synth_mqm/scoring.py`, `scripts/run_pilot.py`. Outputs (gitignored): `data/pilot/<lp>/` (`pilot_docs.jsonl`, `pilot_candidates.jsonl`, `summary.json`, `report.md`, `preview.md`).

## 1. What the pilot does

1. `cxpublishedtranslations` metadata (titles, URLs, dates, human/MT stats) + latest CX text dump for a directed pair.
2. Rebuild full documents from section records: `source_text`, raw `mt_text`, human post-edited `target_text`; compute source/target words, sections, MT coverage, MT→target word edit rate (PE proxy), MT engines.
3. Filter: main namespace, non-list/disambiguation titles, ≥ N source words (600 for en→is, 800 for en→cs), ≥ 8 sections, MT coverage ≥ 0.95 of source words, target/source length ratio 0.5–2.0, PE edit rate 0.05–0.9, prose ratio ≥ 0.6 (share of non-citation sentences).
4. Per selected doc: 1 clean human PE candidate, 1 raw MT candidate (unlabeled + proxy stats), and 15 perturbed candidates (one error each, exact char spans, gold MQM category/severity/weight/score; two omission ops apply only where a parenthetical / truncatable clause exists). Full taxonomy: `research/04-perturbation-taxonomy.md`.
5. Outputs: docs JSONL, flat candidates JSONL, report, preview, summary.

## 2. Funnel and stats

| | en→is | en→cs | en→de |
|---|---:|---:|---:|
| API translations | 871 | 10,660 | 13,322 |
| Dump section records | 5,256 | 113,252 | 192,432 |
| Docs reconstructed | 858 | 10,266 | 12,727 |
| Main-namespace docs | 843 | 8,946 | 9,632 |
| Docs passing filters | **21** | **710** | **0** |
| Docs in pilot | 21 | 12 (spread over length) | — |
| Pilot candidate rows | 350 | 199 | — |
| — clean PE / raw MT / perturbed | 21 / 21 / 308 | 12 / 12 / 175 | — |

Selected docs (pilot):

| Metric | en→is (n=21) | en→cs (n=12) |
|---|---|---|
| Source words: median / p90 / max | 1,381 / 2,770 / 6,537 | 1,184 / 1,924 / 9,110 |
| Target words: median / p90 / max | 1,258 / 2,767 / 5,862 | 1,141 / 1,529 / 5,320 |
| Source sections: median / p90 / max | 19 / 40 / 69 | 18.5 / 24 / 86 |
| MT coverage (word share): median | 1.0 | 1.0 |
| PE edit rate MT→target (proxy): median / p90 / max | 0.46 / 0.68 / 0.81 | 0.33 / 0.44 / 0.76 |
| MT engines (sections in selected docs) | Google 132, Flores 336, MinT 44 | Google 301 |

**en→is works end-to-end**: 21 long docs, 350 candidates, 308 with exact gold labels; pure stdlib + `requests`, 2 s runtime after cached download. Example target titles: Heyrnarfræði (Audiology), Timothy Snyder, Isabella Bird, Lady Hester Stanhope, Jeanne Baret, Sveitarfélagið El Hatillo, Orangefljót (Orange River)…

**en→cs works too and scales**: 10,266 docs reconstructed, 710 pass filters, 12 chosen for the pilot (199 candidates). 25 s runtime with cached metadata (first metadata fetch ≈ 2 min because of 22 API pages).

**en→de fails the default filter — informative, not a bug**: German Wikipedia editors translate from scratch almost always. Only **160 / 9,632** main-namespace docs have *any* MT section, **134** have ≥ 95% MT coverage, and only ~14 long docs (≥ 600 source words) have any MT. CX for en→de is a human-translation corpus, **not** an MT corpus. For high-resource targets we either need our own MT systems to produce candidates from the CX source docs, or drop raw-MT coverage to 0 and use the human target as the reference/clean tier.

### MT usage varies sharply by target wiki (dump-only probe, before namespace/prose filters)

| Pair | Dump docs | Any MT | MT coverage ≥ 0.95 | ≥ 600 src words | Pass length/MT/PE/section filters (pre-namespace) |
|---|---:|---:|---:|---:|---:|
| en→cs | 10,266 | 9,875 | 6,631 | 3,569 | **1,317** (after metadata+prose: 710) |
| en→da | 5,783 | 5,608 | 3,653 | 1,858 | **917** |
| en→nb | 6,645 | 5,903 | 3,630 | 2,076 | **409** |
| en→sv | 5,764 | 5,102 | 3,464 | 1,609 | **369** |
| en→fi | 2,322 | 2,177 | 1,317 | 867 | **241** |
| en→is | 858 | 448* | 448* | ~30 | 24 (pre-prose: 24 → 21 after prose/filter tweaks) |
| en→de | 12,727 | 160 | 134 | — | 0 |

\* en→is numbers are over all 858 reconstructed docs (843 main-namespace); 24 docs passed the first filter version, 22 after dropping list/disambiguation titles, 21 with the prose-ratio filter. North Germanic / Czech / Finnish target wikis are MT-heavy (Google, Yandex, MinT, Flores/NLLB seen in dumps). Kinds of engines observed overall: Google, Flores (NLLB), MinT, Yandex.

## 3. Perturbation inventory (pilot) — 15 deterministic ops

All operations are deterministic, language-agnostic, apply to the clean PE text and record exact char offsets + MQM type/severity/weight. Batch 1 = first 9 ops (from the initial pilot); batch 2 = 6 added ops (typography/spelling + omission variants). Full research mapping of DEMETR (35 perturbations), SMAUG, xCOMET and MetricX failure modes, plus batch-3 plans, is in `research/04-perturbation-taxonomy.md`.

| Op | Batch | MQM type | Severity | Weight | What it does | Research origin | Applied (is / cs) |
|---|---|---|---:|---|---|---|---|
| `num_swap` | 1 | accuracy/mistranslation | major | 5 | one digit of a number changed (inside prose sentences; skips citations/URLs) | SMAUG `transf-swp-num`; DEMETR #10 incorrect numeric | 21/21 · 12/12 |
| `ne_swap` | 1 | accuracy/mistranslation | major | 5 | named entity replaced by another entity (same doc or pool) | SMAUG `transf-swp-ne`; DEMETR #9 replaced NE | 21/21 · 12/12 |
| `punct_delete` | 1 | fluency/punctuation | minor | 0.1 | sentence-final period removed (guards abbreviations/list fragments) | DEMETR #27; SMAUG `transf-del-punct-span` | 21/21 · 12/12 |
| `word_swap` | 1 | fluency/grammar | minor | 1 | two adjacent words swapped | DEMETR #14 switched word order | 21/21 · 12/12 |
| `span_repeat` | 1 | accuracy/addition | major | 5 | 2–4 word span repeated three times | xCOMET oscillatory hallucination; DEMETR #1/#2 word repetition | 21/21 · 12/12 |
| `sentence_duplicate` | 1 | accuracy/addition | major | 5 | one sentence duplicated | MetricX duplication | 21/21 · 12/12 |
| `sentence_delete` | 1 | accuracy/omission | major | 5 | one sentence omitted | DEMETR omissions (#20–24); MetricX undertranslation | 21/21 · 12/12 |
| `untranslated_insert` | 1 | accuracy/untranslated | major | 5 | 3–7 word source-language chunk inserted at a sentence boundary | DEMETR #4 untranslated word/codemix | 21/21 · 12/12 |
| `unrelated_insert` | 1 | accuracy/addition | critical | 25 | sentence from another doc inserted (detached hallucination) | xCOMET detached hallucination; DEMETR #33; SMAUG insertion | 21/21 · 12/12 |
| `char_typo` | 2 | fluency/spelling | minor | 1 | one character deleted or two adjacent characters transposed inside a long word | DEMETR #25 misspelled word / #26 deleted character | 21/21 · 12/12 |
| `punct_add` | 2 | fluency/punctuation | minor | 0.1 | existing comma duplicated (extra punctuation) | DEMETR #28 added punctuation | 21/21 · 12/12 |
| `case_error` | 2 | fluency/spelling | minor | 1 | sentence-initial capital letter lowercased | DEMETR #30/#31 lowercased sentence / first word lowercased | 21/21 · 12/12 |
| `parenthetical_delete` | 2 | accuracy/omission | major | 5 | parenthetical phrase (3–18 words) omitted (skips year-only parentheses) | DEMETR #5 omitted PP / #20 omitted adj-adv; coverage deletion | 15/21 · 8/12 |
| `word_drop` | 2 | accuracy/omission | major | 5 | one content word (alphabetic, length ≥ 6) deleted | DEMETR #21–#24 omitted content verb/noun/subject/NE | 21/21 · 12/12 |
| `sentence_truncate` | 2 | accuracy/omission | major | 5 | final clause removed at a top-level punctuation boundary before a clause starter (15–55% of words dropped) | MetricX undertranslation (words removed from end) | 20/21 · 11/12 |

Pilot totals after batch 2: **en→is = 350 candidate rows** (21 PE + 21 raw MT + 308 perturbed gold); **en→cs = 199 rows** (12 + 12 + 175). 13 of 15 ops apply to every doc in both pairs; `parenthetical_delete` and `sentence_truncate` apply only where a suitable parenthetical / clause boundary exists.

**Not yet implemented (need language-aware tools/models; see `research/04-perturbation-taxonomy.md` §4):** negation flip (DEMETR #8, SMAUG `transf-neg`), antonym substitution (#7), hypernym / too-general word (#3), gender pronoun (#11), tense/aspect (#17/#18), case (#15), preposition/article (#16), PoS shift (#13), interrogative change (#19), omitted conjunction/subject/NE (#12, #23, #24), plausible content insertion, mT5/LLM mask in-fill (SMAUG), generated NE/number swaps, word-level codemix replace. SMAUG (`unbabel-smaug`, Apache-2.0) provides Stanza-NER/mT5-based transforms; DEMETR (`marzenakrp/demetr`, MIT) ships 31K human-verified perturbed examples. Also planned: trivial typography/stress variants (tokenized sentence, shuffled words, gibberish/empty/whole-doc-unrelated), multi-error candidates (2–4 errors each), and natural-error MT scoring via the LLM judge.

Pilot weight choices are explicit in `source_inspiration`: localized content errors = major (5), only the unrelated-sentence insertion = critical (25); DEMETR labels most content perturbations critical — we can switch with one table edit.

## 4. Example output

Perturbed candidate (`num_swap`, en→is, doc "Heyrnarfræði"): a year in a prose sentence changed (`1946` → `6946`), span = the number, MQM `accuracy/mistranslation` / major / 5. Rendered draft record ("score at the end"):

```text
Source (en):
<source document>

Translation (is):
<candidate translation>

MQM annotation: penalty_total=5.0; penalty_per_1k_words=9.84; raw_quality_score=99.02/100; errors=[accuracy/mistranslation (major): "6946"]
```

Real MT vs PE example from the same CX data (Audiology, engine Google): raw MT has real errors (e.g. translates "Audiology" as "Hljóðfræði" = acoustics, wrong term; "Audiologists" left untranslated mid-sentence; garbled test names) that the human post-edit fixes ("Heyrnarfræði", "heyrnartæknalæknar"…) — exactly the natural-error signal we want for the unlabeled/MT tier and for calibrating a judge.

## 5. Quality notes / issues found

- **Citations and reference lists are a real trap.** On en→cs, early perturbation targets hit "Archived from the original…", "Retrieved December…" and citation titles. Fixed by a junk-sentence filter (markers, quote-initial lines, lowercase fragments after abbreviations) and a `prose_ratio ≥ 0.6` doc filter. Remaining: some articles start with Wikipedia maintenance-template prose ("Pokud od poslední editace…" / "Chybí svobodný obrázek.") — needs template/hatnote stripping.
- **Section 0 is often a flattened infobox.** Perturbations now pick targets from real prose sentences, but the full doc text still contains infobox residue; for MQM scoring of the raw MT candidate we'll want a cleaned doc (or per-section annotation skipping infobox/heading sections).
- **PE edit rate is high** (median 0.46 en→is, 0.33 en→cs) — CX targets are heavily post-edited production MT, so natural errors are plentiful; it is a proxy (word-level edit distance), not HQM.
- **PE text is not a guaranteed MQM-clean reference.** Marked `clean_seed_assumed`. Needs a small human audit or judge check before treating as 0-error gold.
- **Language-agnostic NE heuristic** occasionally picks technical acronyms/titles ("PhD", "Hours") — acceptable for a pilot; improve with a multilingual NER model (Stanza/mT5) later.
- **No LLM judge was run** (no API keys in the environment). Raw MT rows are `unlabeled_proxy_only`; any MQM scoring of natural MT awaits GEMBA-MQM V2-style judging (we have the prompt design from the research).
- Licensing: CX corpora / Wikipedia text is CC BY-SA 4.0 (attribution + share-alike); keep source URLs with every record.

## 6. What we got out of it

- Proof that **Wikipedia CX gives real, long, section-aligned `(source, raw MT, human PE)` documents** suitable for synth-mqm — with zero scraping: one dump + one API call per 500 docs.
- A working, reproducible pipeline with two real pilot sets: **33 long docs (en→is 21, en→cs 12)** → **549 candidate rows** (33 PE seeds, 33 raw-MT docs with proxy stats, **483 gold-by-construction perturbed docs with exact MQM type/severity/span/weight + doc scores**, generated by 15 perturbation ops).
- A map of which language pairs are MT-rich in CX (cs, da, nb, sv, fi, is, …) vs human-translation-only (de), which determines how we scale and where we need our own MT generators.
- Confirmation that perturbation research (DEMETR/SMAUG/xCOMET/MetricX) maps cleanly onto long docs when targets are restricted to prose and spans are computed exactly.

## 7. Next decisions for scaling

1. **Pairs**: pick 3–5 MT-rich target languages (e.g. cs, da, nb, sv, is) + optionally a high-resource pair (de/es/fr) where we generate our own candidate translations from CX source docs.
2. **Judge**: run a GEMBA-MQM V2-style LLM annotation pass over raw MT candidates (and PE audits) to get natural-error labels and compare with perturbation labels.
3. **Cleaning**: strip infobox/template/heading/reference sections from CX docs before scoring and rendering.
4. **Perturbation coverage**: batch 2 added 6 deterministic typography/omission ops (15 total). Batch 3 (see `research/04-perturbation-taxonomy.md` §4): LLM/SMAUG-style language-aware ops (negation, antonym, hypernym, tense/aspect, case, gender pronoun, preposition/article, PoS shift, mask in-fill, generated insertions), trivial stress variants, multi-error candidates (2–4 errors each).
5. **Schema & format**: freeze the record schema, score convention (additive WMT vs per-1k-words vs 0–100) and the final SFT rendering format; decide whether "triplet" = PE + MT + perturbed or `(source, A, B)` pairs.
6. **Audit**: sample 100–200 segments for human MQM/error verification; report agreement.

## 8. Reproduce

```powershell
cd synth-mqm
pip install -r requirements.txt
python scripts/run_pilot.py --src en --tgt is                 # 21 docs, 350 candidates
python scripts/run_pilot.py --src en --tgt cs --max-docs 12 --min-source-words 800
```

## 9. Quality ladder: BETTER / DEFAULT / WORSE (agent improver demo)

Per document we now define a three-tier ladder:

| Tier | Source of text | Labels / status |
|---|---|---|
| **BETTER** | Agent "improver" pass over DEFAULT against the source: conservative, minimal edits, each with an MQM category, severity and rationale | `agent_claimed_improvement` — rationales only, **not yet independently judged** |
| **DEFAULT** | Published human post-edited CX translation (`target_text`) | `clean_seed_assumed` (0 penalty baseline) |
| **WORSE** | Perturbed copies of DEFAULT (15 ops, one gold error each) | `gold_by_construction` — exact span, type, severity, weight |

`scripts/agent_improve.py` has two subcommands:

- `prepare --lp en2is --doc-ids ...` writes `data/pilot/<lp>/improve/input/{docs.jsonl, INSTRUCTIONS.md}` and creates `improve/output/`.
- `ingest --lp en2is` validates each `improve/output/<doc_id>.json` (doc_id match, each `original` occurs exactly once, sequential application reproduces `improved_text`, allowed categories/severities, paragraph breaks preserved), computes word-diff stats and writes `data/pilot/<lp>/agent_improved.jsonl` (tier `better`, `candidate_text`, `default_text`, `edits`, `validation`, `provenance`).

### Demo run (en→is, 3 docs, one general subagent)

| Doc | Title | Edits claimed | Valid / reconstructs | Paragraph breaks | Word similarity | Changed words |
|---|---|---:|---|---|---:|---:|
| 1288174 | Heyrnarfræði (Audiology) | 11 | 11/11 ✓ / ✓ | same | 0.916 | 59 |
| 2096638 | Jaðarkostnaður (Marginal cost) | 10 | 10/10 ✓ / ✓ | same | 0.937 | 49 |
| 2044571 | Bernardo O'Higgins þjóðgarður | 17 | 17/17 ✓ / ✓ | same | 0.944 | 35 |

All 38 edits passed validation with 0 problems. Examples of claimed fixes (spot-checked against the source):

- 1288174: restores omitted "otoacoustic emission measurements", "vestibular" and "peer-reviewed"; fixes `óeðlilegt virkni heyrnarbrauta` → `óeðlileg virkni í jafnvægiskerfinu`; punctuation/grammar fixes.
- 2096638: `Í mögum tilfellum` → `Í mörgum tilfellum`; `jafna 1` → `mynd 1` (source has "Figure 1", no "equation"); restores "even building size is chosen to fit the desired output"; corrects a source-absent addition.
- 2044571: `Andes condor` → `andenkondór`; `Nothofalus` → `Nothofagus`; `grandað` → `nægja til að vagga` for "rock larger vessels"; `á mörkum garðsins` → `á strönd þjóðgarðsins`.

The improver reported uncertainty on some term choices (e.g. Icelandic terms for "otoacoustic emissions", "hyperacusis", "misophonia") and deliberately left some larger missing chunks untouched because they exceed minimal edit spans.

**Important caveat:** BETTER quality is claimed by the same agent that made the edits; it has not been checked by an independent judge/model or a human. The next step is a separate verification pass (different model/vendor or human) scoring BETTER and DEFAULT against the source on the MQM rubric, and only then treating the ordering BETTER > DEFAULT as verified.

### Viewing

`scripts/make_reader.py --lp en2is` renders `data/pilot/en2is/reader.html` with the ladder (BETTER → DEFAULT → WORSE) per doc, the claimed-edit table (original → improved, category/severity pill, rationale), the full BETTER text, the section-by-section source/MT/PE tri-view and the WORSE candidates (deterministic batch 1–2, optional LLM batch 3, doc-level stress variants). Run it after `ingest`; reload the browser tab.

## 10. Batch 3: LLM perturber + doc-level stress variants (implemented, demo run)

Based on the exact recipes from `05-perturbation-methods-and-prompts.md`:

**A. LLM perturber for language-dependent ops** (`synth_mqm/llm_perturb.py`, `scripts/agent_perturb.py`, `data/pilot/<lp>/llm_perturb/`):
- Catalogue of 15 DEMETR/SMAUG ops mapped to MQM type/severity: `negation` (critical), `antonym` (critical), `gender_pronoun` (critical), `omit_subject` (critical), `omit_ne` (critical), `plausible_insert` (critical), `hypernym` (major), `tense` (major), `aspect` (major), `interrogative` (major), `mask_infill` (major), `case` (minor), `preposition_article` (minor), `pos_shift` (minor), `omit_conjunction` (minor).
- Task contract: one prose target sentence per (doc, op) + op instruction + desired category/severity; the agent returns `edited_sentence` (full sentence) + note, or `{"skip": true, "reason": ...}` if the sentence has no locus for the op. Instruction prompt is generated from `llm_perturb.build_instructions()` (adapted from InstructScore Table 12 + SMAUG/InstructScore validators).
- Ingest computes the **exact span mechanically** (longest common prefix/suffix → one contiguous changed region), splices it into the full target document (sentence must be unique in the doc), and validates: edited ≠ original, non-empty, single line, char similarity ≥ 0.55, no newline, no new bracket/mask characters (`<>{}[]_`), no implausible length blow-up. Embedding/rewrites are rejected. Accepted rows are tagged `llm_generated_pending_audit` (span exact by construction; whether the requested error type was truly introduced still needs a second-judge/human audit).
- **Demo run**: en→is docs `1288174` (Heyrnarfræði) and `2096638` (Jaðarkostnaður) × 10 ops = **20 tasks** → **18 accepted, 2 skipped** (`gender_pronoun` in both docs: no gendered pronoun/possessive in the chosen sentence), 0 rejected by validators; similarities 0.95–0.99. Examples: negation `…eru menntaðir…` → `…eru ekki menntaðir…`; antonym `innihalda` → `útiloka`; tense `minnkar` → `minnkaði`; aspect `hljómaði` → `var að hljóma`; hypernym `Heyrnarfræðingur` → `Sérfræðingur`; preposition `fyrir` → `af`; pos shift `notkun` → `nota`; mask infill `í ritum` → `í lögum`; interrogative fronts the finite verb (`Þeir ráðleggja…` → `Ráðleggja þeir…?`).
- **Caveats from the demo**: the 18 rows are pending audit (e.g. `pos_shift` edits can look like agreement errors; `notkun` → `nota` leaves the list slightly ungrammatical; `interrogative` also changes `.` → `?` outside the fronted-verb span; hypernym spans are character-minimal so `Heyrnarfræðingur` → `Sérfræðingur` shows as `Heyrna` → `Sé`). Files: `llm_perturbed_candidates.jsonl` (18 rows), raw outputs in `llm_perturb/output/results.jsonl`.

**B. Document-level stress variants** (`synth_mqm/doc_stress.py`, `scripts/add_doc_stress.py`, `doc_stress_candidates.jsonl`):
| Variant | MQM mapping / weight | Construction |
|---|---|---|
| `doc_empty` | accuracy/non-translation · critical · 25 | empty document |
| `doc_gibberish` | accuracy/non-translation · critical · 25 | replace every word by a random target-language word from other pilot docs (same word count) |
| `doc_unrelated` | accuracy/non-translation · critical · 25 | replace the whole doc by another pilot doc of 0.5–2× length (detached hallucination) |
| `doc_duplicate` | accuracy/addition · critical · 25 | duplicate the whole document with a space between copies (MetricX Table 1) |
| `doc_shuffle` | accuracy/non-translation · critical · 25 | randomly shuffle all words |
| `doc_tail_truncate` | accuracy/omission · major · 5 | drop trailing paragraphs until ≥ 20% of words removed (keep ≥ 2 paragraphs) — undertranslation |
Counts: **en→is 125 rows** (21 each; `doc_unrelated` 20/21 because one doc had no 0.5–2× donor), **en→cs 71 rows** (12 each; `doc_unrelated` 11/12). Error records carry `doc_level: true` (no character span; whole document is affected). Note: for `doc_empty` the length-normalised scores are pathological by definition (`penalty_per_1k_words=25000`, `raw=-2400`); use `penalty_total=25` as the label there.

**C. Reader totals after batch 3**: en→is **493 candidate rows** (21 clean PE + 21 raw MT + 308 deterministic perturbed gold + 18 LLM-perturbed pending audit + 125 doc-level stress); en→cs **270 rows** (12 + 12 + 175 + 71). The reader (left TOC → doc → ladder) now shows batch-1–2 deterministic cards, batch-3 LLM cards with a “pending audit” badge, and doc-level variants as excerpts instead of highlighted spans. Reproduce: see README quick start (add_doc_stress, agent_perturb prepare/ingest, make_reader).
