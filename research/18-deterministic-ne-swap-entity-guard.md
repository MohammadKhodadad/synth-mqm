# 18 - Deterministic `ne_swap` strict proper-name guard (`ne_swap_policy="strict_v1"`)

Status: implementation + offline tests only (2026-12-20; correction round after QC on
`65c15f2`). **No full v3 40-doc build, live LLM/network call, evaluation, export/staging or HF
upload was performed.** Existing v1/v2 datasets, exports, staging, evaluations and configs are
untouched and still validate.

## 1. Policy and scope

P1-3 found that deterministic `ne_swap` in the v2 triplet dataset often swapped non-entities
(function-word/trailing-connector fragments such as `Blinder and`, `Thus the`, `Production of`,
`While the`, `No Brasil`, `Préparer la`, common words such as `Febre`/`Figura`, CJK clauses,
long relative clauses, or gloss-synonym pairs such as `Marginal Cost` <-> `Incremental Cost`).
The fix is a deterministic heuristic guard in `synth_mqm/perturb.py`, reused by the triplet
generator and `scripts/validate_triplets.py`:

- **Strict entity extraction** (`_entity_spans`, `extract_entities`, `is_strict_named_entity`):
  only capitalized proper-name sequences / all-caps acronyms from eligible prose sentences are
  candidates. Allowed internal lowercase particles (`of/the`,
  `de/von/van/der/da/do/dos/das/di/du/des`, `la/le/les/el/al/del`, etc.) must sit between
  capitalized name tokens and may not lead or trail; consecutive particles are allowed only in
  that interior position (e.g. `Bank of America`, `Rio de la Plata`,
  `United States of America`). **Coordination conjunctions (`and`, `y`, `e`, `und`, `et`) are
  not entity particles**, so `Paris and Berlin`, `Cruz and Hawley`, `India and China`,
  `DTaP and Tdap`, `Snyder and Mark Hamill` never merge into one entity (extraction returns the
  separate names where each is independently valid).
- **CJK handling is sentence-level, not whole-document:** candidates from pure-CJK or mixed-CJK
  sentences are skipped, while valid non-CJK sentences in the same document are still extracted
  (fixes the whole-document short-circuit that dropped valid docs with only a few CJK sentences,
  e.g. v2 `en:mount-everest:en`). Spans containing CJK remain rejected. The validator keeps its
  CJK span and CJK target-sentence checks for strict rows.
- **Candidate bounds:** at most 4 whitespace tokens and at most 45 characters; reject
  mixed-script / unknown-script tokens and spans (Latin/Cyrillic only; Greek/mixed acronyms like
  `ΔL`, `ΔLΔQ`, `СССРΔ` rejected), uppercase/internal particle forms (`Bank OF America`,
  `United States OF America` rejected; particles must be lowercase), Roman ordinal forms with
  lowercase suffixes (`XIXe`, `XVIIIe`, `XVIIe`, `XVIe`, `XXIe`, `Xe`, `Ier`, `XVIIIème`),
  sentence-initial single ordinary capitalized words, bare common word + digit (`Figura 1`),
  lowercase/function-word tokens, and candidates directly followed by a digit. Sentence-initial
  acronyms (`NASA`, `DVD`) and strong hyphen/apostrophe single names are allowed.
- **Multilingual stop/function/common lexicons:** expanded across our Latin/Cyrillic languages,
  covering the P1-3 examples (`Febre`, `Figura`, `Lei`, `Préparer la`, `No Brasil`,
  `Form von Investitionen`, `Chinese and Russian`, Russian relative clauses) and the QC P1-2
  false accepts: `Among the COVID-19`, `Dès le XVIIIe`, `Through the Institute`, `Average`,
  `Contrary`, `Known`, `Similar`, `Therefore`, French `dès`/Roman ordinals, Spanish `Primera`
  (20x in v2), `Normalmente`, `Posible`. Sentence-initial multiword candidates led by function
  words / stopwords / adjectives / adverbs are rejected (not just single tokens). Leading
  articles are stripped from otherwise valid names (`Les États-Unis d'Amérique` ->
  `États-Unis d'Amérique`); other leading function-word phrases remain rejected. This is a
  **deterministic heuristic proper-name filter, not a full NER system** and makes no
  model/API calls.
- **Practical valid-name fixes:** elisions `Jeanne d'Arc`, `États-Unis d'Amérique`; hyphenated
  lowercase internal particles `Ростов-на-Дону`; `São Paulo` (removed `são` from stopwords);
  leading capitalized noble particle `Von Neumann` (only `Von`/`Van` in that exact capitalized
  form before another name token; lowercase `von` leading remains rejected); sentence-initial
  acronyms `NASA`/`DVD`. Remaining limitations are documented in §6.
- **Comparable pair** (`entities_comparable`, `strict_ne_swap_problems`): both sides must pass
  strict entity validation; no equal/case-variant pair, no substring pair, no shared normalized
  token (`Marginal Cost` vs `Incremental Cost` rejected on shared `cost`), same shape class
  (acronym <-> acronym, single proper name <-> single proper name, multiword <-> multiword with
  token-count difference <= 1 and max/min character-length ratio <= 2.0), and same script family
  (Latin vs Cyrillic cross-script pairs rejected).
- **`op_ne_swap`:** shuffles strict extracted candidates deterministically with the seeded RNG;
  replacement candidates come only from the cross-document `ctx.entity_pool` (invalid/non-strict/
  non-comparable entries are ignored, including CJK/long/shared-token junk), never from another
  entity in the same document/own sentence; returns `None` (normal skip, recorded in triplet
  skip stats) when no strict comparable pair exists. Valid swaps keep exact candidate spans,
  `accuracy/mistranslation` `major` weight mapping and use the honest note
  `"proper-name entity replaced by a different entity"`.
- **Provenance marker:** deterministic triplet rows whose `perturbation_ops` contain `ne_swap`
  record `provenance.ne_swap_policy="strict_v1"` (single, legacy/counts/strength-tier multi rows);
  rows without `ne_swap` carry no marker. Existing legacy rows/datasets without marker or policy
  remain valid as historical v1/v2 records.

## 2. Config, manifest, report, reader

- Optional config key `multi_perturbation.ne_swap_policy` accepts only `"strict_v1"`; other
  values (strings, null, booleans, lists) are rejected at normalization. Old configs without the
  key normalize unchanged (no key added).
- `configs/triplets-8lang-5docs-v3.json` adds explicit `"ne_swap_policy": "strict_v1"` inside
  `multi_perturbation`; v1/v2 config snapshots are unchanged.
- Manifest config copies the normalized key; when present, `manifest.negatives.ne_swap_policy`
  records it (and deterministic builder `multi_perturbation.config` copies include it).
- `REPORT.md` negative-pool section and `reader.html` negative section include a strict policy
  note when the config carries it (rules, row marker, skip behavior, heuristic/legacy caveats).

## 3. Validator behavior and backward compatibility

`scripts/validate_triplets.py` enforces strict rules when either the row's provenance has
`ne_swap_policy == "strict_v1"` **or** manifest config `multi_perturbation.ne_swap_policy` is
present (`strict_v1` required; policy-present datasets require the marker on every deterministic
`ne_swap` row, single and multi). It rejects:

- config `multi_perturbation.ne_swap_policy` values other than `"strict_v1"`, and manifest
  `negatives.ne_swap_policy` mismatch/missing/extra key (regression-tested explicitly);
- missing/wrong marker on a `ne_swap` row, marker on a row without `ne_swap`, and marker on any
  non-deterministic row (human/better/LLM/RTT);
- every strict `ne_swap` error: original/replacement span text strict validation and exact
  candidate replacement slice, CJK replacement span or CJK target sentence, shared normalized
  token/comparable shape/token-count/length/script pair, note mismatch, and non-`accuracy/
  mistranslation`/`major` type/severity (existing category/weight/span/replay/score checks still
  run). Triplet `gold_negative` copies must still equal row annotations.

Legacy v1/v2 datasets and configs (no policy key, no markers) skip the new strict checks and
continue to validate unchanged; legacy rows with old note `"named entity replaced by a different
entity"` and no marker are accepted. Hash-resynced tamper tests (candidates + subsets +
`manifest.files` recomputed) reject non-entity originals/replacements, shared-token glosses,
long/CJK spans, CJK target sentences, missing markers on single/multi rows, wrong-op/non-row
markers, bad config policy, old note/type/severity tamper. Offline toy tests also confirm a
legacy config without the policy key builds/validates, and stripping markers from its rows
remains accepted as historical legacy.

## 4. Audit of existing v2 artifacts (read-only)

Audit ran offline against `data/datasets/triplets-8lang-5docs-v2` without writing artifacts:
`candidates.jsonl` 3197 rows / 226,958,737 B sha256
`c4c6fe8f8e87dc1be1c35be230ccb2ee9cf47e6c88a8b25ced369b3342c5e929`, `triplets.jsonl` 210 rows
sha256 `52e92aee6f256c0aa0e64fe8196874e9b0a6003f84dab52b28c8e0ef1092e204`, `documents.jsonl`
40 rows sha256 `b4847b9148e74ad0c5e5dd0f874b8ed3fb2dbec975b7bfc91e294cadd7b08623` (all match
`manifest.files`); `manifest.json` sha256
`c6ec784e4ab95b904aad2db3bb9972416eaf68ab167e27d2d8bf004d1d0ab2f3`. Both v2 dataset and
staging validators pass plain and with `--env-file .env`.

### 4.1 Existing v2 `ne_swap` errors vs strict rules (after correction round)

- **438 `ne_swap` errors on 438 rows** (one per row): **365/438 fail** strict
  entity/comparability pair rules after the P1-2/P2 fixes; **73/438** pass the
  entity/comparability rules but still fail full `strict_v1` because all 438 have the legacy note
  (`"named entity replaced by a different entity"` != strict note) and no row marker (config has
  no policy). Under the full strict policy **438/438** are legacy/unrepaired (deferred to
  combined v3 rebuild; no repair here).
- Pair-rule failure classes (multi-label counts over 438 errors): original not strict entity 166;
  replacement not strict entity 153; not comparable shape 95; not comparable length 64; shared
  normalized token 26; cross-script pair 3; not comparable token count 3; substring pair 2.
- Failures by language: en 24, fr 39, de 39, pt 51, es 43, zh 73, ja 70, ru 26 (365 total).
- Examples by class: en `Blinder and -> Nneamaka` (coordination/trailing token rejected);
  en `Thus the -> In the` (stopwords/particles); fr `DVD -> Rifkin` (acronym vs single shape);
  es `Ilechukwu -> SAC` (length 9 vs 3); zh `Incremental Cost -> Marginal Cost` (shared `cost`);
  ru `Londres -> Германии` (cross-script); pt `Monte Everest -> Everest` (substring); ja
  `Oxford Book of Modern -> Vintage Books` (4 vs 2 tokens). Newly rejected P1-2 actual cases
  include `Among the COVID-19` (now original non-strict), `Dès le XVIIIe` / `XIXe`/`XVIIIe`/
  `XVIIe`/`XVIe`/`XXIe`/`Xe` (function words/Roman ordinals), Spanish `Primera`/`Normalmente`/
  `Posible` (stopword/adjective/adverb lexicon). Pair-valid historical examples include
  `Ilechukwu -> Nneamaka`, `Toronto -> Vienne`, `Yale University Press -> Timothy Snyder`,
  `Ray Brandon -> Mary Gluck`, Russian country-name swaps, etc. (still legacy note/marker).

### 4.2 Dry-run new `extract_entities` on all 40 documents (after P1-1/P1-2/P2 fixes)

Per language (5 docs each; read-only dry run of the new strict extractor; counts are entity
occurrences / unique entity strings; comparable pairs are unordered pairs among unique strings
passing `entities_comparable` — **upper bounds**; extracted strings are noisy heuristic
candidates, e.g. German `Abkehr`/`Absatz`/`Abschnitt`/`Abstieg`, and are not audited ground-truth
entities):

| lang | docs with entities | occurrences total | per-doc min/median/max | unique strict candidates | unordered comparable unique pairs (upper bound) | examples |
|------|--------------------|-------------------|------------------------|--------------------------|--------------------------------------------------|----------|
| en | 5/5 | 1,750 | 27/325/764 | 1,035 | 203,569 | AA BA, ABBA, ACIP, ACIP Work Groups, AI, AIDS |
| fr | 5/5 | 932 | 6/83/571 | 611 | 74,786 | ABC, ADN, Aimé Césaire, Advanced Base Camp, Alaska |
| de | 5/5 | 3,946 | 221/653/1,840 | 2,666 | 1,535,646 | Abenteurer Bear Grylls, Abkehr der USA, Absatz, Abschnitt, Abstieg |
| pt | 5/5 | 832 | 3/29/715 | 423 | 35,092 | ABC, ADN, Acampamento Base, Acampamento Base do Everest |
| es | 5/5 | 432 | 14/57/249 | 276 | 15,166 | ADN, Aconcagua, Administración de Medicamentos, Afganistán |
| zh | 2/5 | 8 | 0/0/6 | 8 | 11 | England, Handbook of Meter, Multicultural Perspectives, Ode Less Travelled |
| ja | 1/5 | 43 | 0/0/43 | 29 | 158 | America, Columbia University Press, Connecticut, Harcourt Brace, JPRR |
| ru | 4/5 | 772 | 0/120/367 | 555 | 50,713 | America, Atlantic, Belarus, Benjamin Jesty, Bloodlands, CNRS |

All five non-CJK Latin languages now have entities in every document (after removing the
whole-document CJK short-circuit; previously 9/10 zero-entity non-CJK docs were false); Russian
has 4/5. `zh`/`ja` still yield only non-CJK-sentence Latin fragments from reference/prose
sentences (2 docs / 8 occurrences and 1 doc / 43 occurrences); CJK sentences are skipped and no
CJK span is accepted, so no CJK target-sentence swaps are generated under strict extraction.
These counts are dry-run only and do not alter the v2 dataset; v2 still has the 438 legacy
`ne_swap` rows until a combined v3 rebuild regenerates deterministic negatives.

## 5. Tests and verification

- `tests/test_ne_swap_entity_guard.py` (7 tests; expanded in correction round): strict entity
  matrix across en/fr/de/pt/es/ru/zh/ja including actual P1-2 cases (`Among the COVID-19`,
  `Dès le XVIIIe`, `Through the Institute`, `Average`/`Contrary`/`Known`/`Similar`/`Therefore`,
  French Roman ordinals, Spanish `Primera`/`Normalmente`/`Posible`), coordination rejection
  (`Paris and Berlin`, `Berlin and Niels Bohr`, `Cruz and Hawley`, `India and China`,
  `DTaP and Tdap`, `Snyder and Mark Hamill`) and separate extraction, mixed-script/unknown
  Greek acronyms (`ΔL`, `ΔLΔQ`, `СССРΔ`), uppercase particles (`Bank OF America`), valid names
  (`Ростов-на-Дону`, `Jeanne d'Arc`, `États-Unis d'Amérique`, `São Paulo`, `Von Neumann`,
  `NASA`/`DVD` sentence-initial); comparable shape/token-count/length/script/shared-token/
  substring/case tests with explicit substring+shape assertions (weak `or` removed); P1-1
  sentence-level CJK mixed-doc and few-CJK-sentence regression tests; seeded `op_ne_swap` exact
  spans/weight/note, bad-pool rejection, CJK skip, no same-doc fallback; v3/v1/v2 config
  snapshots + optional policy validation; offline `--no-llm` toy build (2 anchors, counts
  n=1/n=2 with `ne_swap`, 392 rows / 84 ne_swap rows) proving single+multi strict errors,
  markers only on ne_swap rows, manifest/report/reader policy, triplet copies and 0 validator
  errors; hash-resynced tamper rejections (non-entity, shared-token, long/CJK, CJK target
  sentence, note/type/severity, missing marker single/multi, wrong-op/non-row marker, bad config
  policy) and manifest `negatives.ne_swap_policy` mismatch/missing/extra-key rejections; legacy
  compatibility (no policy key; stripped markers; old note).
- `uv run pytest -q` -> **165 passed** after correction-round fixes.
- Scoped ruff on touched Python/tests
  (`synth_mqm/perturb.py synth_mqm/triplets.py scripts/validate_triplets.py
  tests/test_ne_swap_entity_guard.py`) -> All checks passed.
- `uv run python scripts/validate_triplets.py` and `uv run --env-file .env python
  scripts/validate_triplets.py` (secret scan) on v2 dataset, v2 staging
  (`data/exports/hf-triplets-8lang-5docs-v2`) and v1 dataset -> OK (40 documents; 3197/3197/3050
  candidates; 210 triplets; all integrity checks passed).
- `uv run python scripts/validate_dataset.py` and `uv run --env-file .env python
  scripts/validate_dataset.py` on v1/v2 datasets -> OK.

## 6. Residual caveats

- **Heuristic, not NER:** strict rules use capitalization/shape/particle grammar and multilingual
  stopword/common lexicons; extracted candidates remain noisy (e.g. German `Abkehr`, `Absatz`,
  `Abschnitt`, `Abstieg` are accepted as capitalized-name-shaped candidates; Spanish `Primera`
  appeared 20x in v2 before this round and is now stopword-filtered). Conversely real names can
  still be rejected (leading capitalized particles outside `Von`/`Van`, leading article-stripped
  titles with multiple common tokens, single sentence-initial proper names without acronym/
  hyphen/apostrophe signals, hyphenated lowercase particles outside the small list, quote/punct
  edge cases) and some capitalized common nouns not in the lexicon can pass. Comparable-pair
  counts in §4.2 are heuristic upper bounds, not audited entity pairs; no model calls were used.
- **v2 rows unrepaired:** existing v2/v1 datasets retain legacy `ne_swap` rows (438 in v2 fail
  full strict_v1; 365 fail entity/comparability pair rules) and are intentionally left
  untouched/valid as historical legacy. Full regeneration/export/staging/eval is deferred to the
  combined v3 rebuild of P1 fixes; no HF upload.
- **No full v3 build:** v3 config with `ne_swap_policy="strict_v1"` was load/validated and
  exercised in offline toy builds only; v3 dataset/eval not produced.
- **Comparability is syntactic:** shape/token/length/script/no-shared-token bounds do not check
  semantic type (person/place/organization) or topical relatedness beyond same shape; entity type
  NER / semantic relatedness remains future work.
- **Legacy note:** legacy v2 `ne_swap` rows use the old note `"named entity replaced by a
  different entity"`; strict policy requires the new honest note for policy-marked rows. Legacy
  rows without marker/policy remain accepted by validator.
- **Anchored pipeline scope:** policy marker/config/validator apply to triplet deterministic
  rows (`scripts/validate_triplets.py`); anchored pipeline code/artifacts are unchanged (it
  imports the shared stricter `extract_entities`, which reduces future anchored candidate pools
  without adding a policy marker to anchored rows).
