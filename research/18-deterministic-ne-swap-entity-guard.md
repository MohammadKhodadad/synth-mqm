# 18 - Deterministic `ne_swap` strict proper-name guard (`ne_swap_policy="strict_v1"`)

Status: implementation + offline tests only (2026-12-20). **No full v3 40-doc build, live
LLM/network call, evaluation, export/staging or HF upload was performed.** Existing v1/v2
datasets, exports, staging, evaluations and configs are untouched and still validate.

## 1. Policy and scope

P1-3 found that deterministic `ne_swap` in the v2 triplet dataset often swapped non-entities
(function-word/trailing-connector fragments such as `Blinder and`, `Thus the`, `Production of`,
`While the`, `No Brasil`, `Préparer la`, common words such as `Febre`/`Figura`, CJK clauses,
long relative clauses, or gloss-synonym pairs such as `Marginal Cost` <-> `Incremental Cost`).
The fix is a deterministic heuristic guard in `synth_mqm/perturb.py`, reused by the triplet
generator and `scripts/validate_triplets.py`:

- **Strict entity extraction** (`_entity_spans`, `extract_entities`, `is_strict_named_entity`):
  only capitalized proper-name sequences / all-caps acronyms from eligible prose sentences are
  candidates. Allowed internal lowercase particles (`of/the/and`, `de/von/van/der/da/do/dos/das/
  di/du/des`, `la/le/les/el/al/del/y/e`, etc.) must sit between capitalized name tokens and may
  not lead or trail; the strict helper allows consecutive particles only in that interior
  position (e.g. `Bank of America`, `Rio de la Plata`, `United States of America`).
- **Candidate bounds:** at most 4 whitespace tokens and at most 45 characters; reject CJK /
  mixed-script / mixed-CJK spans and CJK target text/sentences (new extraction returns `[]` for
  any text containing CJK; zh/ja deterministic `ne_swap` therefore skips), sentence-initial
  single capitalized words, bare common word + digit (`Figura 1`), lowercase/function-word
  tokens, and candidates directly followed by a digit.
- **Multilingual common/function lexicons:** expanded stopword/function-word sets and common
  noun/adjective/verb/month/nationality lists for our Latin/Cyrillic languages, covering the
  P1-3 examples (`Febre`, `Figura`, `Lei`, `Préparer la`, `No Brasil`, `Form von Investitionen`,
  `Chinese and Russian`, Russian relative clauses, etc.). This is a **deterministic heuristic
  proper-name filter, not a full NER system** and makes no model/API calls.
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
  `negatives.ne_swap_policy` mismatch/extra key;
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

### 4.1 Existing v2 `ne_swap` errors vs strict rules

- **438 `ne_swap` errors on 438 rows** (one per row): **362/438 fail** strict entity/comparability
  pair rules; **76/438** happen to pass the entity/comparability rules but still fail full
  `strict_v1` because all 438 have the legacy note (`"named entity replaced by a different
  entity"` != strict note) and no row marker (and config has no policy). Under the full strict
  policy **438/438** are legacy/unrepaired (expected nearly all / all; deferred to combined v3
  rebuild; no repair here).
- Pair-rule failure classes (multi-label counts over 438 errors): original not strict entity 153;
  replacement not strict entity 145; not comparable shape 101; not comparable length 70; shared
  normalized token 28; not comparable token count 4; cross-script pair 3; substring pair 2.
- Failures by language: en 23, fr 38, de 39, pt 52, es 41, zh 73, ja 70, ru 26 (362 total).
- Examples by class: en `Blinder and -> Nneamaka` (trailing particle); en `Thus the -> In the`
  (stopwords/particles); fr `DVD -> Rifkin` (acronym vs single shape); es `Ilechukwu -> SAC`
  (length 9 vs 3); zh `Incremental Cost -> Marginal Cost` (shared `cost`); ru
  `Londres -> Германии` (cross-script); pt `Monte Everest -> Everest` (substring); ja
  `Oxford Book of Modern -> Vintage Books` (4 vs 2 tokens). Pair-valid historical examples
  include `Ilechukwu -> Nneamaka`, `Toronto -> Vienne`, `Yale University Press -> Timothy
  Snyder`, `Ray Brandon -> Mary Gluck`, Russian country-name swaps, etc. (still legacy note/
  marker).

### 4.2 Dry-run new `extract_entities` on all 40 documents

Per language (5 docs each; read-only dry run of the new strict extractor; counts are entity
occurrences / unique entity strings; comparable pairs are unordered pairs among unique strings
passing `entities_comparable`, an upper-bound pool metric):

| lang | docs with entities | occurrences total | per-doc min/median/max | unique strict entities | unordered comparable unique pairs | examples |
|------|--------------------|-------------------|------------------------|------------------------|-----------------------------------|----------|
| en | 3/5 | 501 | 0/27/287 | 330 | 16,911 | ACIP, ACIP Work Groups, AIDS, Advisory Committee, Afghanistan |
| fr | 4/5 | 326 | 0/41/202 | 259 | 12,416 | ADN, ARN, Aimé Césaire, Alexandre Douguine, Amérique du Nord |
| de | 3/5 | 1,157 | 0/205/591 | 872 | 165,678 | Abkehr der USA, Absatz, Abschnitt der Grenzkostenkurve, Abstieg |
| pt | 4/5 | 106 | 0/14/64 | 87 | 1,157 | ADN, AIDS, Andrew Wakefield, Antônio Candido, Ariano Suassuna |
| es | 3/5 | 128 | 0/14/64 | 88 | 1,112 | ADN, Andrew Wakefield, Belarus, Carlos, Dayton |
| zh | 0/5 | 0 | 0/0/0 | 0 | 0 | (CJK target text skipped) |
| ja | 0/5 | 0 | 0/0/0 | 0 | 0 | (CJK target text skipped) |
| ru | 3/5 | 389 | 0/75/194 | 300 | 16,086 | America, Belarus, Benjamin Jesty, Bloodlands, CNRS |

`zh`/`ja` documents now yield zero candidates (no CJK-sentence swaps); each non-CJK language
has 3-4/5 docs with strict entities remaining (the remaining docs contain no strict proper-name
prose candidates under the heuristic). These
counts are dry-run only and do not alter the v2 dataset; v2 still has the 438 legacy `ne_swap`
rows until a combined v3 rebuild regenerates deterministic negatives.

## 5. Tests and verification

- `tests/test_ne_swap_entity_guard.py` (7 tests; new): strict entity matrix across
  en/fr/de/pt/es/ru/zh/ja; comparable shape/token-count/length/script/shared-token/substring/
  case tests; extract_entities sentence-initial/particle/CJK/common/short checks; seeded
  `op_ne_swap` exact spans/weight/note, bad-pool rejection, CJK skip, no same-doc fallback;
  v3/v1/v2 config snapshots + optional policy validation; offline `--no-llm` toy build
  (2 anchors, counts n=1/n=2 with `ne_swap`, 392 rows / 84 ne_swap rows) proving single+multi
  strict errors, markers only on ne_swap rows, manifest/report/reader policy, triplet copies and
  0 validator errors; hash-resynced tamper rejections (non-entity, shared-token, long/CJK,
  CJK target sentence, note/type/severity, missing marker single/multi, wrong-op/non-row marker,
  bad config policy) and legacy compatibility (no policy key; stripped markers; old note).
- `uv run pytest -q` -> **165 passed** (158 previous + 7 new).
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
  stopword/common lexicons; they can reject real names that begin with a leading article/stopword
  or common word (conservative), and may accept genuinely capitalized common nouns not in the
  lexicon (notably German nouns). Audit counts above show both effects; no model calls were used.
- **v2 rows unrepaired:** existing v2/v1 datasets retain legacy `ne_swap` rows (438 in v2
  fail full strict_v1; 362 fail entity/comparability pair rules) and are intentionally left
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
