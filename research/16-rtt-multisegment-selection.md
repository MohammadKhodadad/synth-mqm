# 16 — Multi-sentence distinct-paragraph RTT selection (density tiers)

Status: implementation + offline tests + limited live local-Argos mini-pilot (2026-12-19).
Scope: `configs/triplets-8lang-5docs-v3.json` is ready for a future full v3 build; **no full v3
dataset/export/staging/evaluation was built or uploaded** in this task. All RTT rows remain
`rtt_generated_pending_audit` (pending independent audit, never gold).

## 1. Config (`rtt_perturbation.selection`)

`rtt_perturbation.selection` is optional. When absent, legacy single-sentence configs (v1,
v2 typed `types` without selection) behave exactly as before and v1/v2 datasets remain valid.
Selection requires a typed `rtt_perturbation.types` block.

Keys (strict validation: unknown keys, duplicates, negatives, booleans-as-ints, wrong types,
out-of-range fractions and empty/zero-count tiers are rejected):

- `distinct_paragraphs`: bool, default `true`; **only `true` is supported** (`false` raises a
  clear error) — at most one sentence per paragraph per plan.
- `risk_aware`: bool, default `true`.
- `min_sentences`: int >= 1, default 1.
- `max_sentences`: int >= `min_sentences`, default 10.
- `seed`: int or null (null => config seed), default config seed.
- `density_tiers`: non-empty object; each tier is an object with exactly
  - `fraction`: `[lo, hi]` numbers with `0 <= lo <= hi <= 1`;
  - `count`: int >= 0;
  and at least one tier must have `count > 0`.

Tier semantics: `density_tiers.<name>.count` is the number of **selection plans per document per
enabled RTT type** at that tier. Total plans per document `P = sum(counts)`. Plans are indexed
0..P-1 in tier config order (light count 1, medium count 2, heavy count 1 => plan 0 light,
plans 1-2 medium, plan 3 heavy). In selection mode every enabled RTT type emits one row per plan
(up to `P` rows/type/doc; `count` in a type entry is optional but if present must equal `P`).

- `single_round` / `low_resource`: hops remain 1 (`hops` optional `[1]`; count optional = P).
- `multi_hop`: `hops` may be a list of allowed hops (2,3,4; per-plan seeded choice) or an exact
  dict mapping hop -> per-doc plan count whose values sum to `P` (expanded in sorted hop order).
  If omitted, defaults to `[2, 3, 4]`.
- `max_attempts_per_row` bounds the **total number of candidate translation attempts per row**
  (across all target segments and retries), default/configured e.g. 24.

### v3 config (`configs/triplets-8lang-5docs-v3.json`)

Same kernels as v2 (languages, acquisition, deterministic/LLM perturbations, triplets sampling,
evaluation/llm/output) with `rtt_perturbation`:

```json
{
  "enabled": true,
  "base_tier": "better",
  "provider": "argos",
  "selection": {
    "distinct_paragraphs": true,
    "risk_aware": true,
    "min_sentences": 1,
    "max_sentences": 10,
    "density_tiers": {
      "light": {"fraction": [0.02, 0.05], "count": 1},
      "medium": {"fraction": [0.05, 0.10], "count": 2},
      "heavy": {"fraction": [0.10, 0.20], "count": 1}
    },
    "seed": 13
  },
  "types": {
    "single": {"enabled": true, "type": "single_round", "count": 4, "pivots": ["en", "fr"]},
    "multi_hop": {
      "enabled": true, "type": "multi_hop", "hops": [3, 4],
      "pivots": ["en", "fr", "de", "pt", "es", "zh", "ja", "ru"]
    },
    "low_resource": {
      "enabled": true, "type": "low_resource", "count": 4, "hops": [1],
      "pivots": ["hi", "sw", "bn", "id"]
    }
  },
  "max_attempts_per_row": 24,
  "min_levenshtein_ratio": 0.01,
  "max_levenshtein_ratio": 0.35,
  "min_word_length_ratio": 0.6,
  "max_word_length_ratio": 1.7,
  "seed": 13
}
```

`P = 1 + 2 + 1 = 4`; single/low_resource `count=4` and multi_hop hop list `[3, 4]` are
compatible with `P=4` (12 requested RTT rows per document, 480 across the 40-doc build before
shortfalls). `configs/triplets-8lang.json` (v2) and `configs/triplets-8lang-5docs-v1.json` are
unchanged.

## 2. Paragraph mapping and target sampling

- **Paragraphs:** `paragraph_spans(text)` splits on blank-line boundaries, handling `\n`,
  `\r\n`, lone `\r`, whitespace-only separator lines and leading/trailing blanks. A paragraph
  span runs from the first non-whitespace line to the end of the last non-whitespace line
  (internal line breaks included). Each eligible RTT prose sentence (10-40 CJK-aware words,
  prose-like, unique in text) is mapped to the paragraph containing its start offset; sentences
  outside paragraphs are dropped.
- **Eligible counts:** `eligible_sentences = N` (eligible prose sentences mapped to paragraphs),
  `eligible_paragraphs` (distinct paragraphs with >= 1 eligible sentence).
- **Target sampling:** deterministic seeded `randint(ceil(lo*N), floor(hi*N))` inclusive
  (seed key `rtt.selection.target:<doc>:plan<idx>`). **Empty-interval handling:** if
  `floor(hi*N) < ceil(lo*N)`, use `ceil(lo*N)` (documented fallback). The sampled value is then
  clamped to `[min_sentences, max_sentences]` and to available distinct paragraphs
  (`target = min(target, eligible_paragraphs)`). Recorded `target_fraction` is the realized
  fraction `round(target_sentences / N, 6)`.
- If `N == 0` / no selectable paragraph, the row is skipped with reason `no_eligible_sentence`
  and honest shortfall.

## 3. Risk-aware deterministic selection

Language-agnostic safe proxies computed from the source sentence only
(`rtt_risk_features` / `rtt_risk_score`, constants in `synth_mqm/rtt_perturb.py`):

| feature | definition | weight |
|---|---|---|
| `digit_count` | number of digit characters (`isdigit()`) | 2.0 |
| `proper_noun_count` | whitespace tokens after the first whose first alphabetic char is uppercase | 1.5 |
| `punctuation_count` | characters in `, ; ( ) [ ] " ' “ ” ‘ ’ « »` | 0.75 |
| `length_score` | `min(word_count, 40) / 40` | 1.0 |

`risk_score = round(2*digits + 1.5*proper_nouns + 0.75*punctuation + 1.0*length_score, 6)`.

With `risk_aware=true` candidates are ranked by `(-risk_score, seeded_tie_break, start, end)`;
with `risk_aware=false` by `(seeded_tie_break, start, end)` (seeded random order). The selected
initial sentences are emitted in original document-position order; each carries `paragraph_index`,
`risk_score`, `risk_features` and its `selection_rank` (rank in the full candidate list).

**Distinct paragraphs and cross-plan disjointness:** at most one sentence per paragraph per plan.
For each document, plans are computed in ascending plan order and share mutable `(used_spans,
used_paragraphs)` state per base row: if enough fresh paragraphs remain for the plan target, only
fresh paragraphs are chosen, preferring disjoint sentence spans across plans; otherwise fresh
paragraphs are selected first and remaining slots reuse earlier paragraphs while preferring
unused spans. If two plans share a base (e.g. `base_tier="both"` alternates bases), plan `i`
uses base `bases[i % len(bases)]`.

## 4. Multi-segment generation, retries and pairing

- Each enabled RTT type generates one row per shared plan (`selection_plan_id =
  "<doc_id>:selplan<idx>:<tier>"`); all enabled types on a plan share the **same base
  record/tier, `density_tier`, `target_sentences`, eligible counts, ranked candidate list and
  initial selected sentences**. Each type still uses its own typed chain (`single_round` pivot,
  `multi_hop` hops 2-4 distinct pivot chain, `low_resource` curated pivot).
- The row translates its target `N` sentences independently through the same chain, applies the
  existing per-segment filters (non-empty single-line outputs, back != source, Levenshtein ratio
  in `[min_levenshtein_ratio, max_levenshtein_ratio]`, word-length ratio in
  `[min_word_length_ratio, max_word_length_ratio]`, script sanity, non-duplicate candidate text)
  and splices all `N` accepted sentences into `base_text` at original offsets in ascending order.
- **Retry/replacement:** segments are attempted from the initial selected sentences in document
  order. When a candidate fails a filter, the next-best ranked candidate from an unused distinct
  paragraph (not already used/reserved/blocked in the row) replaces it for that segment;
  `attempt` records the 0-based retry ordinal for the segment slot. All candidate translation
  attempts count against `max_attempts_per_row` **total per row**. A row is accepted only when
  exactly `N` distinct-paragraph segments succeed; otherwise the row is dropped honestly with
  per-attempt skip reasons (`row_abandoned_shortfall` accounts for discarded partial successes
  so `attempts_total - segments_generated == sum(skip_counts)` holds per doc/type/hops/tier/
  segment-count). No thresholds are loosened.
- Filters run per segment; duplicate final candidate text is rejected after splicing (one extra
  attempt + `duplicate_text` skip).
- Pending-audit labels/fields stay unchanged: `annotations.label_status =
  "rtt_generated_pending_audit"`, `errors=[]`, `scores=null`, `n_injected_errors=null`, never
  gold. Record id/perturbation remain `...:rtt_<seq>_<first_pivot>` / `rtt_<first_pivot>`.

### Selection row schema (`annotations.rtt`)

Row-level: `rtt_type`, `hops`, `pivot_chain`, `pivot` (first), `hop_directions`, `provider`,
`models` (per hop direction), `density_tier`, `selection_plan_id`, `plan_index`,
`target_sentences`, `eligible_sentences`, `eligible_paragraphs`, `target_fraction`,
`segment_count`, `segments`. Legacy top-level `source_sentence`/`back_translated_sentence`/
`segment_start`/`segment_end`/`pivot_text`/`hop_outputs` are omitted on selection rows.

Each segment block: `segment_index` (document order), `source_sentence`, `segment_start`,
`segment_end` (base_text offsets), `paragraph_index`, `risk_score`, `risk_features`, `attempt`,
`hop_outputs` (len hops+1; last == `back_translated_sentence`), `back_translated_sentence`,
`levenshtein_ratio`, `similarity`, `word_length_ratio`, `input_words`, `output_words`.

`provenance.selection`: `distinct_paragraphs`, `risk_aware`, `density_tier`,
`selection_plan_id`, `plan_index`, `target_sentences`, `segment_count`, `target_fraction`,
`eligible_sentences`, `eligible_paragraphs`, `max_attempts_per_row`, `attempts_total`,
`skip_counts`, `initial_selected`, `selected_candidates`, `skipped_attempts`; provenance also
carries `rtt_type`/`hops`/`pivot_chain`/`pivots`/`hop_directions`/`models`/`base_*`/filters.

### Triplets / manifest / report / reader

- Triplets referencing selection RTT rows copy `rtt_type`, `hops`, `pivot_chain`,
  `density_tier`, `selection_plan_id`, `segment_count` into row-level fields and into
  `rtt_negative` (10 keys); legacy 7-key v2 `rtt_negative` payloads remain valid (validator is
  conditional on the negative row's selection metadata). No `gold_negative`/`llm_negative` on
  RTT triplets; quota logic unchanged.
- `manifest.negatives.rtt_perturbation` adds `selection`, `selection_config`, `plans_per_doc`,
  `enabled_types`, `by_density_tier`, `by_segment_count`, `by_type_density_tier`, `tier_stats`,
  `segment_stats`, `plan_pairing` (`plans_total/complete/partial/missing`,
  `exact_plan_coverage`, `by_plan_generated_rows`, `by_type_plan_coverage`); per-doc stats add
  `segments_generated`, `by_density_tier`, `by_segment_count`; requested/generated/shortfall/
  attempts/skips are available by type, hops, density tier and target segment count.
- `manifest.counts` adds `by_density_tier` / `by_segment_count` (RTT rows); `sampling.counts`
  adds `by_rtt_density_tier` / `by_rtt_segment_count` (triplets). REPORT.md and reader.html show
  selection/density/segment/plan-pairing info.
- Validator (`scripts/validate_triplets.py`) strictly validates selection config/tiers/
  fractions/counts/P/type count/hop alignment, recomputes every document's plans/candidates
  independently from base rows, checks plan ids/paired base-tier-target-initial selection/
  segment paragraph distinctness/offsets sorted-nonoverlapping-in-bounds/source match/risk
  features/ratios/attempts/skip accounting/candidate replay from all segments, triplet metadata,
  per-type/tier/hops/segment-count stats, manifest counts/plan pairing, and rejects tampering.
- Evaluators: `evaluate_rtt_types.py` judges each segment with the unchanged blind `judge-v1`
  same-language prompt (SOURCE=segment source, TARGET=segment back-translation), dedupes/caches/
  replays per unique segment input, aggregates row penalties/errors (sum) and flags (any) with
  segment details, and adds `by_density_tier`, `by_segment_count`,
  `by_rtt_type_x_density_tier`, segment summary and rankings. Legacy single-sentence rows are
  treated as one segment and existing summary fields remain. `evaluate_triplets.py` carries
  `rtt_density_tier`/`rtt_segment_count` metadata, breakdowns and optional strata.

## 5. Offline test coverage

`tests/test_rtt_multisegment.py` (12 tests) plus the existing suite (`uv run pytest -q` =>
**147 passed**):
config validation edges (fractions/counts/min-max/unknown/bool/negative/distinct_paragraphs
false/P vs type count/hops/legacy), v3 config + v1/v2 snapshots unchanged, paragraph
splitting/offsets/CRLF mapping, target sampling bounds/empty interval/clamping, risk feature
preference and determinism / `risk_aware=false` / distinct paragraphs / cross-plan disjointness,
multi-segment replay/filters/retry replacement/shortfall/attempt budget/duplicate handling,
composite Argos chains with fake translator, paired plan sharing, e2e triplets/manifest/report/
reader/validator, validator tamper cases (bad offset, overlap, duplicate paragraph, bad replay,
bad tier/target/risk/attempt, plan base/id mismatch, provenance tamper, manifest stats/counts/
pairing/per-doc tamper, triplet metadata/row fields tamper, invalid config), v1/v2 regression,
`evaluate_rtt_types` multi-segment offline replay (legacy + 2-segment row, aggregates,
breakdowns, rankings, markdown), and `evaluate_triplets` selection metadata/strata.

## 6. Limited live mini-pilot (local Argos only, no API/LLM calls)

Pilot config: one `light` plan (`fraction [0.02, 0.05]`, `count 1`), `P=1`,
`distinct_paragraphs=true`, `risk_aware=true`, `min_sentences=1`, `max_sentences=10`,
`max_attempts_per_row=12`, enabled `single_round` (pivots en/fr), `multi_hop` hops `[3]`
(8 pivots), `low_resource` count 1 hops `[1]` (hi/sw/bn/id), `base_tier="better"`.
Base rows: cached v2 human/better rows for **2 documents** only —
`en:marginal-cost:en` (English human base, 97 eligible sentences / 20 eligible paragraphs) and
`en:marginal-cost:pt` (Portuguese `better` base, 12 eligible sentences / 2 eligible paragraphs).
Real local `ArgosTranslator(packages_dir=data/cache/argos/packages)` with a fresh temp RTT cache;
outputs kept under the temp pilot directory (not in `data/`, not committed).

Results (2026-12-19):

- Runtime **28.38 s**; **6/6 requested rows generated**, shortfall **0**; **12 segments**
  (target 3 for English plan, target 1 for Portuguese plan); **attempts 15**; skip counts
  `{levenshtein_ratio_out_of_range: 3}`; translation cache hits/misses **3/39**; plan pairing
  2/2 complete, exact-plan coverage **1.0**; local Argos cost **$0** (no judge/LLM calls;
  optional judge sample not run — cost $0; any future judge remains pending audit).
- By type: `single_round` 2, `multi_hop` 2, `low_resource` 2; by density tier `light` 6; by
  segment count `1`: 3, `3`: 3.
- Standalone validator replay check on all 6 rows (`validate_triplets._check_rtt_selection_row`
  with recomputed document plans, plus independent candidate splice/distinct-paragraph/pending
  label checks): **0 errors**.

Concrete sample rows (source -> back-translated, attempt, Levenshtein ratio):

1. `en:marginal-cost:en:human:rtt_1_fr` — `single_round`, hops 1, tier light, 3 segments,
   paragraphs `[8, 11, 25]`, attempts 3:
   - para 8: "The marginal cost of producing shoe..." -> "The marginal cost of producing foot..." (attempt 0, 0.109375)
   - para 11: "Most recently, former Federal Reser..." -> "More recently, former Federal Reser..." (attempt 0, 0.154982)
   - para 25: "A firm can only produce so much but..." -> "A company can only produce so much,..." (attempt 0, 0.1)
2. `en:marginal-cost:en:human:rtt_2_fr` — `multi_hop`, hops 3, 3 segments, paragraphs `[6, 8, 25]`,
   4 attempts (one retry): para 6 attempted 1 time (after retry) 0.331361; para 8 0.058333;
   para 25 0.195652.
3. `en:marginal-cost:en:human:rtt_3_hi` — `low_resource` (hi), 3 segments, paragraphs `[6, 8, 25]`,
   4 attempts: "The marginal cost of producing shoe..." -> "The modest cost of making shoes dec..."
   (0.158333), para 25 "A firm can only produce so much but..." -> "A firm can only produce so much but..."
   (0.127358), para 6 retried (0.247368).
4. `en:marginal-cost:pt:better:rtt_1_fr` — `single_round` (fr), 1 segment, paragraph `[1]`:
   "Neste ponto, a receita total (RT)..." -> "Neste ponto, o rendimento total (RT..." (attempt 0, 0.142857).
5. `en:marginal-cost:pt:better:rtt_2_es` — `multi_hop` (es), 1 segment, paragraph `[0]`:
   "Este andamento, do custo marginal,..." -> "Esta tendência dos custos marginais..." (attempt 1, 0.348837).

## 7. Limitations / residual caveats

- **Pending audit / not gold:** RTT rows/triplets stay `rtt_generated_pending_audit` with no typed
  MQM labels/scores; any judge scores are a blind LLM-judge proxy (pending audit), never human
  gold. No full v3 judge evaluation was run (only this 6-row mini-pilot; no API spend).
- **Sentence-level context caveat:** segments are translated and judged as isolated sentences;
  cross-sentence/discourse effects and paragraph-level coherence changes are not judged.
- **Risk proxies are heuristics:** digits/capitalisation/punctuation/length are language-agnostic
  proxies; scripts without letter case contribute zero proper-noun signal, and punctuation
  proxies can over/under-rank formal or numeric prose. Weights are documented in code/docs.
- **Retry/replacement semantics:** a row may replace a failed initial candidate with a lower-ranked
  candidate from a new paragraph, so final segments can differ across paired RTT types even though
  plan metadata/initial selection are shared; `max_attempts_per_row` bounds total attempts per
  row, and honest shortfalls remain where filters/paragraph supply prevent reaching the target.
- **Cross-plan disjointness is best-effort:** preferred when enough fresh paragraphs exist; later
  plans may reuse earlier paragraphs/spans when the document has too few paragraphs.
- **`distinct_paragraphs=false` is rejected**; legacy single-sentence behavior is preserved when
  `selection` is absent. No new provider was added; composite Argos relays through English remain.
- **Full v3 build runtime estimate (not executed):** the 2-doc mini-pilot took 28.4 s for 6 rows /
  12 segments / 42 translation calls (~4.7 s per row, ~0.67 s per local Argos call on this CPU,
  cache cold). A full 40-doc v3 build requests up to 480 RTT rows with higher medium/heavy targets
  (up to 10 segments) and multi-segment retries; extrapolating naively (~30-80 direction calls per
  row) suggests **roughly 0.6-4 hours local CPU time** (high variance, cache-dependent, zero API
  cost); measure a small multi-doc probe before launching the full build.
