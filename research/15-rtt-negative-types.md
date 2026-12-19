# 15 — Typed RTT negatives: single-round, multi-hop and low-resource round-trip translation (v2)

**Status:** **Typed RTT negative tier (`negative_rtt`) built/evaluated live as `triplets-8lang-5docs-v2` (2026-12-19).** The v2 dataset has exactly the five canonical candidate groups (`positive`, `better`, `negative_rule_based`, `negative_llm`, `negative_rtt`), **3197 candidates** = 40 `human` + 35 `better` + 2692 deterministic `perturbed` + 210 LLM pending-audit `llm_perturbed` + **220 typed local-Argos RTT pending-audit `rtt_perturbed` rows**, and **210 triplets** = 159 deterministic-gold + 13 LLM pending-audit + **38 RTT pending-audit**. RTT contributes three configured types — **`single_round`** (2 pivots en/fr, 2 rows/doc), **`multi_hop`** (exact hops 2/3/4 = 1 row each/doc, 8 pivots) and **`low_resource`** (1 hop via curated `hi/sw/bn/id`, 2 rows/doc) — for **280 requested / 220 generated / 60 honest shortfall** rows across 39/40 documents (single_round 72/80, multi_hop 90/120, low_resource 58/80; hops 1/2/3/4 = 130/34/30/26). The live sync build (`uv run --env-file .env --with argostranslate synth-mqm build-triplets ...`, OpenAI `gpt-6-luna`/low/concurrency 6 + local Argos) took **8172.57 s manifest elapsed (8175.5 s log wall)**, cost **$0.0087064** (`cost_complete: true`, 1855 LLM/verifier requests with 1843 cache hits / 12 live, under the $0.25 cap; RTT local cost $0). Two blind `judge-v1` live evaluations were run (both under $0.50 caps, 0 failures): (1) **all 220 RTT rows** same-language SOURCE=`source_sentence` vs TARGET=`back_translated_sentence` cost **$0.040676** (220/220 unique calls); (2) **sampled triplet evaluation** 60/210 triplets + 20/35 direct docs cost **$0.05786343** (132 unique inputs, 116 cache hits + 16 live calls). All RTT rows remain **pending audit (`rtt_generated_pending_audit`), `errors=[]`, `scores=null`, never gold**; judge breakdowns are an LLM-judge proxy, **not human gold**. No HF upload was performed.

Task record: `research/reviews/tasks/rtt-multitype-build.md`. v2 dataset: `data/datasets/triplets-8lang-5docs-v2/`; export: `data/exports/triplets-8lang-5docs-v2.zip`; staging: `data/exports/hf-triplets-8lang-5docs-v2/` (git-ignored, not uploaded). **v1 artefacts are preserved unchanged and still validate** (`data/datasets/triplets-8lang-5docs-v1/`, its export/staging/evaluations, and the v1 config snapshot `configs/triplets-8lang-5docs-v1.json`); v1 detail remains in `research/10-multilingual-triplets.md`.

## 1. Configuration schema (`rtt_perturbation.types`, legacy back-compat, composite Argos)

`rtt_perturbation` now supports a **typed** config (`types`) in addition to the legacy top-level `count`/`pivots` form. Legacy configs (no `types`) validate and generate the historical single-round rows/schema/triplets unchanged; v1 artifacts remain valid. `max_attempts_per_row` (optional int ≥ 1, default 12) bounds per-slot sentence retries.

```json
"rtt_perturbation": {
  "enabled": true, "base_tier": "better", "provider": "argos",
  "types": {
    "single":       {"enabled": true, "type": "single_round", "count": 2, "pivots": ["en", "fr"]},
    "multi_hop":    {"enabled": true, "type": "multi_hop", "hops": {"2": 1, "3": 1, "4": 1},
                     "pivots": ["en", "fr", "de", "pt", "es", "zh", "ja", "ru"]},
    "low_resource": {"enabled": true, "type": "low_resource", "count": 2, "hops": [1],
                     "pivots": ["hi", "sw", "bn", "id"]}
  },
  "max_attempts_per_row": 24,
  "min_levenshtein_ratio": 0.01, "max_levenshtein_ratio": 0.35,
  "min_word_length_ratio": 0.6, "max_word_length_ratio": 1.7, "seed": 13
}
```

- **Type entries:** `types` is a non-empty object keyed by entry name (list form is also accepted by config validation) with strict keys `enabled`, `type`, `pivots`, `count`, `hops`, `hop_counts`. `type` ∈ `single_round` | `multi_hop` | `low_resource`. `pivots` must be non-empty unique supported Argos codes; `low_resource` pivots are restricted to the curated **`RTT_LOW_RESOURCE_LANGS = ("hi","sw","bn","id")`** set. Unknown keys/duplicates/negative/bool values/out-of-range hops are rejected.
- **Per-document quota:** `hops` is either a non-empty list of allowed hop counts (each doc slot picks one seeded-randomly, deterministic per doc/type/slot) **or** an object mapping canonical hop string -> exact per-doc count; `hop_counts` is accepted as an alias for the object form (not both). If `count` and a hops object are both present their sums must agree; if `count` is omitted the total is the object sum; a hops list requires `count`. Allowed hops: `single_round`/`low_resource` only `1`; `multi_hop` only `2,3,4` (default `hops=[2,3,4]` when only `count` is given; single/low_resource default `[1]`). Top-level `count`/`pivots` cannot be combined with `types`.
- **Top-level keys:** `enabled` bool, `base_tier` ∈ better/human/both, `provider="argos"`, Levenshtein bounds in [0,1] min≤max, positive word-length bounds min≤max, `seed` int/null (default config seed), `max_attempts_per_row` int≥1 default 12. `count=0`/disabled generates no rows and never instantiates Argos; **`--no-llm` does NOT disable local RTT**.
- **Chain semantics:** `single_round`/`low_resource` pick one pivot from the entry's pivots excluding target language (seeded, only available directions). `multi_hop` hop `h` = number of intermediate pivot languages: chain `lang -> p1 -> ... -> ph -> lang` (h+1 legs), pivots distinct and excluding target, chosen seeded-randomly from available configured pivot chains. Low-resource/single language sanity and filters are identical to v1 (no thresholds loosened).
- **Composite Argos directions (documented caveat):** only direct en↔xx packs are installed (22 directions: 14 v1 high-res + 8 new low-resource en↔hi/sw/bn/id, all under `data/cache/argos/packages`, versions hi 1.1, sw 1.11, bn 1.9, id 1.9 plus v1 versions). Non-English pairs such as `fr->hi` or `de->pt` are Argos **`CompositeTranslation` relays through English** (`a->en` + `en->b`); `ArgosTranslator.is_available(a,b)` returns true for direct or composite, and `model_version(a,b)` returns the direct version or deterministic **`composite:a->en@v+en->b@v`** descriptor. `annotations.rtt.models` is keyed by every hop direction (e.g. `fr->hi`, `hi->fr`) with its direct/composite descriptor; `manifest.negatives.rtt_perturbation.model_versions` records all 118 used directions (22 direct + 96 composite descriptors). Translations are cached under `data/cache/rtt/` keyed by provider/direction/text/model-version (composite descriptor included in the version key); local RTT has **no API cost**. Argos 1.9 Stanza tokenizers are disabled with `ARGOS_CHUNK_TYPE=MINISBD` (with the observed fallback warning for `sw`, which uses English splitting instead).

## 2. Row, triplet, manifest and validator schema

- **RTT candidate row (typed):** keeps `candidate_kind="rtt_perturbed"`, `group="negative_rtt"`, `negative_family="rtt"`, `role="perturbed"`, `complexity="rtt"`, `n_injected_errors=null`, `annotations.label_status="rtt_generated_pending_audit"`, `annotations.errors=[]`, `annotations.scores=null` (never gold; no `gold_negative`/`gold_positive`/`llm_negative`). `annotations.rtt` keeps existing fields (`source_sentence`, `pivot_text`, `back_translated_sentence`, `segment_start/end`, `pivot`, `provider`, `models`, `levenshtein_ratio`, `similarity`, `word_length_ratio`, `input_words`, `output_words`, `attempt`) and adds **`rtt_type`, `hops`, `pivot_chain` (length hops), `hop_directions` (length hops+1 `"a->b"`), `hop_outputs` (length hops+1 outputs; first == `pivot_text`, last == `back_translated_sentence`)**. Legacy `pivot` = `pivot_chain[0]`. Record id/perturbation format remains `...:rtt_<seq>_<first_pivot>` / `rtt_<first_pivot>`; `<seq>` is unique per base across all types. `provenance` adds `rtt_type`, `hops`, `pivot_chain`, `pivots` (= chain), `hop_directions`, `hop_outputs`, and `models` matching `annotations.rtt.models`.
- **Triplets:** RTT triplets copy `rtt_type`, `hops`, `pivot_chain` into row-level fields (only RTT triplets) and into `rtt_negative` alongside `label_status`, `errors`, `scores`, `pivot` (`rtt_negative` keys = 7: `label_status`, `errors`, `scores`, `pivot`, `rtt_type`, `hops`, `pivot_chain`); deterministic triplets keep `gold_negative` only, LLM keep `llm_negative` only, no `gold_positive`. Non-RTT triplets have no row-level RTT fields. Legacy v1 RTT triplets without new metadata remain validator-compatible.
- **Manifest `negatives.rtt_perturbation`:** records config, enabled/count/base_tier/provider/pivots, `max_attempts_per_row`, `total_requested` 280, `total_generated` 220, `total_shortfall` 60, `docs_total` 40, `docs_covered` 39, `attempts_total` 1782, `skip_counts` `{levenshtein_ratio_out_of_range:1551, no_eligible_sentence:6, noop:5}`, `cache` hits 178 / misses 5294, `model_versions` (118), `by_type`, `by_hops`, `by_pivot`, `by_pivot_chain`, `by_lang`, `by_base_tier`, detailed `type_stats` and `hop_stats` (requested/generated/shortfall/attempts_total/skip_counts), and `per_doc` for all 40 docs with requested/generated/shortfall/attempts_total/skip_counts/pivot_counts/pivot_chain_counts plus per-doc `by_type` and `by_hops` details. `manifest.counts` adds **`by_rtt_type`** `{low_resource:58, multi_hop:90, single_round:72}` and **`by_rtt_hops`** `{1:130, 2:34, 3:30, 4:26}`; `sampling.counts` adds triplet `by_rtt_type`/`by_rtt_hops`.
- **Validator (`scripts/validate_triplets.py`):** strictly validates typed config/hops/quotas/low-resource pivot set, chain distinctness/exclusion/availability, hop_directions/hop_outputs consistency, models keyed by every hop direction + composite descriptors, provenance/record ids, triplet metadata/payload exclusivity, per-type/per-hop/per-chain/per-doc manifest stats and counts, sampling RTT counts, and legacy v1 configs/rows/triplets unchanged; tamper tests cover hop dirs/chain/model/triplet/manifest metadata. `scripts/validate_triplets.py` on v2 passes plain and with `.env` secret scan; v1 dataset still validates.

## 3. Build facts, costs, shortfalls and exact hashes

**Command (live sync OpenAI + local Argos):**

```powershell
uv run --env-file .env --with argostranslate synth-mqm build-triplets --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6
```

- **Artifact:** `data/datasets/triplets-8lang-5docs-v2/` — created `2026-12-19T21:48:21Z`, manifest elapsed **8172.57 s** (log wall 8175.5 s), pipeline v0.2.0, schema 1.0, seed 13, backend `openai`, model `gpt-6-luna`, reasoning `low`, concurrency 6; config name `triplets-8lang-5docs-v2`; 8 languages, 5 anchors, 40 docs; deterministic/LLM/BETTER/evaluation configs unchanged from v1.
- **Build cost/LLM usage:** **$0.0087064** (`cost_complete: true`, standard sync no Batch API; cap $0.25 respected). 1855 requests = 35 cached BETTER (35 accepted, $0) + 1358 `llm_perturb` (462 accepted / 889 skipped / 7 rejected, $0.0085441) + 462 `llm_perturb_verify` (303 accepted / 159 rejected, $0.0001623); **1843 cache hits / 12 live calls**; 24,269 input / 12,559 output (9,733 reasoning) / 36,828 total tokens; 210 LLM rows (140 single + 70 multi) on 40 eligible bases; 1055 failure/skip records; orphaned accepted calls 182 generation + 23 verification. Relative to v1, deterministic/BETTER candidate rows and the `positive`/`better`/`negative_rule_based` subsets are **byte-identical** (same sha256); 207/210 LLM rows are byte-identical and 3 LLM rows differ only in cached provenance/verifier flags (texts/labels/errors/scores unchanged; LLM subset hash differs only because of those flags). `documents.jsonl` differs from v1 only in per-document `group_counts.negative_rtt` (new RTT counts); `anchors.jsonl` is byte-identical.
- **RTT yield (honest shortfall, no filter loosening):** requested **280** = 40 docs × 7 (single 2 + multi hops 2/3/4 1 each + low-resource 2); generated **220**, shortfall **60**, docs covered **39/40** (only `en:marginal-cost:ja` generated 0/7; 19 docs generated full 7/7). By type: `single_round` **72/80** (shortfall 8, attempts 280, skips lev 205 / noop 2 / no_eligible_sentence 1); `multi_hop` **90/120** (shortfall 30, attempts 858, skips lev 762 / noop 3 / no_eligible_sentence 3); `low_resource` **58/80** (shortfall 22, attempts 644, skips lev 584 / no_eligible_sentence 2). By hops: 1 = **130/160** (shortfall 30, attempts 924), 2 = **34/40** (shortfall 6, attempts 185), 3 = **30/40** (shortfall 10, attempts 278), 4 = **26/40** (shortfall 14, attempts 395). Total attempts 1782, skips `{levenshtein_ratio_out_of_range:1551, no_eligible_sentence:6, noop:5}`; cache hits/misses 178/5294; local cost $0.
- **RTT by pivot / chain / language / base tier:** `by_pivot` `{en:44, fr:60, hi:19, sw:13, id:15, bn:11, de:12, es:11, ja:13, pt:8, ru:7, zh:7}`; `by_pivot_chain` has 85 distinct chains (full map in manifest; single/low chains are the pivot itself; multi-hop chains are `p1->...->ph`); `by_lang` `{en:34, fr:31, de:31, pt:28, es:32, zh:23, ja:13, ru:28}`; `by_base_tier` `{better:186, human:34}` (all 5 English target docs use their human/anchor base under `base_tier="better"`).
- **Per-doc shortfalls (21 docs; other 19 docs full 7/7):** `en:marginal-cost:ja` 0/7; `en:marginal-cost:ru` 1/7; `en:timothy-snyder:pt` 1/7; `en:timothy-snyder:ja` 2/7; `en:timothy-snyder:es` 5/7; `en:poetry:zh` 2/7; `en:poetry:ja` 2/7; `en:poetry:de` 4/7; `en:poetry:fr` 6/7; `en:mount-everest:ja` 6/7; `en:mount-everest:pt` 6/7; `en:timothy-snyder:fr` 6/7; `en:marginal-cost:de` 6/7; `en:marginal-cost:en` 6/7; `en:marginal-cost:fr` 6/7; `en:vaccine:es` 6/7; `en:vaccine:fr` 6/7; `en:vaccine:ru` 6/7; `en:vaccine:ja` 3/7; `en:vaccine:zh` 4/7; `en:marginal-cost:zh` 3/7. Full per-doc requested/generated/shortfall/attempts/skip/pivot/type/hop details are in `manifest.json` → `negatives.rtt_perturbation.per_doc` and rendered in `REPORT.md`/`reader.html`.
- **Candidate counts (3197):** human 40, better 35, perturbed 2692 (single 942 / n=2 1000 / n=3 500 / n=4 250), llm_perturbed 210, rtt_perturbed 220; complexity single 1082 / multi 1820 / rtt 220; label statuses: `anchor_reference` 5, `clean_seed_assumed` 35, `agent_claimed_improvement` 35, `gold_by_construction` 2692, `llm_generated_pending_audit` 210, `rtt_generated_pending_audit` 220; by lang `{en:254, fr:434, de:435, pt:434, es:440, zh:385, ja:381, ru:434}`.
- **Triplets (210):** negative group `negative_rule_based` **159** + `negative_llm` **13** + `negative_rtt` **38**; complexity multi 70 / single 102 / rtt 38; typed injected-error counts 1→102, 2→46, 3→15, 4→9 (RTT has null count); source role anchor 12 / human 99 / better 99; positive tier human 114 / better 96; direction en→non-en 12 / non-en→en 18 / non-en→non-en 180; 20 sampled pairs (4/anchor), skipped combos `[]`. Quota fallbacks: `single_filling_rtt_quota=32`, all other counters 0 (human-tier non-English targets have no RTT pool under RTT `base_tier="better"`). RTT triplets by type: single_round 16 / multi_hop 15 / low_resource 7; by hops: 1→23, 2→7, 3→6, 4→2; by first pivot: `{fr:14, en:8, bn:3, hi:2, ja:2, de:2, ru:2, es:1, id:1, pt:1, sw:1, zh:1}`; by target lang `{fr:6, en:6, es:6, zh:5, de:4, ja:4, pt:4, ru:3}`. All RTT triplets carry row-level `rtt_type`/`hops`/`pivot_chain` and 7-key `rtt_negative`; deterministic/LLM payloads exclusive as above.
- **Dataset files (`manifest.files`, sha256; `manifest.json` is `c6ec784e…0ab2f3`):**

| file | rows | bytes | sha256 |
|---|---:|---:|---|
| `documents.jsonl` | 40 | 1,387,871 | `b4847b9148e74ad0c5e5dd0f874b8ed3fb2dbec975b7bfc91e294cadd7b08623` |
| `anchors.jsonl` | 5 | 11,235 | `b4bd1d5abc59a01392371c1eab9359632388f1de2f07027ddfeb9002848940a5` |
| `candidates.jsonl` | 3197 | 226,958,737 | `c4c6fe8f8e87dc1be1c35be230ccb2ee9cf47e6c88a8b25ced369b3342c5e929` |
| `triplets.jsonl` | 210 | 23,228,643 | `52e92aee6f256c0aa0e64fe8196874e9b0a6003f84dab52b28c8e0ef1092e204` |
| `subsets/positive.jsonl` | 40 | 1,414,691 | `ecbd70b032e758fce833795b1ccf59de6c85b55b350105df6515fc7b563e4aac` |
| `subsets/better.jsonl` | 35 | 3,461,817 | `cfa1a433a51ef91c7aa79847c053fd04a79ba3bf6779d2b8222dd154e7c83d50` |
| `subsets/negative_rule_based.jsonl` | 2692 | 188,809,062 | `764a01e9c8fae2b50e40b851113fbfc1b7fa0298eeb65fd48263b2d435a89445` |
| `subsets/negative_llm.jsonl` | 210 | 15,918,262 | `50b32c388bf5f39f14f91838165f178a7e33b32c08256401c4d7426d7f228849` |
| `subsets/negative_rtt.jsonl` | 220 | 17,354,905 | `03b1df26cad1014100872801c9ffe9721822ba31096ed14eb2ee0ff4e27bd447` |
| `subsets/document_groups.jsonl` | 40 | 1,576,936 | `0a7811064264ad4162ae57876ab64a5d563e5dc7dce0f8c7496eb3fb47cc055c` |

Root metadata/files: `manifest.json` 1,479,356 B `c6ec784e4ab95b904aad2db3bb9972416eaf68ab167e27d2d8bf004d1d0ab2f3`; `usage.json` 1,894,482 B `2da749462f3f732fbfbc8e8286274a1cb8dbe2c412290936022d6589f6743be5`; `failures.jsonl` 727,933 B `7de65ea86125d73c4cdd785e68be37b0ea4ca068c42143c06066f7a4da3fc4bd`; `REPORT.md` 100,704 B `0d9f84c2fed8be9b606b7ea84e510cabe944728c71737f4b0ff8efc0fe5a1ab0`; `LICENSE-DATA.md` 1,685 B `47924fefd005a7c73f62eab0fae9e43693047f1c7e7df88f45f34004d79e7901`; `reader.html` 1,418,582 B `8b6f89b3073ec60b3331115d0f0f8ae9616536d24ebb9171689be3ab1ae45269`.
**Export:** `data/exports/triplets-8lang-5docs-v2.zip` **130,467,992 B**, sha256 `c409e846bb994d93a4c43e4095bf9858b8a837445e927ad3b7da620776869017`; sidecar `data/exports/triplets-8lang-5docs-v2.zip.sha256` matches; 16 entries (10 root + 6 subsets incl. `subsets/negative_rtt.jsonl`) byte-identical; `validate_triplets.py` + `validate_dataset.py` pass (plain and `.env` secret scan).
**Tests/lint:** full suite **135 passed**; scoped ruff clean (`synth_mqm/rtt_perturb.py`, `synth_mqm/triplets.py`, `synth_mqm/evaluate_triplets.py`, `synth_mqm/evaluate_rtt_types.py`, `scripts/evaluate_rtt_types.py`, `scripts/validate_triplets.py`, tests).

## 4. Direct RTT-type blind judge evaluation (all 220 RTT rows)

Implementation: `synth_mqm/evaluate_rtt_types.py` + `scripts/evaluate_rtt_types.py`. It judges **every generated RTT row** with the unchanged blind **`judge-v1`** system/user prompts (`system sha256 76acf480fb3bdb90831591679dc26adb61e844cb0d7044e71d765f9e7759851a`), SOURCE=`annotations.rtt.source_sentence` vs TARGET=`annotations.rtt.back_translated_sentence`, `source_lang = target_lang = row.lang`. Prompts contain only language names + SOURCE/TARGET text (no record id/type/hops/pivot/label metadata). Inputs are deduplicated by `judge_input_key`, cached in `data/cache/judge` via `OpenAIJSONBackend`/`ReplayBackend`, and budget/consecutive-failure guarded; scores derive algorithmically from judge errors (weights critical 25 / major 5 / minor 1 / minor fluency-punctuation 0.1; CJK-aware word counts).

**Command:**

```powershell
uv run --env-file .env python scripts\evaluate_rtt_types.py --dataset data\datasets\triplets-8lang-5docs-v2 --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 --out-dir data\evaluations\triplets-8lang-5docs-v2-rtt-types --max-cost-usd 0.5
```

- **Run:** generated `2026-12-19T21:49:12Z`; 220 RTT rows → 220 unique judge inputs (0 duplicates collapsed; prompt chars total 109,813 / max 838); **220/220 accepted, 0 failed**; 220 live calls (0 cached hits), budget `$0.040676 / $0.50`, `stopped=false`, all 220 executed; input 171,740 / output 47,004 (reasoning 28,076) / total 218,744 tokens; **cost $0.040676** (`cost_complete: true`; ledger `judge_calls.jsonl` 220 billed calls matches usage). Local RTT has no cost; only judge API was billed.
- **Overall metrics:** mean penalty **4.9614** (median 5.0), mean errors **1.4955**, flagged **72.27%**, any major/critical **53.64%**, any accuracy/terminology **67.27%** (= meaning-error rate), major+ accuracy/terminology **53.64%**, fluency-only **4.09%**, clean/no-error **27.73%**; mean accuracy penalty 4.5273, terminology 0.2591 (meaning 4.7864), fluency 0.1568, style 0.0182.
- **By RTT type (objective comparison):** `single_round` n=72 mean penalty **2.9667** (median 1.0), mean errors 0.9306, flagged 55.56%, meaning errors **48.61%**, major+meaning 38.89%, clean **44.44%**; `multi_hop` n=90 mean penalty **5.2978** (median 5.0), mean errors 1.6444, flagged 80.0%, meaning **73.33%**, major+meaning 54.44%, clean 20.0%; `low_resource` n=58 mean penalty **6.9155** (median 6.0), mean errors 1.9655, flagged 81.03%, meaning **81.03%**, major+meaning 70.69%, clean 18.97%. **Low-resource degraded most** on penalty, meaning-error rate, major+meaning and clean rate; **single-round degraded least**; multi-hop is intermediate overall (with hops-dependent non-monotonicity below). Explicit rankings (lower = less degradation, exploratory LLM-judge proxy, **pending audit / NOT human gold**): by mean penalty ascending → `single_round` (2.9667) < `multi_hop` (5.2978) < `low_resource` (6.9155); by meaning-error rate ascending → `single_round` (48.61%) < `multi_hop` (73.33%) < `low_resource` (81.03%).
- **By hops:** 1 (n=130, includes single + low-resource) mean penalty 4.7285 / meaning 63.08% / clean 33.08%; 2 (n=34) **2.9324** / 58.82% / clean 26.47%; 3 (n=30) **7.0333** / 80.0% / clean 16.67%; 4 (n=26) 6.3885 / 84.62% / clean 15.38%. By type × hops (rankings): mean penalty ascending → multi_hop hops2 (2.9324, n=34) < single_round hops1 (2.9667, n=72) < multi_hop hops4 (6.3885, n=26) < low_resource hops1 (6.9155, n=58) < multi_hop hops3 (7.0333, n=30); meaning-error rate ascending → single_round hops1 (48.61%) < multi_hop hops2 (58.82%) < multi_hop hops3 (80.0%) < low_resource hops1 (81.03%) < multi_hop hops4 (84.62%). Hops are not monotone (hops2 ≈ single-round; hops3/4 are harsher; low-resource single hop is harsher than any multi-hop aggregate).
- **By pivot (exploratory; confounded with target language/type):** `by_pivot` in `summary.json`; extremes: `zh` mean 9.7286 (n=7, 100% meaning), `bn` 9.0909 (n=11, 100%), `ja` 9.0769 (n=13, 100%), `id` 7.0 (n=15), `sw` 6.1538 (n=13), `hi` 6.1105 (n=19); milder `pt` 1.625 (n=8), `de` 2.1833 (n=12), `en` 3.1477 (n=44), `fr` 4.3067 (n=60). Low-resource pivots `hi/sw/bn/id` are used only by low-resource type; target-language pivots only by single/multi.
- **By target language:** `ja` 1.6231 (n=13), `zh` 2.9435 (n=23), `ru` 3.6071 (n=28), `en` 5.2059 (n=34), `es` 5.5375 (n=32), `pt` 5.7179 (n=28), `fr` 5.7484 (n=31), `de` 6.7484 (n=31). **By base tier:** better 4.9167 (n=186) vs human 5.2059 (n=34) (human rows are English target docs under `base_tier="better"`, so confounded).
- **Artifacts (`data/evaluations/triplets-8lang-5docs-v2-rtt-types/`):** `results/rtt_rows.jsonl` 220 rows, 584,014 B, `dc153d31006be27a28959d03794a5365262cad8270550ae19e07ff7f376cca23`; `summary.json` 38,345 B `60e38d3d7badb9af5adf1ae42216425152ad3d383842affead2d552d05f83961`; `summary_tables.md` 10,914 B `01bdfc53ba4795755bbae307244ce4032fae17f7c8d344753db54738aa7ee1d2`; `usage.json` 1,814 B `4f5e4bf7c3450d6862287ae19cc74a8a992c346d96475d7dd26856927368b467`; `judge_calls.jsonl` 127,748 B `774ca608e6d6fbd5d5f43bce0f37d4cd4d91755337de5225b08a7746ee32e48f`.

### Direct RTT-type tables (verbatim from `summary_tables.md`, headings demoted)

#### RTT-type blind MQM-judge evaluation — triplets-8lang-5docs-v2

- Generated: 2026-12-19T21:49:12Z · judge prompt `judge-v1` (system sha256 `76acf480fb3bdb90831591679dc26adb61e844cb0d7044e71d765f9e7759851a`) · **blind** (language names + SOURCE/TARGET only)
- Scope: **all generated RTT rows** (220 rows; SOURCE=source_sentence vs TARGET=back_translated_sentence; source_lang = target_lang = row lang)
- Backend: **openai** · model: **gpt-6-luna** · reasoning effort `low` · max_output_tokens 4096 · concurrency 6 · max_attempts 2
- Scoring: `score_judge_errors`/`score_errors` weights critical 25 / major 5 / minor 1 / minor fluency-punctuation 0.1; words = CJK-aware `word_count`.
- **Pending audit / NOT human gold:** all evaluated RTT rows are `rtt_generated_pending_audit` with `errors=[]`, `scores=null`; metrics below are an LLM-judge proxy for comparing RTT types, not typed MQM gold annotations.

##### Inputs, dedupe, usage and cost

| metric | value |
|---|---|
| RTT rows | 220 |
| unique judge inputs | 220 |
| duplicates collapsed | 0 |
| prompt chars total unique | 109813 |
| prompt chars max unique | 838 |
| requests (unique inputs) | 220 |
| accepted | 220 |
| failed | 0 |
| cached hits | 0 |
| live requests | 220 |
| input tokens | 171740 |
| cached input tokens | 0 |
| cache write tokens | 0 |
| output tokens | 47004 |
| reasoning tokens | 28076 |
| total tokens | 218744 |
| cost USD | 0.04067600 |
| cost_complete | True |
| providers | openai |
| models | gpt-6-luna |

- Cumulative ledger (`judge_calls.jsonl`): 220 billed calls, 218744 tokens, cost USD 0.04067600 (cost_complete=True).
- Budget guard: live cost USD 0.040676 of cap 0.5; stopped=False; executed 220 keys, unexecuted 0.

**Failures:** 0.

##### Overall RTT judge-proxy metrics

| n | judged | failed | mean_penalty | median_penalty | mean_errs | flagged% | major+% | meaning% | major+meaning% | fluency_only% | clean% | mean_acc_pen | mean_meaning_pen | mean_flu_pen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 220 | 220 | 0 | 4.9614 | 5 | 1.4955 | 72.27 | 53.64 | 67.27 | 53.64 | 4.09 | 27.73 | 4.5273 | 4.7864 | 0.1568 |

##### By RTT type

| rtt_type | n | judged | failed | mean_penalty | median_penalty | mean_errs | flagged% | major+% | meaning% | major+meaning% | fluency_only% | clean% | mean_acc_pen | mean_meaning_pen | mean_flu_pen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| low_resource | 58 | 58 | 0 | 6.9155 | 6 | 1.9655 | 81.03 | 70.69 | 81.03 | 70.69 | 0 | 18.97 | 6.4828 | 6.6897 | 0.2086 |
| multi_hop | 90 | 90 | 0 | 5.2978 | 5 | 1.6444 | 80 | 54.44 | 73.33 | 54.44 | 5.56 | 20 | 4.8333 | 5.0778 | 0.1978 |
| single_round | 72 | 72 | 0 | 2.9667 | 1 | 0.9306 | 55.56 | 38.89 | 48.61 | 38.89 | 5.56 | 44.44 | 2.5694 | 2.8889 | 0.0639 |

##### By hops

| hops | n | judged | failed | mean_penalty | median_penalty | mean_errs | flagged% | major+% | meaning% | major+meaning% | fluency_only% | clean% | mean_acc_pen | mean_meaning_pen | mean_flu_pen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 130 | 130 | 0 | 4.7285 | 5 | 1.3923 | 66.92 | 53.08 | 63.08 | 53.08 | 3.08 | 33.08 | 4.3154 | 4.5846 | 0.1285 |
| 2 | 34 | 34 | 0 | 2.9324 | 2 | 1.2353 | 73.53 | 38.24 | 58.82 | 38.24 | 11.76 | 26.47 | 2.3824 | 2.6765 | 0.2265 |
| 3 | 30 | 30 | 0 | 7.0333 | 5 | 1.9667 | 83.33 | 63.33 | 80 | 63.33 | 3.33 | 16.67 | 6.6 | 6.8 | 0.2 |
| 4 | 26 | 26 | 0 | 6.3885 | 5 | 1.8077 | 84.62 | 65.38 | 84.62 | 65.38 | 0 | 15.38 | 6 | 6.2308 | 0.1577 |

##### By RTT type × hops

| rtt_type | hops | n | judged | failed | mean_penalty | median_penalty | mean_errs | flagged% | major+% | meaning% | major+meaning% | fluency_only% | clean% | mean_acc_pen | mean_meaning_pen | mean_flu_pen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| low_resource | 1 | 58 | 58 | 0 | 6.9155 | 6 | 1.9655 | 81.03 | 70.69 | 81.03 | 70.69 | 0 | 18.97 | 6.4828 | 6.6897 | 0.2086 |
| multi_hop | 2 | 34 | 34 | 0 | 2.9324 | 2 | 1.2353 | 73.53 | 38.24 | 58.82 | 38.24 | 11.76 | 26.47 | 2.3824 | 2.6765 | 0.2265 |
| multi_hop | 3 | 30 | 30 | 0 | 7.0333 | 5 | 1.9667 | 83.33 | 63.33 | 80 | 63.33 | 3.33 | 16.67 | 6.6 | 6.8 | 0.2 |
| multi_hop | 4 | 26 | 26 | 0 | 6.3885 | 5 | 1.8077 | 84.62 | 65.38 | 84.62 | 65.38 | 0 | 15.38 | 6 | 6.2308 | 0.1577 |
| single_round | 1 | 72 | 72 | 0 | 2.9667 | 1 | 0.9306 | 55.56 | 38.89 | 48.61 | 38.89 | 5.56 | 44.44 | 2.5694 | 2.8889 | 0.0639 |

##### By pivot

| pivot | n | judged | failed | mean_penalty | median_penalty | mean_errs | flagged% | major+% | meaning% | major+meaning% | fluency_only% | clean% | mean_acc_pen | mean_meaning_pen | mean_flu_pen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bn | 11 | 11 | 0 | 9.0909 | 10 | 2.1818 | 100 | 100 | 100 | 100 | 0 | 0 | 9.0909 | 9.0909 | 0 |
| de | 12 | 12 | 0 | 2.1833 | 0.6 | 1 | 58.33 | 25 | 41.67 | 25 | 16.67 | 41.67 | 2 | 2 | 0.1833 |
| en | 44 | 44 | 0 | 3.1477 | 1 | 0.9773 | 59.09 | 40.91 | 52.27 | 40.91 | 6.82 | 40.91 | 2.7955 | 3.0227 | 0.1023 |
| es | 11 | 11 | 0 | 4.1 | 5 | 1.2727 | 81.82 | 63.64 | 63.64 | 63.64 | 9.09 | 18.18 | 3.8182 | 3.9091 | 0.1 |
| fr | 60 | 60 | 0 | 4.3067 | 2.5 | 1.3667 | 68.33 | 45 | 63.33 | 45 | 3.33 | 31.67 | 3.6833 | 4.15 | 0.14 |
| hi | 19 | 19 | 0 | 6.1105 | 5 | 1.9474 | 73.68 | 57.89 | 73.68 | 57.89 | 0 | 26.32 | 5.3158 | 5.8421 | 0.2684 |
| id | 15 | 15 | 0 | 7 | 6 | 1.9333 | 73.33 | 66.67 | 73.33 | 66.67 | 0 | 26.67 | 6.7333 | 6.8 | 0.2 |
| ja | 13 | 13 | 0 | 9.0769 | 10 | 2.3077 | 100 | 92.31 | 100 | 92.31 | 0 | 0 | 8.4615 | 8.8462 | 0.2308 |
| pt | 8 | 8 | 0 | 1.625 | 0 | 0.625 | 37.5 | 25 | 37.5 | 25 | 0 | 62.5 | 1.5 | 1.625 | 0 |
| ru | 7 | 7 | 0 | 3.3 | 2 | 1.1429 | 85.71 | 42.86 | 71.43 | 42.86 | 14.29 | 14.29 | 3.1429 | 3.1429 | 0.1571 |
| sw | 13 | 13 | 0 | 6.1538 | 6 | 1.8462 | 84.62 | 69.23 | 84.62 | 69.23 | 0 | 15.38 | 5.6923 | 5.7692 | 0.3077 |
| zh | 7 | 7 | 0 | 9.7286 | 5.1 | 3 | 100 | 71.43 | 100 | 71.43 | 0 | 0 | 9.4286 | 9.4286 | 0.3 |

##### By language

| lang | n | judged | failed | mean_penalty | median_penalty | mean_errs | flagged% | major+% | meaning% | major+meaning% | fluency_only% | clean% | mean_acc_pen | mean_meaning_pen | mean_flu_pen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| de | 31 | 31 | 0 | 6.7484 | 5 | 1.9032 | 83.87 | 64.52 | 80.65 | 64.52 | 3.23 | 16.13 | 6.2258 | 6.5806 | 0.1355 |
| en | 34 | 34 | 0 | 5.2059 | 5 | 1.4412 | 76.47 | 61.76 | 73.53 | 61.76 | 0 | 23.53 | 5 | 5.0294 | 0.1471 |
| es | 32 | 32 | 0 | 5.5375 | 5 | 1.7188 | 78.12 | 62.5 | 78.12 | 62.5 | 0 | 21.88 | 4.9062 | 5.25 | 0.2875 |
| fr | 31 | 31 | 0 | 5.7484 | 3 | 1.9355 | 74.19 | 45.16 | 67.74 | 45.16 | 6.45 | 25.81 | 5.2258 | 5.3871 | 0.329 |
| ja | 13 | 13 | 0 | 1.6231 | 0 | 0.4615 | 30.77 | 23.08 | 23.08 | 23.08 | 7.69 | 69.23 | 1.6154 | 1.6154 | 0.0077 |
| pt | 28 | 28 | 0 | 5.7179 | 5 | 1.4643 | 82.14 | 71.43 | 78.57 | 71.43 | 3.57 | 17.86 | 4.7857 | 5.6071 | 0.1107 |
| ru | 28 | 28 | 0 | 3.6071 | 2 | 1.1786 | 60.71 | 39.29 | 57.14 | 39.29 | 0 | 39.29 | 3.3929 | 3.5714 | 0 |
| zh | 23 | 23 | 0 | 2.9435 | 1 | 1.1304 | 65.22 | 39.13 | 47.83 | 39.13 | 17.39 | 34.78 | 2.7826 | 2.8261 | 0.1174 |

##### By base tier

| base_tier | n | judged | failed | mean_penalty | median_penalty | mean_errs | flagged% | major+% | meaning% | major+meaning% | fluency_only% | clean% | mean_acc_pen | mean_meaning_pen | mean_flu_pen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better | 186 | 186 | 0 | 4.9167 | 5 | 1.5054 | 71.51 | 52.15 | 66.13 | 52.15 | 4.84 | 28.49 | 4.4409 | 4.7419 | 0.1586 |
| human | 34 | 34 | 0 | 5.2059 | 5 | 1.4412 | 76.47 | 61.76 | 73.53 | 61.76 | 0 | 23.53 | 5 | 5.0294 | 0.1471 |

##### Explicit rankings (LLM-judge proxy; pending audit, NOT human gold)

- Exploratory ranking of pending-audit RTT negative rows by blind LLM-judge proxy metrics (judge-v1 gpt-6-luna); lower mean penalty / lower meaning-error rate = less degradation. These are NOT human gold labels and all RTT rows remain pending independent audit.

###### By RTT type — mean penalty ascending (least degraded first)

| rank | rtt_type | n | judged | mean_penalty_total |
|---|---|---|---|---|
| 1 | single_round | 72 | 72 | 2.9667 |
| 2 | multi_hop | 90 | 90 | 5.2978 |
| 3 | low_resource | 58 | 58 | 6.9155 |

###### By RTT type — meaning-error rate ascending (least meaning damage first)

| rank | rtt_type | n | judged | any_accuracy_terminology_pct |
|---|---|---|---|---|
| 1 | single_round | 72 | 72 | 48.61 |
| 2 | multi_hop | 90 | 90 | 73.33 |
| 3 | low_resource | 58 | 58 | 81.03 |

###### By RTT type × hops — mean penalty ascending

| rank | rtt_type | hops | n | judged | mean_penalty_total |
|---|---|---|---|---|---|
| 1 | multi_hop | 2 | 34 | 34 | 2.9324 |
| 2 | single_round | 1 | 72 | 72 | 2.9667 |
| 3 | multi_hop | 4 | 26 | 26 | 6.3885 |
| 4 | low_resource | 1 | 58 | 58 | 6.9155 |
| 5 | multi_hop | 3 | 30 | 30 | 7.0333 |

###### By RTT type × hops — meaning-error rate ascending

| rank | rtt_type | hops | n | judged | any_accuracy_terminology_pct |
|---|---|---|---|---|---|
| 1 | single_round | 1 | 72 | 72 | 48.61 |
| 2 | multi_hop | 2 | 34 | 34 | 58.82 |
| 3 | multi_hop | 3 | 30 | 30 | 80 |
| 4 | low_resource | 1 | 58 | 58 | 81.03 |
| 5 | multi_hop | 4 | 26 | 26 | 84.62 |

##### Pending audit note and limitations

- All evaluated RTT rows carry label_status=rtt_generated_pending_audit with errors=[] and scores=null (no typed MQM gold labels/scores). Judge scores/breakdowns are a blind LLM-judge proxy (judge-v1) for comparing RTT types, NOT human gold; never report them as gold MQM scores. Argos composite directions (non-English pairs) relay through installed a->en + en->b packs and are recorded as deterministic composite model descriptors.
- Single blind LLM-judge pass (judge-v1, gpt-6-luna) per unique sentence pair; no human audit.
- RTT rows remain pending-audit negatives (no typed gold labels/scores); judge proxy metrics are sampled from the same model family used for other pipeline tiers and should not be read as gold MQM.
- Same-language judge input (SOURCE=source sentence, TARGET=back-translated sentence) compares a short sentence pair; judge calibration may differ from long-document translation judging.
- Rows sharing an identical (lang, source_sentence, back_translated_sentence) judge input are deduplicated and share one judge call; usage/cost is counted once per unique judge input.
- Non-English Argos directions are composite translations via English packs (a->en + en->b), not direct bilingual models; model_versions descriptors record both composite legs.
- Honest shortfalls remain where strict ratio/word-length/script filters rejected every eligible sentence; no thresholds were loosened.


## 5. Sampled blind triplet evaluation on v2 (`evaluate_triplets.py`)

`synth_mqm/evaluate_triplets.py` now carries/aggregates typed RTT triplet metadata (`by_rtt_type`, `by_rtt_hops`, `by_rtt_pivot` in `summary.json`; stratum keys `rtt_type`/`rtt_hops` accepted by config/CLI; result rows carry `rtt_type`, `rtt_hops`, `rtt_pivot_chain`, `rtt_pivot`). The v2 sampled run uses the same config/evaluation protocol as v1: `sample_triplets=60`, `sample_direct_pairs=20`, `sample_seed=13`, `stratify_by=["source_role","positive_tier","negative_complexity","target_lang"]`, `judge-v1`, `gpt-6-luna` low, concurrency 6, cap `$0.50`.

```powershell
uv run --env-file .env python scripts\evaluate_triplets.py --dataset data\datasets\triplets-8lang-5docs-v2 --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 --out-dir data\evaluations\triplets-8lang-5docs-v2 --max-cost-usd 0.5
```

- **Run:** generated `2026-12-19T21:50:38Z`; **60/210 triplets selected** (150 excluded) in 86 strata and **20/35 direct docs** (15 excluded) in 7 strata; 160 occurrences → **132 unique judge inputs** (28 duplicates collapsed: unique triplet 97 = 37 positive + 60 negative; unique direct 37; 2 shared; 3 direct identical-text pairs); **132/132 accepted, 0 failed**; **116 cached hits + 16 live calls**; input 388,409 / cache-write 388,361 / output 18,627 (reasoning 6,209) / total 407,036 tokens; **cost $0.05786343** (`cost_complete: true`, budget `$0.05786/$0.50`, `stopped=false`, all executed; ledger 16 billed calls). Sampled triplet composition: negative groups **rule-based 42 + LLM 6 + RTT 12** (18 pending audit); complexity multi 23 rule + 2 LLM, single 19 rule + 4 LLM, rtt 12; RTT sampled types **single_round 6 + multi_hop 6** (no low_resource triplet sampled; hops 1→6, 2→2, 3→3, 4→1); typed error counts n=1 23, n=2 12, n=3 9, n=4 4 (12 RTT null); source role human 27 / better 24 / anchor 9; positive tier human 26 / better 34; target lang ru 12, ja 8, de 7, fr 6, es 6, pt 6, zh 11, en 4; 41 distinct negative op labels.
- **Triplet overall:** **33 positive wins / 6 ties / 21 positive worse (55.0% wins)**; mean positive penalty 31.6167 vs negative 42.535; mean margin **+10.9183** (median 4.5); mean errors 5.8167 vs 7.75; clean positives 100% flagged (60/60).
- **By negative group:** `negative_rule_based` (n=42) 22W/3T/17L (52.38% wins, margin +7.3119, 33.0 vs 40.3119); **`negative_rtt` (n=12) 8W/2T/2L (66.67% wins, margin +30.0833, 32.0833 vs 62.1667, mean errors 6.0833 vs 11.8333)**; `negative_llm` (n=6) 3W/1T/2L (50% wins, margin -2.1667, 21.0 vs 18.8333). RTT sampled triplets: `multi_hop` (n=6) 5W/1T/0L (83.33% wins, margin +64.3333, 23.3333 vs 87.6667); `single_round` (n=6) 3W/1T/2L (50% wins, margin -4.1667, 40.8333 vs 36.6667). RTT triplets by sampled hops (all n tiny): hops1 n=6 (3/1/2, -4.1667), hops2 n=2 (1/1/0, +48.0), hops3 n=3 (3/0/0, +85.0), hops4 n=1 (1/0/0, +35.0). Pivot sampled: en n=3 (2/1/0), fr n=7 (4/1/2), ja n=1 (1/0/0), zh n=1 (1/0/0). **Candidate caveat:** sampled RTT cells are tiny and no low_resource triplet entered the sample; the direct all-RTT-row evaluation above (n=58 low_resource) is the primary type comparison.
- **By complexity / typed injected error count:** single n=23 (13W/3T/7L, 56.52% wins, margin +11.7826, penalties 32.6087 vs 44.3913); multi n=25 (12W/1T/12L, 48.0%, margin +0.924, 30.48 vs 31.404); rtt n=12 (8W/2T/2L, 66.67%, margin +30.0833, 32.0833 vs 62.1667). Typed injected-error counts (RTT null excluded): n=1 n=23 (13W/3T/7L, +11.7826); n=2 n=12 (7W/1T/4L, 58.33%, -3.5); n=3 n=9 (3W/0T/6L, 33.33%, -2.5556); n=4 n=4 (2W/0T/2L, 50.0%, +22.025).
- **Direct human-vs-BETTER (20 sampled docs; unchanged from v1):** mean human penalty **33.6** vs BETTER **30.405**, paired mean delta **-3.195**, **9 wins / 3 ties / 8 losses**; 3 ties are zero-edit identical docs; both flagged 100%; result file hash `04ec2158…2386b` identical to v1.
- **Judge vs construction gold (42 deterministic-gold sampled negatives; 18 pending-audit negatives excluded: 6 LLM + 12 RTT):** detection 100%; mean gold penalty **11.4095** vs judge **40.3119** (ratio **3.5332×**); **Spearman 0.0526**; severity exact **59.52%** / within one level **92.86%**; mean judge errors 7.1905 vs gold 1.9524. By complexity: multi n=23 gold 14.7739 vs judge 32.8304 (2.2222×, Spearman -0.1942, exact 73.91%, within 100%); single n=19 gold 7.3368 vs judge 49.3684 (6.7289×, Spearman +0.5642, exact 42.11%, within 84.21%). By typed error count: n=1 n=19 gold 7.3368/judge 49.3684; n=2 n=10 11.82/35.0; n=3 n=9 13.9111/24.6667; n=4 n=4 24.1/45.775. Clean positives flagged 100% (human 28.4615, better 34.0294); source-role paired comparison has **n_pairs=0** matched in this sample (no conclusion). Pending-audit negatives report n=18 judged, by group `{negative_llm:6, negative_rtt:12}`.
- **Evaluation artifacts (`data/evaluations/triplets-8lang-5docs-v2/`):** `results/triplets.jsonl` 60 rows 507,956 B `85fc885aeb209f48655d247a94dccae97298c9bdff85e4786b0602f64b5ae459`; `results/direct_human_vs_better.jsonl` 20 rows 134,811 B `04ec2158f283f6c01955c4005230efbbc2f0073903284eb77beaa98d8672386b`; `summary.json` 198,819 B `8ef8b69cd4ab03a4541a3e2f0c90cb4ee6e639bef9c204d47f0d76a1c6af113b`; `summary_tables.md` 31,672 B `d5aaa0dd4fefd1503fd31e58966a2cf04a8f4ab3205e76b7e7f5672b364ceb4d`; `usage.json` 47,140 B `482fa58d056c6a575e9a4ea50565e57e46ca74e0a2fd5a7f0f1b72e590c858ff`; `judge_calls.jsonl` 16 billed ledger entries 9,871 B `88cfa7a4a69aeb0858227d4633fa661d931404a3759956a6297079d6be9353a0`. Joined pair export: `evaluation/judged_pairs.jsonl` **132 unique judged pairs** from 160 occurrences (120 triplet usages + 40 direct usages; 28 duplicates collapsed; 20 multi-usage pairs, max 4 usages/pair), 11,455,205 B, sha256 `0b3c25560d79493c7dcbab55905a1b94bbf1a9db793e48985b43334efaf9402c`.

### Sampled triplet evaluation tables (verbatim from `summary_tables.md`, headings demoted)

#### Triplet MQM-judge evaluation — triplets-8lang-5docs-v2

- Generated: 2026-12-19T21:50:38Z · judge prompt `judge-v1` (system sha256 `76acf480fb3bdb90831591679dc26adb61e844cb0d7044e71d765f9e7759851a`) · **blind** (language names + SOURCE/TARGET only)
- Backend: **openai** · model: **gpt-6-luna** · reasoning effort: `low` · max_output_tokens 4096 · concurrency 6 · max_attempts 2
- Scoring: `score_judge_errors`/`score_errors` weights critical 25 / major 5 / minor 1 / minor fluency-punctuation 0.1; words = CJK-aware `word_count`.

##### Evaluation sampling (seeded stratified subset)

- Config: `sample_triplets=60` · `sample_direct_pairs=20` · `sample_seed=13` · `stratify_by=['source_role', 'positive_tier', 'negative_complexity', 'target_lang']` (null/<=0 = all; empty `stratify_by` = seeded uniform shuffle)
- Subset evaluated: **true** · totals/excluded: triplets 60/210 selected (150 excluded), direct docs 20/35 selected (15 excluded).

| collection | total | selected | excluded | strata | configured_sample |
|---|---|---|---|---|---|
| triplets | 210 | 60 | 150 | 86 | 60 |
| direct human-vs-BETTER docs | 35 | 20 | 15 | 7 | 20 |

- Selection: seeded within-stratum shuffle + round-robin over seeded-shuffled strata; one stratum ('all') when stratify_by is empty; selected rows are returned in dataset order. Full strata counts and selected ids are in `summary.json` → `evaluation_sampling` and in `usage.json`; each result row embeds its collection's total/selected/excluded counts.

##### Inputs, dedupe, usage and cost

| metric | value |
|---|---|
| triplet positive occurrences | 60 |
| triplet negative occurrences | 60 |
| direct human-vs-BETTER occurrences | 40 |
| total judge occurrences | 160 |
| unique judge inputs | 132 |
| duplicates collapsed | 28 |
| unique triplet inputs | 97 |
| unique direct inputs | 37 |
| shared between triplet and direct | 2 |
| direct identical-text pairs (0-edit BETTER) | 3 |

| usage | value |
|---|---|
| requests (unique inputs) | 132 |
| accepted | 132 |
| failed | 0 |
| cached hits | 116 |
| live requests | 16 |
| input tokens | 388409 |
| cached input tokens | 0 |
| cache write tokens | 388361 |
| output tokens | 18627 |
| reasoning tokens | 6209 |
| total tokens | 407036 |
| cost USD | 0.05786343 |
| cost_complete | True |
| providers | openai |
| models | gpt-6-luna |

- Cumulative ledger (`judge_calls.jsonl`): 16 billed calls, 407036 tokens, cost USD 0.05786343 (cost_complete=True).
- Budget guard: live cost USD 0.05786343 of cap 0.5; stopped=False; executed 132 keys, unexecuted 0.

**Failures:** 0.

##### Triplet evaluation (SOURCE vs positive / SOURCE vs negative)

| metric | value |
|---|---|
| triplets | 60 |
| judged | 60 |
| failed | 0 |
| positive wins | 33 |
| ties | 6 |
| positive worse (negative wins) | 21 |
| positive win rate % | 55.0 |
| tie % | 10.0 |
| positive worse % | 35.0 |
| mean positive penalty | 31.6167 |
| median positive penalty | 25.0 |
| mean negative penalty | 42.535 |
| median negative penalty | 30.0 |
| mean margin (negative − positive) | 10.9183 |
| median margin | 4.5 |
| mean positive errors | 5.8167 |
| mean negative errors | 7.75 |
| positive flagged % (clean FPR) | 100.0 |
| negative flagged rate % | 100.0 |

###### By source role

| source_role | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anchor | 9 | 9 | 7 | 77.78 | 0 | 2 | 29.33 | 47.44 | 18.11 | 7.00 | 7.11 | 10.56 | 100.00 | 100.00 |
| better | 24 | 24 | 16 | 66.67 | 1 | 7 | 25.50 | 46.34 | 20.84 | 5.50 | 4.50 | 8.04 | 100.00 | 100.00 |
| human | 27 | 27 | 10 | 37.04 | 5 | 12 | 37.81 | 37.52 | -0.30 | 0.00 | 6.56 | 6.56 | 100.00 | 100.00 |

###### By positive tier

| positive_tier | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better | 34 | 34 | 18 | 52.94 | 4 | 12 | 34.03 | 41.18 | 7.15 | 4.00 | 6.38 | 7.41 | 100.00 | 100.00 |
| human | 26 | 26 | 15 | 57.69 | 2 | 9 | 28.46 | 44.31 | 15.85 | 8.00 | 5.08 | 8.19 | 100.00 | 100.00 |

###### By source role × positive tier

| source_role | positive_tier | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anchor | better | 5 | 5 | 4 | 80.00 | 0 | 1 | 26.40 | 49.40 | 23.00 | 7.00 | 7.20 | 11.80 | 100.00 | 100.00 |
| anchor | human | 4 | 4 | 3 | 75.00 | 0 | 1 | 33.00 | 45.00 | 12.00 | 14.50 | 7.00 | 9.00 | 100.00 | 100.00 |
| better | better | 13 | 13 | 10 | 76.92 | 1 | 2 | 21.15 | 44.31 | 23.15 | 5.00 | 3.92 | 7.38 | 100.00 | 100.00 |
| better | human | 11 | 11 | 6 | 54.55 | 0 | 5 | 30.64 | 48.74 | 18.10 | 6.00 | 5.18 | 8.82 | 100.00 | 100.00 |
| human | better | 16 | 16 | 4 | 25.00 | 3 | 9 | 46.88 | 36.06 | -10.81 | -3.50 | 8.12 | 6.06 | 100.00 | 100.00 |
| human | human | 11 | 11 | 6 | 54.55 | 2 | 3 | 24.64 | 39.64 | 15.00 | 10.00 | 4.27 | 7.27 | 100.00 | 100.00 |

###### By direction

| direction | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en->non_en | 9 | 9 | 7 | 77.78 | 0 | 2 | 29.33 | 47.44 | 18.11 | 7.00 | 7.11 | 10.56 | 100.00 | 100.00 |
| non_en->en | 4 | 4 | 3 | 75.00 | 0 | 1 | 27.75 | 73.75 | 46.00 | 59.50 | 5.75 | 14.75 | 100.00 | 100.00 |
| non_en->non_en | 47 | 47 | 23 | 48.94 | 6 | 18 | 32.38 | 38.94 | 6.56 | 0.00 | 5.57 | 6.62 | 100.00 | 100.00 |

###### By positive tier × direction

| positive_tier | direction | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better | en->non_en | 5 | 5 | 4 | 80.00 | 0 | 1 | 26.40 | 49.40 | 23.00 | 7.00 | 7.20 | 11.80 | 100.00 | 100.00 |
| better | non_en->non_en | 29 | 29 | 14 | 48.28 | 4 | 11 | 35.34 | 39.76 | 4.41 | 0.00 | 6.24 | 6.66 | 100.00 | 100.00 |
| human | en->non_en | 4 | 4 | 3 | 75.00 | 0 | 1 | 33.00 | 45.00 | 12.00 | 14.50 | 7.00 | 9.00 | 100.00 | 100.00 |
| human | non_en->en | 4 | 4 | 3 | 75.00 | 0 | 1 | 27.75 | 73.75 | 46.00 | 59.50 | 5.75 | 14.75 | 100.00 | 100.00 |
| human | non_en->non_en | 18 | 18 | 9 | 50.00 | 2 | 7 | 27.61 | 37.62 | 10.01 | 3.00 | 4.50 | 6.56 | 100.00 | 100.00 |

###### By negative group (HF subset)

| negative_group | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| negative_llm | 6 | 6 | 3 | 50.00 | 1 | 2 | 21.00 | 18.83 | -2.17 | 2.00 | 4.33 | 3.50 | 100.00 | 100.00 |
| negative_rtt | 12 | 12 | 8 | 66.67 | 2 | 2 | 32.08 | 62.17 | 30.08 | 13.00 | 6.08 | 11.83 | 100.00 | 100.00 |
| negative_rule_based | 42 | 42 | 22 | 52.38 | 3 | 17 | 33.00 | 40.31 | 7.31 | 4.50 | 5.95 | 7.19 | 100.00 | 100.00 |

###### By negative op

| negative_op | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| char_typo+num_swap | 1 | 1 | 1 | 100.00 | 0 | 0 | 36.00 | 60.00 | 24.00 | 24.00 | 8.00 | 12.00 | 100.00 | 100.00 |
| char_typo+punct_delete+num_swap | 1 | 1 | 0 | 0.00 | 0 | 1 | 25.00 | 22.00 | -3.00 | -3.00 | 5.00 | 6.00 | 100.00 | 100.00 |
| char_typo+word_drop+span_repeat | 1 | 1 | 0 | 0.00 | 0 | 1 | 25.00 | 21.00 | -4.00 | -4.00 | 1.00 | 5.00 | 100.00 | 100.00 |
| llm_conjunction_substitution | 2 | 2 | 1 | 50.00 | 1 | 0 | 23.00 | 25.50 | 2.50 | 2.50 | 3.00 | 3.50 | 100.00 | 100.00 |
| llm_hypernym+llm_unit_substitution | 1 | 1 | 1 | 100.00 | 0 | 0 | 6.00 | 10.00 | 4.00 | 4.00 | 2.00 | 2.00 | 100.00 | 100.00 |
| llm_mask_infill | 1 | 1 | 1 | 100.00 | 0 | 0 | 14.00 | 21.00 | 7.00 | 7.00 | 6.00 | 5.00 | 100.00 | 100.00 |
| llm_plausible_insert | 1 | 1 | 0 | 0.00 | 0 | 1 | 35.00 | 11.00 | -24.00 | -24.00 | 7.00 | 3.00 | 100.00 | 100.00 |
| llm_pos_shift+llm_lexical_consistency | 1 | 1 | 0 | 0.00 | 0 | 1 | 25.00 | 20.00 | -5.00 | -5.00 | 5.00 | 4.00 | 100.00 | 100.00 |
| ne_swap | 3 | 3 | 3 | 100.00 | 0 | 0 | 23.00 | 55.33 | 32.33 | 24.00 | 5.67 | 11.33 | 100.00 | 100.00 |
| num_swap+parenthetical_delete | 1 | 1 | 0 | 0.00 | 1 | 0 | 25.00 | 25.00 | 0.00 | 0.00 | 1.00 | 1.00 | 100.00 | 100.00 |
| num_swap+unrelated_insert | 1 | 1 | 0 | 0.00 | 0 | 1 | 50.00 | 25.00 | -25.00 | -25.00 | 6.00 | 5.00 | 100.00 | 100.00 |
| parenthetical_delete+unrelated_insert | 1 | 1 | 1 | 100.00 | 0 | 0 | 20.00 | 35.00 | 15.00 | 15.00 | 4.00 | 3.00 | 100.00 | 100.00 |
| punct_add | 2 | 2 | 0 | 0.00 | 1 | 1 | 27.50 | 20.00 | -7.50 | -7.50 | 3.50 | 2.00 | 100.00 | 100.00 |
| punct_delete | 2 | 2 | 1 | 50.00 | 0 | 1 | 32.50 | 32.50 | 0.00 | 0.00 | 4.50 | 6.50 | 100.00 | 100.00 |
| punct_delete+num_swap | 1 | 1 | 1 | 100.00 | 0 | 0 | 14.00 | 32.00 | 18.00 | 18.00 | 6.00 | 8.00 | 100.00 | 100.00 |
| punct_delete+num_swap+ne_swap+unrelated_insert | 1 | 1 | 0 | 0.00 | 0 | 1 | 35.00 | 25.00 | -10.00 | -10.00 | 7.00 | 5.00 | 100.00 | 100.00 |
| punct_delete+punct_add+sentence_delete+parenthetical_delete | 1 | 1 | 1 | 100.00 | 0 | 0 | 15.00 | 30.00 | 15.00 | 15.00 | 3.00 | 6.00 | 100.00 | 100.00 |
| punct_delete+sentence_delete+num_swap | 1 | 1 | 0 | 0.00 | 0 | 1 | 30.00 | 25.00 | -5.00 | -5.00 | 6.00 | 5.00 | 100.00 | 100.00 |
| punct_delete+sentence_duplicate | 1 | 1 | 1 | 100.00 | 0 | 0 | 21.00 | 27.00 | 6.00 | 6.00 | 5.00 | 7.00 | 100.00 | 100.00 |
| rtt_en | 3 | 3 | 2 | 66.67 | 1 | 0 | 25.00 | 33.67 | 8.67 | 10.00 | 5.00 | 5.67 | 100.00 | 100.00 |
| rtt_fr | 7 | 7 | 4 | 57.14 | 1 | 2 | 38.57 | 53.57 | 15.00 | 4.00 | 7.71 | 11.29 | 100.00 | 100.00 |
| rtt_ja | 1 | 1 | 1 | 100.00 | 0 | 0 | 25.00 | 60.00 | 35.00 | 35.00 | 1.00 | 4.00 | 100.00 | 100.00 |
| rtt_zh | 1 | 1 | 1 | 100.00 | 0 | 0 | 15.00 | 210.00 | 195.00 | 195.00 | 3.00 | 42.00 | 100.00 | 100.00 |
| sentence_delete | 1 | 1 | 0 | 0.00 | 0 | 1 | 50.00 | 25.00 | -25.00 | -25.00 | 2.00 | 1.00 | 100.00 | 100.00 |
| sentence_delete+case_error | 1 | 1 | 0 | 0.00 | 0 | 1 | 60.00 | 35.00 | -25.00 | -25.00 | 12.00 | 7.00 | 100.00 | 100.00 |
| sentence_delete+num_swap | 1 | 1 | 1 | 100.00 | 0 | 0 | 20.00 | 25.00 | 5.00 | 5.00 | 4.00 | 1.00 | 100.00 | 100.00 |
| sentence_duplicate | 1 | 1 | 1 | 100.00 | 0 | 0 | 25.00 | 46.00 | 21.00 | 21.00 | 5.00 | 10.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+case_error | 1 | 1 | 1 | 100.00 | 0 | 0 | 30.00 | 45.00 | 15.00 | 15.00 | 6.00 | 9.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+ne_swap | 1 | 1 | 0 | 0.00 | 0 | 1 | 20.00 | 11.00 | -9.00 | -9.00 | 4.00 | 3.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+ne_swap+unrelated_insert | 1 | 1 | 1 | 100.00 | 0 | 0 | 25.00 | 115.00 | 90.00 | 90.00 | 5.00 | 23.00 | 100.00 | 100.00 |
| sentence_duplicate+sentence_truncate | 1 | 1 | 0 | 0.00 | 0 | 1 | 125.00 | 55.00 | -70.00 | -70.00 | 25.00 | 11.00 | 100.00 | 100.00 |
| sentence_truncate+case_error+parenthetical_delete | 1 | 1 | 0 | 0.00 | 0 | 1 | 45.00 | 15.00 | -30.00 | -30.00 | 9.00 | 3.00 | 100.00 | 100.00 |
| span_repeat | 1 | 1 | 1 | 100.00 | 0 | 0 | 20.00 | 50.00 | 30.00 | 30.00 | 4.00 | 2.00 | 100.00 | 100.00 |
| span_repeat+parenthetical_delete+unrelated_insert | 1 | 1 | 1 | 100.00 | 0 | 0 | 15.00 | 22.00 | 7.00 | 7.00 | 3.00 | 6.00 | 100.00 | 100.00 |
| unrelated_insert | 4 | 4 | 2 | 50.00 | 0 | 2 | 57.75 | 99.00 | 41.25 | 13.00 | 11.75 | 16.00 | 100.00 | 100.00 |
| word_drop | 1 | 1 | 0 | 0.00 | 1 | 0 | 20.00 | 20.00 | 0.00 | 0.00 | 4.00 | 4.00 | 100.00 | 100.00 |
| word_drop+case_error | 1 | 1 | 1 | 100.00 | 0 | 0 | 20.00 | 31.00 | 11.00 | 11.00 | 4.00 | 7.00 | 100.00 | 100.00 |
| word_drop+span_repeat+parenthetical_delete | 1 | 1 | 1 | 100.00 | 0 | 0 | 10.00 | 36.00 | 26.00 | 26.00 | 2.00 | 8.00 | 100.00 | 100.00 |
| word_swap | 4 | 4 | 3 | 75.00 | 0 | 1 | 30.00 | 32.50 | 2.50 | 7.50 | 4.00 | 4.50 | 100.00 | 100.00 |
| word_swap+punct_add+sentence_delete+span_repeat | 1 | 1 | 0 | 0.00 | 0 | 1 | 20.00 | 13.10 | -6.90 | -6.90 | 4.00 | 6.00 | 100.00 | 100.00 |
| word_swap+sentence_delete+span_repeat | 1 | 1 | 0 | 0.00 | 0 | 1 | 45.00 | 25.00 | -20.00 | -20.00 | 9.00 | 5.00 | 100.00 | 100.00 |

###### By negative complexity (single vs multi)

| negative_complexity | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| multi | 25 | 25 | 12 | 48.00 | 1 | 12 | 30.48 | 31.40 | 0.92 | 0.00 | 5.84 | 6.32 | 100.00 | 100.00 |
| rtt | 12 | 12 | 8 | 66.67 | 2 | 2 | 32.08 | 62.17 | 30.08 | 13.00 | 6.08 | 11.83 | 100.00 | 100.00 |
| single | 23 | 23 | 13 | 56.52 | 3 | 7 | 32.61 | 44.39 | 11.78 | 5.00 | 5.65 | 7.17 | 100.00 | 100.00 |

###### RTT triplets by RTT type / hops / pivot (pending audit; not gold)

| rtt_type | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| multi_hop | 6 | 6 | 5 | 83.33 | 1 | 0 | 23.33 | 87.67 | 64.33 | 42.50 | 3.33 | 15.67 | 100.00 | 100.00 |
| single_round | 6 | 6 | 3 | 50.00 | 1 | 2 | 40.83 | 36.67 | -4.17 | 2.00 | 8.83 | 8.00 | 100.00 | 100.00 |

| rtt_hops | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 6 | 6 | 3 | 50.00 | 1 | 2 | 40.83 | 36.67 | -4.17 | 2.00 | 8.83 | 8.00 | 100.00 | 100.00 |
| 2 | 2 | 2 | 1 | 50.00 | 1 | 0 | 35.00 | 83.00 | 48.00 | 48.00 | 5.00 | 17.00 | 100.00 | 100.00 |
| 3 | 3 | 3 | 3 | 100.00 | 0 | 0 | 15.00 | 100.00 | 85.00 | 50.00 | 3.00 | 18.67 | 100.00 | 100.00 |
| 4 | 1 | 1 | 1 | 100.00 | 0 | 0 | 25.00 | 60.00 | 35.00 | 35.00 | 1.00 | 4.00 | 100.00 | 100.00 |

| rtt_pivot | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 3 | 3 | 2 | 66.67 | 1 | 0 | 25.00 | 33.67 | 8.67 | 10.00 | 5.00 | 5.67 | 100.00 | 100.00 |
| fr | 7 | 7 | 4 | 57.14 | 1 | 2 | 38.57 | 53.57 | 15.00 | 4.00 | 7.71 | 11.29 | 100.00 | 100.00 |
| ja | 1 | 1 | 1 | 100.00 | 0 | 0 | 25.00 | 60.00 | 35.00 | 35.00 | 1.00 | 4.00 | 100.00 | 100.00 |
| zh | 1 | 1 | 1 | 100.00 | 0 | 0 | 15.00 | 210.00 | 195.00 | 195.00 | 3.00 | 42.00 | 100.00 | 100.00 |


###### By negative error count (injected errors)

Typed negative error-count breakdown (pending-audit RTT negatives have no typed injected-error count and are excluded here; see the negative-group and negative-complexity tables).

| negative_injected_error_count | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 23 | 23 | 13 | 56.52 | 3 | 7 | 32.61 | 44.39 | 11.78 | 5.00 | 5.65 | 7.17 | 100.00 | 100.00 |
| 2 | 12 | 12 | 7 | 58.33 | 1 | 4 | 35.17 | 31.67 | -3.50 | 4.50 | 6.83 | 5.67 | 100.00 | 100.00 |
| 3 | 9 | 9 | 3 | 33.33 | 0 | 6 | 27.22 | 24.67 | -2.56 | -4.00 | 5.00 | 5.56 | 100.00 | 100.00 |
| 4 | 4 | 4 | 2 | 50.00 | 0 | 2 | 23.75 | 45.77 | 22.02 | 4.05 | 4.75 | 10.00 | 100.00 | 100.00 |

###### By source language

| source_lang | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| de | 10 | 10 | 4 | 40.00 | 0 | 6 | 32.20 | 30.80 | -1.40 | -15.00 | 5.80 | 5.60 | 100.00 | 100.00 |
| en | 9 | 9 | 7 | 77.78 | 0 | 2 | 29.33 | 47.44 | 18.11 | 7.00 | 7.11 | 10.56 | 100.00 | 100.00 |
| es | 2 | 2 | 1 | 50.00 | 0 | 1 | 32.50 | 23.00 | -9.50 | -9.50 | 6.50 | 5.00 | 100.00 | 100.00 |
| fr | 9 | 9 | 3 | 33.33 | 4 | 2 | 29.11 | 46.78 | 17.67 | 0.00 | 2.44 | 6.33 | 100.00 | 100.00 |
| ja | 9 | 9 | 7 | 77.78 | 1 | 1 | 19.56 | 41.78 | 22.22 | 15.00 | 3.11 | 5.78 | 100.00 | 100.00 |
| pt | 9 | 9 | 5 | 55.56 | 0 | 4 | 53.11 | 58.11 | 5.00 | 4.00 | 10.89 | 11.89 | 100.00 | 100.00 |
| ru | 3 | 3 | 2 | 66.67 | 0 | 1 | 23.33 | 29.70 | 6.37 | 10.00 | 4.67 | 7.33 | 100.00 | 100.00 |
| zh | 9 | 9 | 4 | 44.44 | 1 | 4 | 28.89 | 40.22 | 11.33 | 0.00 | 5.78 | 7.33 | 100.00 | 100.00 |

###### By target language

| target_lang | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| de | 7 | 7 | 1 | 14.29 | 4 | 2 | 31.43 | 25.86 | -5.57 | 0.00 | 1.71 | 1.86 | 100.00 | 100.00 |
| en | 4 | 4 | 3 | 75.00 | 0 | 1 | 27.75 | 73.75 | 46.00 | 59.50 | 5.75 | 14.75 | 100.00 | 100.00 |
| es | 6 | 6 | 2 | 33.33 | 0 | 4 | 72.67 | 73.85 | 1.18 | -28.45 | 14.67 | 14.00 | 100.00 | 100.00 |
| fr | 6 | 6 | 4 | 66.67 | 0 | 2 | 20.83 | 57.33 | 36.50 | 16.50 | 4.17 | 10.67 | 100.00 | 100.00 |
| ja | 8 | 8 | 4 | 50.00 | 1 | 3 | 24.75 | 27.62 | 2.88 | 2.00 | 5.25 | 6.12 | 100.00 | 100.00 |
| pt | 6 | 6 | 4 | 66.67 | 0 | 2 | 23.00 | 28.67 | 5.67 | 4.50 | 5.00 | 6.00 | 100.00 | 100.00 |
| ru | 12 | 12 | 9 | 75.00 | 1 | 2 | 21.00 | 30.17 | 9.17 | 6.00 | 4.33 | 4.50 | 100.00 | 100.00 |
| zh | 11 | 11 | 6 | 54.55 | 0 | 5 | 37.91 | 48.55 | 10.64 | 10.00 | 7.00 | 9.64 | 100.00 | 100.00 |

###### By anchor

| anchor_id | n | judged | pos_wins | pos_win% | ties | pos_worse | mean_pos_pen | mean_neg_pen | mean_margin | median_margin | mean_pos_err | mean_neg_err | pos_flagged% | neg_detect% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en:marginal-cost | 10 | 10 | 4 | 40.00 | 0 | 6 | 29.10 | 38.11 | 9.01 | -7.95 | 5.10 | 6.60 | 100.00 | 100.00 |
| en:mount-everest | 10 | 10 | 8 | 80.00 | 0 | 2 | 19.80 | 65.90 | 46.10 | 17.50 | 4.20 | 13.10 | 100.00 | 100.00 |
| en:poetry | 22 | 22 | 10 | 45.45 | 6 | 6 | 29.41 | 37.64 | 8.23 | 0.00 | 4.14 | 5.64 | 100.00 | 100.00 |
| en:timothy-snyder | 10 | 10 | 8 | 80.00 | 0 | 2 | 20.60 | 25.80 | 5.20 | 5.00 | 5.40 | 6.20 | 100.00 | 100.00 |
| en:vaccine | 8 | 8 | 3 | 37.50 | 0 | 5 | 69.38 | 53.25 | -16.12 | -27.50 | 13.88 | 10.25 | 100.00 | 100.00 |

##### Source-role comparison: human translation vs BETTER as non-English source

Matched triplet combos share anchor, ordered pair (s→t), positive tier and negative record; only the SOURCE text differs (human translation vs BETTER translation of the same source article). margin = negative penalty − positive penalty; diff = better-source margin − human-source margin (positive = BETTER source gives a larger margin).

| scope | n_pairs | human_src_win% | better_src_win% | both_win | human_only_win | better_only_win | neither_win | mean_margin_human_src | mean_margin_better_src | mean_diff_better-human | median_diff_better-human | better_margin_higher | human_margin_higher | equal_margin |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall | – | – | 0 | 0 | 0 | 0 | – | – | – | – | 0 | 0 | 0 |

- Excluded `anchor` rows (English source): 9 · unmatched human-only groups: 27 · better-only groups: 24 · unjudged matched groups: 0.

##### Direct human vs BETTER translation quality (SOURCE = English anchor)

delta = BETTER penalty − human penalty (negative = BETTER judged better; 0 = tie; positive = human judged better).

| n | judged | mean_human_pen | med_human_pen | mean_better_pen | med_better_pen | mean_delta_b-h | med_delta_b-h | better_wins | ties | better_losses | better_win% | mean_h_err | mean_b_err | human_flagged% | better_flagged% | identical_text |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 20 | 33.60 | 30.50 | 30.41 | 28.00 | -3.19 | 0.00 | 9 | 3 | 8 | 45.00 | 6.80 | 6.05 | 100.00 | 100.00 | 3 |

###### By language

| lang | n | judged | mean_human_pen | med_human_pen | mean_better_pen | med_better_pen | mean_delta_b-h | med_delta_b-h | better_wins | ties | better_losses | better_win% | mean_h_err | mean_b_err | human_flagged% | better_flagged% | identical_text |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fr | 3 | 3 | 23.67 | 16.00 | 24.00 | 25.00 | 0.33 | 1.00 | 1 | 0 | 2 | 33.33 | 5.00 | 4.00 | 100.00 | 100.00 | 0 |
| de | 3 | 3 | 13.67 | 15.00 | 22.00 | 25.00 | 8.33 | 0.00 | 0 | 2 | 1 | 0.00 | 3.00 | 4.67 | 100.00 | 100.00 | 2 |
| pt | 3 | 3 | 55.33 | 26.00 | 29.03 | 31.10 | -26.30 | -14.00 | 2 | 0 | 1 | 66.67 | 11.33 | 6.67 | 100.00 | 100.00 | 0 |
| zh | 3 | 3 | 37.33 | 36.00 | 28.33 | 20.00 | -9.00 | -11.00 | 2 | 0 | 1 | 66.67 | 8.00 | 5.67 | 100.00 | 100.00 | 0 |
| es | 3 | 3 | 30.67 | 32.00 | 37.33 | 32.00 | 6.67 | 0.00 | 1 | 1 | 1 | 33.33 | 6.67 | 8.00 | 100.00 | 100.00 | 1 |
| ru | 3 | 3 | 41.67 | 35.00 | 36.67 | 30.00 | -5.00 | -5.00 | 2 | 0 | 1 | 66.67 | 7.00 | 6.00 | 100.00 | 100.00 | 0 |
| ja | 2 | 2 | 32.50 | 32.50 | 38.00 | 38.00 | 5.50 | 5.50 | 1 | 0 | 1 | 50.00 | 6.50 | 8.00 | 100.00 | 100.00 | 0 |

###### By anchor

| anchor_id | n | judged | mean_human_pen | med_human_pen | mean_better_pen | med_better_pen | mean_delta_b-h | med_delta_b-h | better_wins | ties | better_losses | better_win% | mean_h_err | mean_b_err | human_flagged% | better_flagged% | identical_text |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en:marginal-cost | 4 | 4 | 24.25 | 25.50 | 26.52 | 27.50 | 2.27 | 2.55 | 1 | 1 | 2 | 25.00 | 5.25 | 4.75 | 100.00 | 100.00 | 1 |
| en:timothy-snyder | 1 | 1 | 20.00 | 20.00 | 6.00 | 6.00 | -14.00 | -14.00 | 1 | 0 | 0 | 100.00 | 4.00 | 2.00 | 100.00 | 100.00 | 0 |
| en:mount-everest | 4 | 4 | 20.25 | 17.50 | 32.75 | 28.00 | 12.50 | 17.50 | 1 | 0 | 3 | 25.00 | 4.25 | 6.75 | 100.00 | 100.00 | 0 |
| en:poetry | 5 | 5 | 30.80 | 35.00 | 35.80 | 32.00 | 5.00 | 1.00 | 1 | 1 | 3 | 20.00 | 6.00 | 7.00 | 100.00 | 100.00 | 1 |
| en:vaccine | 6 | 6 | 53.33 | 42.50 | 31.00 | 25.00 | -22.33 | -17.50 | 5 | 1 | 0 | 83.33 | 10.67 | 6.33 | 100.00 | 100.00 | 1 |

##### Judge vs construction gold on perturbed negatives

- Pending-audit LLM negatives (`llm_generated_pending_audit`) and RTT negatives (`rtt_generated_pending_audit`) are never gold_by_construction and are excluded from construction-gold agreement: 18 triplets (18 judged; by negative group {"negative_llm": 6, "negative_rtt": 12}).

| n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 42 | 100.00 | 0.05 | 11.41 | 40.31 | 28.90 | 7.19 | 59.52 | 92.86 |

###### By negative op

| negative_op | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| char_typo+num_swap | 1 | 1 | 100.00 | – | 6.00 | 60.00 | 54.00 | 12.00 | 100.00 | 100.00 |
| char_typo+punct_delete+num_swap | 1 | 1 | 100.00 | – | 6.10 | 22.00 | 15.90 | 6.00 | 100.00 | 100.00 |
| char_typo+word_drop+span_repeat | 1 | 1 | 100.00 | – | 11.00 | 21.00 | 10.00 | 5.00 | 100.00 | 100.00 |
| ne_swap | 3 | 3 | 100.00 | – | 5.00 | 55.33 | 50.33 | 11.33 | 100.00 | 100.00 |
| num_swap+parenthetical_delete | 1 | 1 | 100.00 | – | 10.00 | 25.00 | 15.00 | 1.00 | 0.00 | 100.00 |
| num_swap+unrelated_insert | 1 | 1 | 100.00 | – | 30.00 | 25.00 | -5.00 | 5.00 | 0.00 | 100.00 |
| parenthetical_delete+unrelated_insert | 1 | 1 | 100.00 | – | 30.00 | 35.00 | 5.00 | 3.00 | 100.00 | 100.00 |
| punct_add | 2 | 2 | 100.00 | – | 0.10 | 20.00 | 19.90 | 2.00 | 0.00 | 50.00 |
| punct_delete | 2 | 2 | 100.00 | – | 0.10 | 32.50 | 32.40 | 6.50 | 0.00 | 100.00 |
| punct_delete+num_swap | 1 | 1 | 100.00 | – | 5.10 | 32.00 | 26.90 | 8.00 | 100.00 | 100.00 |
| punct_delete+num_swap+ne_swap+unrelated_insert | 1 | 1 | 100.00 | – | 35.10 | 25.00 | -10.10 | 5.00 | 0.00 | 100.00 |
| punct_delete+punct_add+sentence_delete+parenthetical_delete | 1 | 1 | 100.00 | – | 10.20 | 30.00 | 19.80 | 6.00 | 100.00 | 100.00 |
| punct_delete+sentence_delete+num_swap | 1 | 1 | 100.00 | – | 10.10 | 25.00 | 14.90 | 5.00 | 100.00 | 100.00 |
| punct_delete+sentence_duplicate | 1 | 1 | 100.00 | – | 5.10 | 27.00 | 21.90 | 7.00 | 100.00 | 100.00 |
| sentence_delete | 1 | 1 | 100.00 | – | 5.00 | 25.00 | 20.00 | 1.00 | 0.00 | 100.00 |
| sentence_delete+case_error | 1 | 1 | 100.00 | – | 6.00 | 35.00 | 29.00 | 7.00 | 100.00 | 100.00 |
| sentence_delete+num_swap | 1 | 1 | 100.00 | – | 10.00 | 25.00 | 15.00 | 1.00 | 0.00 | 100.00 |
| sentence_duplicate | 1 | 1 | 100.00 | – | 5.00 | 46.00 | 41.00 | 10.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+case_error | 1 | 1 | 100.00 | – | 11.00 | 45.00 | 34.00 | 9.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+ne_swap | 1 | 1 | 100.00 | – | 15.00 | 11.00 | -4.00 | 3.00 | 100.00 | 100.00 |
| sentence_duplicate+num_swap+ne_swap+unrelated_insert | 1 | 1 | 100.00 | – | 40.00 | 115.00 | 75.00 | 23.00 | 0.00 | 100.00 |
| sentence_duplicate+sentence_truncate | 1 | 1 | 100.00 | – | 10.00 | 55.00 | 45.00 | 11.00 | 100.00 | 100.00 |
| sentence_truncate+case_error+parenthetical_delete | 1 | 1 | 100.00 | – | 11.00 | 15.00 | 4.00 | 3.00 | 100.00 | 100.00 |
| span_repeat | 1 | 1 | 100.00 | – | 5.00 | 50.00 | 45.00 | 2.00 | 0.00 | 100.00 |
| span_repeat+parenthetical_delete+unrelated_insert | 1 | 1 | 100.00 | – | 35.00 | 22.00 | -13.00 | 6.00 | 0.00 | 100.00 |
| unrelated_insert | 4 | 4 | 100.00 | – | 25.00 | 99.00 | 74.00 | 16.00 | 75.00 | 100.00 |
| word_drop | 1 | 1 | 100.00 | – | 5.00 | 20.00 | 15.00 | 4.00 | 100.00 | 100.00 |
| word_drop+case_error | 1 | 1 | 100.00 | – | 6.00 | 31.00 | 25.00 | 7.00 | 100.00 | 100.00 |
| word_drop+span_repeat+parenthetical_delete | 1 | 1 | 100.00 | – | 15.00 | 36.00 | 21.00 | 8.00 | 100.00 | 100.00 |
| word_swap | 4 | 4 | 100.00 | – | 1.00 | 32.50 | 31.50 | 4.50 | 0.00 | 50.00 |
| word_swap+punct_add+sentence_delete+span_repeat | 1 | 1 | 100.00 | – | 11.10 | 13.10 | 2.00 | 6.00 | 100.00 | 100.00 |
| word_swap+sentence_delete+span_repeat | 1 | 1 | 100.00 | – | 11.00 | 25.00 | 14.00 | 5.00 | 100.00 | 100.00 |

###### By negative complexity

| negative_complexity | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| multi | 23 | 23 | 100.00 | -0.19 | 14.77 | 32.83 | 18.06 | 6.61 | 73.91 | 100.00 |
| single | 19 | 19 | 100.00 | 0.56 | 7.34 | 49.37 | 42.03 | 7.89 | 42.11 | 84.21 |

###### By negative error count

| negative_injected_error_count | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 19 | 19 | 100.00 | 0.56 | 7.34 | 49.37 | 42.03 | 7.89 | 42.11 | 84.21 |
| 2 | 10 | 10 | 100.00 | -0.21 | 11.82 | 35.00 | 23.18 | 6.20 | 70.00 | 100.00 |
| 3 | 9 | 9 | 100.00 | -0.13 | 13.91 | 24.67 | 10.76 | 5.56 | 88.89 | 100.00 |
| 4 | 4 | 4 | 100.00 | 0.40 | 24.10 | 45.77 | 21.68 | 10.00 | 50.00 | 100.00 |

###### By target language

| target_lang | n_gold | judge_flagged | detect% | spearman_pen | mean_gold_pen | mean_judge_pen | mean_delta_j-g | mean_judge_errs | sev_exact% | sev_within1% |
|---|---|---|---|---|---|---|---|---|---|---|
| de | 5 | 5 | 100.00 | 0.35 | 4.42 | 26.20 | 21.78 | 2.20 | 20.00 | 60.00 |
| en | 3 | 3 | 100.00 | 0.50 | 17.00 | 78.33 | 61.33 | 15.67 | 66.67 | 100.00 |
| es | 5 | 5 | 100.00 | 0.56 | 16.26 | 77.62 | 61.36 | 14.60 | 100.00 | 100.00 |
| fr | 5 | 5 | 100.00 | -0.36 | 16.20 | 26.80 | 10.60 | 4.40 | 60.00 | 100.00 |
| ja | 6 | 6 | 100.00 | 0.49 | 5.38 | 29.33 | 23.95 | 6.67 | 83.33 | 100.00 |
| pt | 2 | 2 | 100.00 | -1.00 | 5.55 | 30.00 | 24.45 | 6.00 | 50.00 | 100.00 |
| ru | 8 | 8 | 100.00 | -0.31 | 9.15 | 29.12 | 19.98 | 4.62 | 62.50 | 87.50 |
| zh | 8 | 8 | 100.00 | -0.29 | 15.90 | 42.00 | 26.10 | 7.50 | 37.50 | 100.00 |

###### Positive clean FPR by positive tier

| positive_tier | n | flagged | flagged% | mean_penalty | mean_errors |
|---|---|---|---|---|---|
| better | 34 | 34 | 100.00 | 34.03 | 6.38 |
| human | 26 | 26 | 100.00 | 28.46 | 5.08 |

##### Limitations

- Single judge pass per judge input (no repeated sampling / aggregation); temperature is fixed by reasoning_effort.
- The judge model (gpt-6-luna) is the same model family that generated the BETTER translations: self-preference and self-consistency bias are possible.
- Whole-document judging on very long articles (up to ~184k chars per prompt): localized errors in long texts can be under-detected; no segment alignment or sentence-level FSP loop.
- Human translations are current Wikipedia article revisions (plain-text extracts), not CX raw-MT pairs, and are assumed clean seeds ('clean_seed_assumed'); the MQM judge nevertheless finds real errors in them.
- No human audit of judge errors or of BETTER rows; construction-gold negatives are deterministic per-error-count perturbations (single- and multi-error, n distinct ops with non-overlapping mapped spans), not independent human MQM labels. LLM-perturbed (llm_generated_pending_audit) and round-trip-translation (rtt_generated_pending_audit) negatives are pending-audit, never gold_by_construction, and are excluded from construction-gold agreement; RTT negatives have no typed MQM error count.
- Evaluation may use a seeded stratified subset (evaluation.sample_triplets / sample_direct_pairs) instead of all triplets/direct docs; metrics cover only sampled rows and are not a full-dataset census (total/selected/excluded counts and selected ids are recorded in evaluation_sampling).
- CJK length normalisation counts CJK characters individually via perturb.word_count; penalties are raw additive weighted counts, so length affects per-1k metrics more than raw penalty totals.
- 5 accepted BETTER docs claimed 0 edits (identical text to the human translation): their direct human-vs-BETTER judge inputs collapse to one deduplicated call and are ties by construction.
- Triplet rows are treated as independent samples in aggregate metrics even when they share sources/targets; the paired source_role comparison controls for anchor, language pair, positive tier and negative record.
- Per-row provenance and judge keys refer to the unique deduplicated judge call; usage/cost is counted once per unique call.


## 6. Staging bundle (not uploaded)

`data/exports/hf-triplets-8lang-5docs-v2/` mirrors the v1 layout (git-ignored): dataset root 10 files + `subsets/` 6 files, `README.md` card (YAML configs `positive`, `better`, `negative_rule_based`, `negative_llm`, `negative_rtt`, `triplets`, `documents`, `anchors`, `document_groups`, `judged_pairs`, `rtt_type_rows` and legacy `candidates`), `EVALUATION.md` (copy of this report), `EVALUATION_TABLES.md` (copy of v2 sampled `summary_tables.md`), `evaluation/` sampled artifacts (`judged_pairs.jsonl`, `judged_triplets.jsonl`, `judged_direct_human_vs_better.jsonl`, `summary.json`, `usage.json`, `summary_tables.md`, `judge_calls.jsonl`) and `evaluation/rtt_types/` direct all-RTT-row artifacts (`summary.json`, `summary_tables.md`, `usage.json`, `judge_calls.jsonl`, `results/rtt_rows.jsonl`). `scripts/validate_triplets.py` passes on staging plain and with `.env` secret scan; all dataset/subset/evaluation hashes match sources. **No HF upload was performed** (Supervisor after QC).

## 7. Limitations and caveats

- **LLM judge is not human gold; RTT rows remain pending audit:** all 220 RTT rows / 38 RTT triplets carry `label_status="rtt_generated_pending_audit"`, `errors=[]`, `scores=null` — **never gold_by_construction**. Direct RTT-type breakdowns are a blind single-pass `judge-v1` `gpt-6-luna` proxy (same model family as pipeline tiers), not human MQM; rankings are exploratory only and should not be merged into gold MQM statistics. RTT rows/triplets are excluded from construction-gold agreement; RTT has no typed injected-error count.
- **Argos composite relay via English:** non-English Argos directions in this build are **composite translations through installed English packs** (`a->en` + `en->b`), not direct bilingual models. Model versions record deterministic composite descriptors (e.g. `composite:fr->en@1.9+en->hi@1.1`; 96 composite descriptors among 118 used directions); multi-hop/low-resource paths therefore compound both multi-leg and hidden English relay. This is documented and recorded, but language-pair quality may reflect English pivot effects. `sw` MiniSBD falls back to English sentence splitting (warning observed); no model/package was globally installed (local `data/cache/argos/packages` only).
- **Filters unchanged / honest shortfall:** same Levenshtein 0.01–0.35, word-length 0.6–1.7, prose-like unique sentence, no-op, script sanity and per-base uniqueness filters; no thresholds were loosened. Result: **220/280 rows (shortfall 60)**; most gaps are strict Levenshtein rejections (1551 skips; `en:marginal-cost:ja` generated 0/7, several docs 1–4/7) and `single_round` shortfall 8 / `multi_hop` 30 / `low_resource` 22. 39/40 docs have ≥1 RTT row.
- **Triplet quota fallback:** RTT `base_tier="better"` supplies no RTT rows for human-tier non-English target combos (34 human-tier non-English combos; 32 fallbacks), so `single_filling_rtt_quota=32`; all other fallback counters are 0; all 20 pairs × combos generate 210 triplets with no skipped combos. RTT triplets sampled (12) include no low_resource row; sampled RTT cells are small (multi_hop 6, single_round 6; hops3/4 tiny); direct all-220-row evaluation is the primary comparison.
- **Sampled triplet evaluation is not a census:** 60/210 triplets and 20/35 direct docs only (150 triplets + 15 direct docs excluded); 100% flag rate on clean positives saturates binary metrics; source-role paired comparison has n_pairs=0 in this sample; judge-vs-gold rank agreement on 42 deterministic negatives is weak/near-zero (Spearman 0.0526) with judge penalties 3.53× gold and exact severity 59.52%.
- **LLM/BETTER v2 consistency:** deterministic/BETTER rows and `positive`/`better`/`negative_rule_based` subset hashes are identical to v1; 207/210 LLM rows byte-identical, 3 LLM rows differ from v1 only in cached provenance/verifier flags (texts/labels/errors/scores unchanged); v2 build LLM cost $0.0087064 with 12 live calls (cache-state difference vs v1's 32 live/$0.01650293); `documents.jsonl` differs only in `group_counts.negative_rtt`. All v1 artifacts/config snapshot remain unchanged and valid for historical reference (`research/10-multilingual-triplets.md`).
- **v1 test/regression:** `scripts/validate_triplets.py data/datasets/triplets-8lang-5docs-v1` still passes; v1 export/staging/evaluations were not modified. Direct human-vs-BETTER evaluation scores are byte-identical to v1 (`04ec2158…`).

## 8. Reproduce (offline tests + live build/evaluations + validation/export)

```powershell
uv sync --locked
uv run pytest -q
uv run ruff check synth_mqm/rtt_perturb.py synth_mqm/triplets.py synth_mqm/evaluate_triplets.py synth_mqm/evaluate_rtt_types.py scripts/evaluate_rtt_types.py scripts/validate_triplets.py tests/test_rtt_perturbation.py tests/test_triplets.py

# install local Argos packs into data/cache/argos/packages (14 v1 + en<->hi/sw/bn/id; no global install)
$env:ARGOS_PACKAGES_DIR = (Resolve-Path data\cache\argos\packages).Path
uv run --with argostranslate python -c "from argostranslate import package; want={(x,y) for a in ['hi','sw','bn','id'] for x,y in [('en',a),(a,'en')]}; [package.install_from_path(p.download()) for p in package.get_available_packages() if (p.from_code,p.to_code) in want and (p.from_code,p.to_code) not in {(q.from_code,q.to_code) for q in package.get_installed_packages()}]"

uv run --env-file .env --with argostranslate synth-mqm build-triplets --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6
uv run python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v2
uv run --env-file .env python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v2
uv run python scripts\validate_dataset.py data\datasets\triplets-8lang-5docs-v2
uv run python scripts\export_dataset.py data\datasets\triplets-8lang-5docs-v2

uv run --env-file .env python scripts\evaluate_rtt_types.py --dataset data\datasets\triplets-8lang-5docs-v2 --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 --out-dir data\evaluations\triplets-8lang-5docs-v2-rtt-types --max-cost-usd 0.5
uv run --env-file .env python scripts\evaluate_triplets.py --dataset data\datasets\triplets-8lang-5docs-v2 --config configs\triplets-8lang.json --backend openai --model gpt-6-luna --reasoning-effort low --concurrency 6 --out-dir data\evaluations\triplets-8lang-5docs-v2 --max-cost-usd 0.5
uv run python scripts\export_judged_pairs.py --dataset data\datasets\triplets-8lang-5docs-v2 --evaluation data\evaluations\triplets-8lang-5docs-v2 --out data\exports\hf-triplets-8lang-5docs-v2\evaluation\judged_pairs.jsonl
uv run python scripts\validate_triplets.py data\exports\hf-triplets-8lang-5docs-v2
uv run --env-file .env python scripts\validate_triplets.py data\exports\hf-triplets-8lang-5docs-v2

# v1 regression (unchanged historical artifact)
uv run python scripts\validate_triplets.py data\datasets\triplets-8lang-5docs-v1
```
