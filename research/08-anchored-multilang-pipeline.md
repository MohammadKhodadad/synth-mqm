# Anchored multi-language dataset pipeline (English as anchor)

Date: 2026-12-16/17. Code: `synth_mqm/anchored.py`, CLI `synth-mqm build-anchored`, config `configs/anchored-en.json`, tests `tests/test_anchored.py`. Related: `README.md`, `synth_mqm/reader.py`, `scripts/validate_dataset.py`.

## 1. Why an anchor-based design

The v1 pipeline (`synth-mqm build-dataset`) builds one language pair at a time (`en→is`, `en→cs`, `en→de`, …) and applies the BETTER/DEFAULT/WORSE ladder independently per document. The anchor design makes the **English source article the anchor** (`anchor_id = "en:<slug>"`) and derives everything with respect to it:

* One curated anchor article → rows in the anchor language **and** in every target language that has a Content Translation document of that same source article.
* **English (anchor language):**
  * `anchor_clean` — clean English source article (`label_status: anchor_reference`) — the reference text;
  * `anchor_perturbed` — deterministic MQM perturbations of the English article (gold by construction; same 15-op catalogue; `untranslated_insert` is not applied to English because inserting English into English is not an error);
  * `anchor_doc_stress` — 6 document-level stress variants of the English article;
  * **no BETTER/improvement tier and no LLM-perturbation tier for the anchor language** — "improving English" does not make sense. `llm.improve_anchor_lang=true` is rejected by `load_anchored_config`; in addition the LLM stages skip `lang == anchor_lang` and the validator rejects any `agent_improved`/`llm_perturbed`/`cx_*` row whose `lang` equals the anchor language.
* **Each target language `L`** (with a CX translation of the same source article):
  * `cx_pe` (human post-edited DEFAULT, `clean_seed_assumed`), `cx_mt` (raw CX MT, `unlabeled_proxy_only`, when present);
  * `agent_improved` (BETTER, `agent_claimed_improvement`): LLM minimal-edit improvement of the translation **against the English source** with the `improve-v2` edit-only contract; only target languages;
  * `perturbed` (`gold_by_construction`): deterministic perturbations. For the `anchored_ops` (`num_swap`, `ne_swap`, `sentence_delete`, `sentence_duplicate`, `sentence_truncate`, `untranslated_insert`) an **anchor plan** derived from the English anchor is instantiated in each target language (`anchor_scope: "anchored"`, shared `plan_id`; the English anchor gets the same `plan_id` for all ops except `untranslated_insert`); when a plan cannot be instantiated for a language/op the language-local deterministic op is used (`anchor_scope: "language_local"`, no `plan_id`);
  * `llm_perturbed` (`llm_generated_pending_audit`): LLM language-dependent perturbations via `gpt-6-luna` (sentence selection is language-local; pending audit);
  * `doc_stress` (`gold_by_construction`): 6 document-level stress variants.
* Every row carries `anchor_id`, `anchor_lang`, `lang`, `topic`, `plan_id` (nullable) and `anchor_scope` (`anchor_source` / `anchored` / `anchor_local` / `language_local`), plus the existing `lang_pair`, `source_lang`, `target_lang`, `doc_id`, `source_title/target_title/source_url/target_url`, `doc_stats`, `candidate_kind`, `perturbation`, `annotations` (label_status, errors, scores, notes).

### Anchor plans (shared loci across languages)

`build_anchor_plans(anchor, anchored_ops, seed)` deterministically picks a plan per (anchor, op) from the **English anchor text**:

* `sentence_delete`, `sentence_duplicate`, `sentence_truncate`, `untranslated_insert`: choose an English source sentence and a literal **anchor token** (a number or proper noun, unique in the English text) that occurs in exactly one unique sentence of every target-language document; that token aligns the sentence across languages. For `untranslated_insert` the plan additionally stores an English fragment (3–7 words from the source sentence) which is inserted after the aligned target sentence in every target language; English is skipped (`skipped_anchor_lang`).
* `num_swap`: pick a number token unique in the English text and in every target text; mutate one digit deterministically (same new number in all languages).
* `ne_swap`: pick a capitalized name/entity token unique in the English text and every target text; replace it with the same other entity (chosen deterministically from the English anchor's entity pool) in all languages.
* Plans without a token/locus that aligns across all configured target languages are omitted; affected target-language rows fall back to language-local deterministic ops (recorded in `plans.jsonl` per-language status + row `anchor_scope`).
* `plans.jsonl` (and `manifest.json → anchor_plans`) stores each plan: `plan_id`, `anchor_id`, `op`, `source_sentence`, `token`, `new_token`/`fragment`, `aligned_sentences`, and per-language status (`applied`, `applied_fallback`, `fallback_local:<reason>`, `skipped_anchor_lang`, …).

## 2. Config (`configs/anchored-en.json`)

```json
{
  "name": "anchored-en-cs-de-v1",
  "anchor_lang": "en",
  "languages": ["cs", "de"],
  "seed": 13,
  "acquisition": {"source": "wikipedia_cx", "snapshot": "20261211", "use_pilot_docs": true, "use_processed_docs": true, "fetch_missing": false},
  "anchors": {"mode": "titles", "count": 3, "titles": ["Covaxin", "1983 Soviet nuclear false alarm incident", "Minin and Pozharsky Square"], "topic_overrides": {...}, "min_target_languages": 2, "min_source_words": 200, "min_target_words": 150, "min_target_sections": 3},
  "perturbation": {"deterministic_ops": "all", "anchored_ops": ["num_swap","ne_swap","sentence_delete","sentence_duplicate","sentence_truncate","untranslated_insert"], "llm_ops": ["negation","antonym","tense","hypernym","mask_infill"], "doc_stress_ops": "all"},
  "llm": {"backend": "openai-batch", "model": "gpt-6-luna", "reasoning_effort": "low", "improve_target_langs": true, "improve_anchor_lang": false, "improve_max_output_tokens": 8000, "perturb_max_output_tokens": 1024, "max_semantic_retries": 2, "batch_poll_interval": 10.0, "batch_timeout": 86400.0},
  "output": {"out_dir": null}
}
```

* `anchors.mode`: `titles` (explicit list, with optional `topic_overrides` to avoid metadata lookups), `topics` (one anchor per requested topic via the Wikipedia metadata/topic classifier), or `auto` (distinct primary topics). Threshold filters: min target languages per anchor, min source/target words and sections per language doc.
* `acquisition`: documents are read from `data/processed/cx_en2<lang>_docs.jsonl` (full reconstructed set; preferred) or `data/pilot/en2<lang>/pilot_docs.jsonl`. If a language has no local docs and `fetch_missing` is true (or `--fetch-missing`), the pipeline **fetches from Wikimedia**: `cxpublishedtranslations` metadata + latest (or pinned snapshot) CX text dump from `https://dumps.wikimedia.org/other/contenttranslation/`, reconstructs section-aligned documents and writes `data/processed/cx_en2<lang>_docs.jsonl` (raw downloads cached under `data/raw/cx/<lp>/`). `find_language_docs` raises a helpful error naming `acquisition.fetch_missing` / `run_pilot.py` when missing and fetching is disabled.
* `language availability`: the local CX dumps contain en→is (858 docs), en→cs (10,266), en→de (12,727). Overlap of the same English source article across languages: cs∩de 127 anchors, is∩cs 18, is∩de 16, all three only 1 low-quality article ("Paswan", 2 words in is). The demo config therefore uses `cs` + `de` as target languages; `is` can be included in `languages` when more en→is CX data is available (or use `--fetch-missing` for a new language pair). Topic diversity in the demo comes from explicit titles + `topic_overrides` because the Wikipedia metadata API currently answers HTTP 403 to the pipeline's user agent (the classifier falls back to `Other`/config override without failing).
* CLI overrides: `--backend {openai,openai-batch,replay}`, `--model`, `--reasoning-effort`, `--replay-file`, `--no-llm`, `--llm-ops`, `--seed`, `--num-anchors`, `--titles`, `--fetch-missing`, `--out-dir`, `--data-dir`, token/retry flags, `--batch-resume`.

## 3. Outputs

`anchors.jsonl` (per-anchor metadata: source title/URL/revisions, topic wiki metadata, languages, per-language doc ids/titles/word counts/sections/MT engines), `plans.jsonl` (anchor plans + per-language status), `documents.jsonl` (English anchor doc + target-language docs; `doc_id = "<anchor_id>:<lang>"`, `source_doc_id` = original CX doc id, `is_anchor`, `lang`, `anchor_id`, `topic`, full text/sections/stats), `candidates.jsonl`, `manifest.json` (`dataset_type: "anchored"`, `anchor_lang`, `languages`, `anchors`, `anchor_plans`, counts by kind/status/topic/lang/anchor, files sha256 for documents/candidates/plans, LLM usage/batch provenance, reproduce commands), `usage.json`, `failures.jsonl`, `audit_sheet.csv` (BETTER + LLM rows), `REPORT.md`, `LICENSE-DATA.md`, `reader.html` (anchored header/badges/cards). Finalization is staged + atomic (same `_finalize_staging` helper as `build-dataset`); reader failure aborts the build.

Validator (`scripts/validate_dataset.py`) supports both classic and anchored datasets: in anchored mode it additionally checks `dataset_type`, `anchors.jsonl`/`plans.jsonl` presence, row `anchor_id`/`lang`/`topic` consistency, forbidden tiers for the anchor language (no `agent_improved`/`llm_perturbed`/`cx_*`/`perturbed`/`doc_stress` rows for `lang == anchor_lang`; only `anchor_*` kinds there), `plan_id` references and op agreement, and `anchor_scope=anchored` ⇒ `plan_id` for perturbed rows; it also checks unique `record_id`s, prompt versions, batch provenance, span/weight invariants and the secret scan.

## 4. Demo build (`data/datasets/anchored-en-cs-de-v1`)

Built with the demo config (3 anchors × target languages `cs` + `de`, `llm_ops` = negation/antonym/tense/hypernym/mask_infill). Command: `uv run synth-mqm build-anchored --config configs\anchored-en.json --backend openai --reasoning-effort low` (live `gpt-6-luna`; the config default backend remains `openai-batch`).

**Built dataset:** `data/datasets/anchored-en-cs-de-v1/` (created `2026-12-17T01:36:51Z`), export `data/exports/anchored-en-cs-de-v1.zip` (`sha256 c506daf77d632b07c2b3ea9b5f38ff5a77307a335a9d67beaf14a88307e1ee91`, 606,131 B; export verification OK).

- **Anchors (3):** `en:covaxin` (Medicine & Health, cs+de), `en:1983-soviet-nuclear-false-alarm-incident` (History, cs+de), `en:minin-and-pozharsky-square` (Geography & environment, cs+de). Source revisions/URLs, topics and per-language docs in `anchors.jsonl`/`manifest.json`.
- **Rows: 234.** English anchor (63 rows): `anchor_clean` 3 + `anchor_perturbed` 42 + `anchor_doc_stress` 18 — perturbed English + doc stress, **no improved English**. Target languages (171 rows): `cs` 87, `de` 84 — across 3 anchors each: `cx_pe` 3, `cx_mt` (only 3 of the 6 target docs have raw MT), `agent_improved` 3, `perturbed` 15 ops per doc (90 total; anchored-plan rows vs language-local fallback), `llm_perturbed` 30 total (5 ops × 6 docs, all accepted: negation/antonym/tense/hypernym/mask_infill), `doc_stress` 6 variants per doc (18 per language, 36 total). Label statuses: `anchor_reference` 3, `gold_by_construction` 186, `clean_seed_assumed` 6, `unlabeled_proxy_only` 3, `agent_claimed_improvement` 6, `llm_generated_pending_audit` 30.
- **Anchor plans: 16** (one per (anchor, op) where loci aligned across English + both target languages): for every anchor `num_swap`, `ne_swap`, `sentence_delete`, `sentence_duplicate`, `untranslated_insert`; `sentence_truncate` for Minin and Pozharsky Square only (the other anchors had no clause boundary truncatable consistently across all three languages — their target `sentence_truncate` rows fall back to language-local ops). Examples: `num_swap` 525→527 / 269→369 / 1768→4768; `ne_swap` Alpha→Indian, Barents→General Yury Votintsev, Simonov→Exhibition Complex; `sentence_delete/duplicate` on the aligned sentences containing Zimbabwe/Soviet/1768; `untranslated_insert` fragments e.g. “The vaccine was also approved for” inserted into cs+de only (en `skipped_anchor_lang`). All plans show `applied` for en (except untranslated_insert), cs, de; every `anchor_scope: "anchored"` perturbed row shares its `plan_id` with the English row (except target-only `untranslated_insert`).
- **BETTER (target languages only): 6/6 accepted** (cs/de × 3 anchors; `improve-v2` edit-only contract, `provenance.improver=openai`, `model=gpt-6-luna`, request IDs ending `improve-v2`); edits per doc 7/8/11/4/14/7, `ignored_noop_edits` 0, char similarity 0.9777–0.9895; all reconstruct candidate text and preserve paragraph breaks. In the final run the 6 BETTER calls were **cache hits from the first live run** (`cached=True`, cost $0 in the final run).
- **LLM-perturbed: 30/30 accepted** (5 ops × 6 target docs; spans/sentences validated; pending audit), provider `openai`, model `gpt-6-luna`.
- **LLM usage (final run):** backend `openai`, model `gpt-6-luna`, provider `openai`; 36 requests logged, 36 accepted, 6 cached hits, 0 skipped/rejected; 11,816 input / 5,559 output (3,081 reasoning) tokens; cost **$0.0039611** (`cost_complete: true`). First live anchored run (before the `llm_ops` config-read fix) ran the 6 BETTER calls live for **$0.01385178** and was superseded; total live spend for the anchored demo across both runs ≈ **$0.01781**.
- **Checks:** `validate_dataset.py` → OK (9 documents, 234 candidates); export verified; `pytest -q` → 41 passed; ruff clean on the new/changed files. `documents.jsonl` 665,199 B sha256 `3378aaab…`, `candidates.jsonl` 3,854,021 B sha256 `798f1e32…`, `plans.jsonl` 8,134 B sha256 `6a766c3d…`.

## 5. Tests

`tests/test_anchored.py` (7 tests): config validation/default config + `improve_anchor_lang` rejection; truncation/number/alignment plan helpers; end-to-end anchored build with replay LLM fixtures asserting English has only anchor rows (no improve), target languages have DEFAULT/MT/BETTER/perturbed/LLM-perturbed/doc-stress, anchored plan rows share `plan_id` with English rows except target-only `untranslated_insert`, reader anchored mode, validator acceptance and file hashes; `--no-llm` build and missing-language helpful error; `find_language_docs` preference/error; Wikimedia acquisition wiring (mocked `cx` calls). Full suite: see `uv run pytest -q`.

## 6. Limitations / next steps

* English anchor `untranslated_insert` is intentionally skipped (no error is produced by inserting English into English); English has 14 of 15 deterministic ops when the anchor has no truncatable sentence, otherwise 15 (minus untranslated_insert).
* Sentence/token alignment relies on literal shared anchor tokens (numbers / proper nouns kept untranslated). When a token is not present in all targets (translated names, inflected forms), the op falls back to language-local perturbation; a semantic aligner (LaBSE/COMET or LLM alignment) would increase anchored coverage.
* LLM-perturbed rows remain language-local and pending audit; BETTER improvements are claimed and pending audit; no MQM judge pass (out of scope).
* Anchor coverage is limited by CX data overlap: cs+de have 127 shared anchors; `is` barely overlaps with cs/de in the current dumps (more dumps/languages can be fetched with `--fetch-missing`).
* `--num-anchors`/`--titles` override the config for quick experiments; `anchors.mode=topics/auto` depends on the Wikipedia metadata API (currently HTTP 403 for this user agent, graceful `Other` fallback).
