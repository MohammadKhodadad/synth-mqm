# Production pipeline research — model, structured outputs, topic diversity, cost, QA

Research for the v1 synthetic-dataset pipeline (`uv` project, 5 Wikipedia docs across categories, `gpt-6-luna` LLM backend).
Checked 2026-12-16. This note covers only what was *not* already covered in `01`–`05`.

## 1. Model: "luna" = `gpt-6-luna`

| Property | Value |
|---|---|
| API model ID | **`gpt-6-luna`** (aliases "luna" are not the official ID; we default to `gpt-6-luna`) |
| Positioning | most efficient GPT-6 model for focused, high-volume tasks; reasoning effort supports `none`, `low`, `medium` (default), `high`, `xhigh`, `max` |
| Price (Standard) | **$0.10 / 1M input tokens, $0.50 / 1M output tokens**, cached input $0.01 / 1M; cache writes 1.25× |
| Batch / Flex | 50% of Standard rates (Batch API, async ≤ 24 h) |
| Context / output | 1,050,000-token context; 128,000 max output tokens; knowledge cutoff 2026-05-18 |
| Endpoints | Chat Completions (`v1/chat/completions`), Responses (`v1/responses`), Batch (`v1/batch`) — our backend uses **Chat Completions only**; do not rely on embeddings/fine-tuning for luna (reviewer check of the model page lists them as not supported for this model) |
| Structured outputs | supported (Chat Completions `response_format` JSON schema, Responses `text.format`; JSON mode for older models) |
| Reasoning / sampling | `reasoning_effort`: `none`, `low`, `medium` (default if omitted → always send explicitly), `high`, `xhigh`, `max`. `temperature`/`top_p`/`logprobs` are only accepted together with `reasoning_effort="none"` on luna (our backend omits temperature whenever reasoning is enabled and falls back automatically if a parameter is rejected). Use `max_completion_tokens`, not `max_tokens`. Function calling via Chat Completions only works with effort `none`; we use `response_format`, not tools, so effort `low` is fine. |
| Token accounting | reasoning tokens are billed as **output** tokens and count against `max_completion_tokens`; read them from `usage.completion_tokens_details.reasoning_tokens` and log them separately |
| Long-prompt pricing | requests > 272K input tokens are 2× input/cache and 1.5× output (irrelevant for our doc sizes) |
| Rate limits | tier-dependent (RPM/TPM); Batch queue separate |

**Implications for synth-mqm:** use `gpt-6-luna` with `reasoning_effort="low"` for BETTER improvement and `reasoning_effort="none"` for the short single-sentence perturbation calls (cheap; only `none` may set temperature). Prefer Structured Outputs over free-form prompting, keep prompts compact (instructions + the *one* target sentence for perturbation tasks, not the whole corpus), and cache raw responses by request content so re-runs/re-validations cost $0. Cost is computed, not assumed:
`cost_usd = (uncached_input_tokens × $0.10 + cached_input_tokens × $0.01 + output_tokens × $0.50) / 10^6`, where `output_tokens` includes reasoning tokens; every call's usage/cost is written to `usage.json` and summarised in `REPORT.md` (Batch API would halve rates for larger offline runs).
Note: the key currently in `.env` returned `401 Your API key has expired` during the setup smoke test (see report), so the 5-doc demo was built with the offline **replay** backend from recorded subagent outputs (provenance-labelled; not live luna output). The OpenAI backend raises a clear non-retryable error on 401 and never silently falls back to replay.

## 2. Structured outputs — what the provider recommends (and what we implement)

From OpenAI's Structured Outputs guide + production patterns:
- **Structured Outputs ≠ business-rule validation.** The schema guarantees shape only. We still validate: edit spans reconstruct the improved text, paragraph breaks preserved, no new bracket/mask characters, similarity thresholds, skip handling.
- **Failure modes to handle explicitly (reviewer additions):** safety **refusals** (`message.refusal`), `finish_reason="length"` / incomplete output (reasoning can exhaust the budget before visible output — reserve headroom and treat truncation as a validation failure), `content_filter`, and that the schema root must be an object (no top-level `anyOf`). The backend records/refuses these rather than accepting an empty object.
- **All fields required; optional values via `null`.** E.g. the perturber schema requires `edited_sentence` (`string|null`), `note` (`string|null`), `skip` (`boolean`), `reason` (`string|null`), with `additionalProperties: false`.
- **All fields required; `additionalProperties: false`.** Optional values are represented with `null` in the type/enum (e.g. `skip` boolean + `reason` string; `edits` array).
- **Supported JSON Schema subset:** `string, number, boolean, integer, object, array, enum, anyOf`, `minLength`, `maxLength`, `pattern`, etc.; unsupported string formats on fine-tuned models; keep schemas small (≤ 5000 properties, ≤ 10 nesting levels; not a concern here).
- **Prefer Structured Outputs (`json_schema`, strict) over JSON mode**; if a model/proxy rejects `json_schema`, fall back to `json_object` with the same prompt + parse/validate/retry loop.
- **Version schemas & log provenance:** record model ID, schema/request version, request kind, usage tokens and the prompt hash per generated object (we write a `usage.json` + provenance on every candidate).
- **Validate after parsing, retry on semantic failures** (e.g. edits don't reproduce `improved_text`): feed the validator problems back to the model for up to N retries.
- **Batch when offline:** our 5-doc run is tiny and interactive; keep the code structured so 75+ requests can be submitted via Batch API later (50% discount).
- **Split tasks**: one call per (doc, improve) and one call per (sentence, op) rather than asking for many errors at once; small schemas + short inputs = fewer hallucinations and cheaper output.
- **Temperature/reasoning:** use low reasoning effort and temperature 0 for deterministic edits; the backend caches identical requests regardless.

## 3. Topic diversity for Wikipedia documents

- Wikimedia's **ORES/Articletopic** taxonomy defines 64 topics under four top-level groups: **Culture** (Biography*, Women, Food and drink, Internet culture, Linguistics, Literature, Media* → Books, Entertainment, Films, Music, Radio, Software, Television, Video games; Performing arts; Philosophy and religion; Sports; Visual arts* → Architecture, Comics and Anime, Fashion), **Geography** (Geographical; Regions → continents/subregions), **History and Society** (Business and economics, Education, History, Military and warfare, Politics and government, Society, Transportation), **STEM** (STEM*, Biology, Chemistry, Computing, Earth and environment, Engineering, Libraries & Information, Mathematics, Medicine & Health, Physics, Space, Technology). Ground truth comes from WikiProject tags mapped via `wikitax`; production classifiers (ORES / language-agnostic outlink model) threshold predictions around 0.5.
- For a 5-document pipeline we do **not** need a learned classifier: fetch each article's English Wikipedia categories (and short description) via the MediaWiki API (`action=query&prop=categories|description&clshow=!hidden&redirects=1`), classify into a small deterministic topic set with keyword rules (`synth_mqm/topics.py`), store the raw categories + topic scores in every document (and `topic` on every row), and select **one document per requested topic**. These are **custom coarse labels**, not official ORES labels; the mapping intent is: Medicine & Health → ORES STEM/Medicine & Health; Business & economics → History and Society/Business and economics; Geography & environment → Geography (+ STEM/Earth and environment); History → History and Society/History; Literature & writing → Culture/Literature; Film & media → Culture/Media (Films, Television, …); Biography → Culture/Biography; Science & technology → STEM/*.
- **Default 5-doc mix for the v1 build:** Medicine & Health, Business & economics, Geography & environment, History, Literature & writing — all five exist in the 21-document en→is pilot pool (Gaga: Five Foot Two / `2083090` is *not* in the pilot docs because it fails the prose-ratio filter, so Film & media was dropped from the default mix; it remains selectable from the 858 processed docs via `--docs-jsonl`). With the deterministic ranking (primary-topic match first, then shortest source length, then doc_id) the selection is: Audiology (1288174), Marginal cost (2096638), Bernardo O'Higgins National Park (2044571), Timothy Snyder (3645134, historian), Johan Harstad (2735663, author).
- The classifier rules were checked against the real enwiki category sets of these documents (`tests/test_topics.py` golden test) and the raw category lists + scores are stored on each document so downstream users can re-slice by their own taxonomy. The `Biography` fallback rule only uses birth/death/living-people/people-from categories so occupation-specific topics (literature, history, …) win for people articles.
- Wikipedia text + CX corpora are **CC BY-SA 4.0** → every dataset record keeps source/target URL, titles, revision IDs, `publishedDate`, and both `manifest.json`/`REPORT.md` and a dataset `LICENSE-DATA.md` state the license + attribution requirement.

## 4. Scope decisions for this iteration

- **No MQM judge/annotation pass** (per instruction "no need to do mqm so far"): no LLM-as-MQM scoring of raw MT or auditing of BETTER/LLM-perturb labels. We keep the deterministic construction labels (MQM type/severity/weight/scores) for perturbations, the BETTER improvement claim with edit rationales (status `agent_claimed_improvement`), and leave raw MT unlabeled. Pending-audit flags remain explicit (`llm_generated_pending_audit`), and `audit_sheet.csv` exports the items awaiting human/second-judge review.
- **Document source:** CX-corpus documents already acquired/filtered into `data/pilot/<lp>/pilot_docs.jsonl` (stage 1 = `run_pilot.py`). The new `build-dataset` stage selects docs from there (5 docs, one per topic), attaches Wikipedia metadata, and runs the generation ladder; it is decoupled from acquisition so a different corpus/JSONL with the same fields can be swapped in via `--docs-jsonl`.
- **Quality ladder per document:** BETTER (luna minimal-edit improvement over the human PE, with rationale + validation) → DEFAULT (human post-edited CX translation) → WORSE (deterministic batch 1–2 perturbations + LLM perturber language-dependent ops from a 10-op list for this build, negation/antonym/tense/aspect/hypernym/gender_pronoun/preposition_article/pos_shift/mask_infill/interrogative + 6 doc-level stress variants). Raw CX MT is kept as an extra unlabeled candidate. (The LLM catalogue has 15 ops; `--llm-ops` selects the subset.)
- **Reusable software:** `pyproject.toml` + `uv.lock` (Python 3.12 via uv; console entry point `synth-mqm`), env loading that looks for `.env` in repo root/parent, secrets never logged, prompt/response cache + replay backend for deterministic tests/offline runs, per-request usage/cost logs, atomic dataset finalization, pytest suite + ruff.
- **Reviews:** independent reviewer agents audit (a) research/design, (b) code/tests before dataset generation, (c) the generated dataset & report. Research review fixes were folded into this note and the code (temperature vs reasoning_effort, reasoning-token accounting, refusal/truncation handling, `--doc-ids` vs requested-topic failure reporting, secret-safety tests, word-boundary spans, audit sheet).

## 5. Sources

- OpenAI GPT-6 Luna model page: https://developers.openai.com/api/docs/models/gpt-6-luna (pricing, context, endpoints, reasoning effort, structured outputs)
- OpenAI pricing: https://developers.openai.com/api/docs/pricing ; Batch API guide: https://developers.openai.com/api/docs/guides/batch
- OpenAI Structured Outputs guide: https://developers.openai.com/api/docs/guides/structured-outputs ; cost optimization: https://developers.openai.com/api/docs/guides/cost-optimization
- Wikimedia ORES Articletopic taxonomy: https://www.mediawiki.org/wiki/ORES/Articletopic ; language-agnostic topic classification (WikiWorkshop 2021) https://wikiworkshop.org/2021/papers/Wiki_Workshop_2021_paper_12.pdf
- MediaWiki API (`action=query&prop=categories|description|info`) for article metadata.
