# 19 - Deterministic segmentation, citation/title, CJK-unit and parenthetical policy (`text_policy="strict_v1"`)

Status: implementation + offline tests only (2026-12-20). **No full v3 40-doc build, live
LLM/network call, evaluation, export/staging or HF upload was performed.** Existing v1/v2
datasets, exports, staging, evaluations and configs are untouched and still validate.

## 1. Rules and generator fixes (`synth_mqm/perturb.py`)

### 1.1 Ordinal/date-aware sentence splitting and quote-balanced prose units
- `_false_sentence_boundary` now guards ordinal/date dots after 1-4 digits when followed by
  German ordinal followers/months/century/date units/abbreviations (`18. Jahrhunderts`,
  `im 17. Jahrhundert`, `am 26. Mai`, `am 1. Jänner 1990`, `am 26. Okt. 1990`,
  `im 18. Jahrh.`) while still splitting real sentence-end years/dates (`1998. The next...`),
  personal initials and abbreviations (`Thomas W. Simons`, `D.Phil.`, `s.s.`).
- `split_sentences` tracks quote balance for ASCII/fullwidth double quotes, single quotes
  (`'…'`, with apostrophes/possessives like `don't`/`students'`, decade elisions like `'90s`
  and inch/foot marks (`15"`, `5'`) ignored), German quotes (`„…“`, `‚…‘`), French `«…»`, CJK
  `「…」『…』【…】`: punctuation inside an open quote does not split until the quote closes;
  embedded CJK quotes before reporting particles (`「…。」と言った。`) stay in one sentence while
  `「これはよい。」次へ進む。` splits before the next sentence. Orphan closing/opening quote
  fragments (including trailing unmatched `'` and word-final `'` before punctuation such as
  `"... with'."`) are rejected by strict prose eligibility.
  `sentence_delete`/`sentence_duplicate`/`sentence_truncate` operate on whole strict prose sentence
  units and never duplicate/delete a fragment that leaves unbalanced quotes.
- `is_strict_prose_sentence` is the shared validator/generator strict unit check: capitalised or
  quoted/CJK start, terminal punctuation/closer, min word count (CJK characters counted),
  balanced quotes, balanced parentheses/brackets, no orphan quote fragment, no dangling colon/
  semicolon fragment, not a citation/title/subtitle line.

### 1.2 Citation/reference/URL/DOI/ISBN/archive-footer/book-title/subtitle skips
- Expanded `is_junk_sentence` markers/regexes (tightened to avoid ordinary prose): URLs
  (`http://`, `https://`, `www.`), DOI patterns (`doi:10.…`, `10.\d{4,9}/`), ISBN-like numbers,
  `pp.`/`vol.` citation fields, retrieval/archive footers (English + CJK
  `原始内容存档于`/`原始內容存檔`/`存檔於` and other project languages), date-bearing
  accessed/retrieved citation patterns, reference/bibliography headings, author/title lines
  strictly shaped like `Smith, John. A Book Title.` (not greetings such as
  `Hello, Mary. How are you today?`), bare publisher/year lines (`Rowman and Littlefield, 2000.`,
  `Cambridge University Press, 1998.` — requiring title/pub connectors, not ordinary prose such
  as `The event happened in Paris, 1998.`), citation-shaped parenthetical tails such as
  `(Rowman and Littlefield, 2000)`, `(published by Oxford University Press, 1998)` or `(2012)`
  (not explanatory `(organized by local volunteers, 2019)`), and line-leading `translated by`/
  `edited by`/`übersetzung aus`/`herausgegeben von`. Ordinary prose using `accessed`, `edited by`,
  `book`, `press` or a university/year in a normal sentence is not rejected; only explicitly
  citation/gloss-shaped lines are skipped.
- Context-aware eligibility (`_sentence_context_is_junk`): a sentence on a citation/bibliography
  line (`_CITATION_*` / archive / junk markers) is not eligible. Neighbor-line dropping was
  removed, so short ordinary prose adjacent to a citation line remains eligible. Audit examples
  skipped: `Wall Around the West: State Power … (Rowman and Littlefield, 2000).`, German book
  subtitle `Der Holocaust und warum er sich wiederholen kann.` in its `Black Earth … ISBN …`
  bibliography line, archive footers `（原始内容存档于2020-02-19） （中文（简体））.`, URL/DOI
  lines, and `Smith, John. … Cambridge University Press, 1998.`
- `unrelated_insert` filters `ctx.sentence_pool` with the strict prose-sentence rules (complete
  prose only; rejects citation/reference/book-title/subtitle/archive-footer/URL/DOI/ISBN/quote
  fragments) and returns `None` (normal `skipped_unavailable`) if no strict sentence remains.
- `_triplet_pools` sentence pools now come from strict `prose_sentences` eligibility, so future
  deterministic generation selects only clean complete prose sentence units.

### 1.3 CJK units (`word_drop`, `char_typo`)
- Chosen policy: **skip CJK tokens honestly** rather than mislabel a whitespace CJK phrase as a
  single content word or word-internal typo.
- `word_drop` refuses candidates containing CJK; `char_typo` refuses tokens containing CJK. A
  pure zh/ja CJK sentence therefore yields `None` (recorded as normal skip/unavailable) for both
  ops; mixed-script sentences may still edit only non-CJK alphabetic tokens. Existing CJK support
  for `num_swap`, `sentence_delete`, and `punct_delete` is preserved.

### 1.4 Parenthetical deletion quality
- `is_strict_parenthetical` accepts substantive explanatory parentheticals (3-18 words and >=3
  content units after stopword filtering). It conservatively rejects years/dates/ranges/
  number-like content (`(1563-1620)`, `(c. 1500)`, `(1998)`, `(18 August 1969)`,
  `(Ohio, 18 de agosto de 1969)`), dynasty/ISBN/DOI/citation/translation/citation-marker
  parentheticals, gloss-position language markers (`(englisch marginal cost)`, `(English: ...)`,
  `(auch Marginalkosten; englisch marginal cost)`), low-substance cross-reference/see-also
  parentheticals (`(see above)`, `(see above for details)`, `(see also the table below)`),
  non-substantive fragments (`(or even the electoral)`), and Latin-only glosses/names in CJK
  sentences (`(D… marginal cost)`, `(Edward Lisle Strutt)`, `(La Divina Commedia)`). Ordinary
  keyword use (`press`, `book`) inside substantive explanatory parentheticals is allowed (not a
  blocklist).
- Deletion computes a clean join: removes adjacent whitespace when safe, rejects candidates
  leaving a stray unmatched comma/semicolon/colon after the deleted parenthetical
  (`The process (…) , changed`), scans punctuation/spacing residue only in a local ±3-character
  window around the join (not the rest of the document), rejects double comma/`, .`/`",."`/double
  space/space-before-punctuation/orphan bracket residue or word joins, and checks quote balance.
  Tests cover the early-valid + later-double-space/`,.` case, stray comma rejection, audit
  residue, year/date, non-substantive, CJK Latin gloss and clean spacing.

## 2. Strict text policy: config, provenance, manifest/report/reader

- Optional normalized config key `multi_perturbation.text_policy` accepts only `"strict_v1"`
  (other strings/null/bool/int/list rejected). Old configs without the key normalize unchanged
  (no key added).
- `configs/triplets-8lang-5docs-v3.json` adds explicit `"text_policy": "strict_v1"` inside
  `multi_perturbation`; v1/v2 config snapshots are unchanged.
- **All new deterministic rows** (`candidate_kind="perturbed"`, single/multi/counts/strength
  tiers) generated by the new code record `provenance.text_policy="strict_v1"`; existing legacy
  v1/v2 rows have no marker. Non-deterministic rows (human/better/LLM/RTT) never carry the
  marker.
- Manifest config copies the normalized key; when configured, `manifest.negatives.text_policy`
  records it and deterministic builder config copies include it. `REPORT.md` and `reader.html`
  add a strict deterministic text-policy note when present.

## 3. Validator (`scripts/validate_triplets.py`)

- Validates `config.multi_perturbation.text_policy == "strict_v1"` when present; rejects unknown
  keys/values, manifest `negatives.text_policy` mismatch/missing/extra key.
- Enforces strict text checks when config policy is present **or** row
  `provenance.text_policy == "strict_v1"`. Policy-configured datasets require the marker on
  **every** deterministic row; missing/wrong markers and markers on non-deterministic rows are
  rejected. Legacy v1/v2 rows/configs without policy/marker skip these checks and remain valid.
- Strict per-error checks for affected ops (plus hash-resynced tamper tests), including
  **multi-row base→candidate grounding**:
  - For every strict row, the validator computes character-level and token-level diffs between
    `base_text` and `candidate_text` (token diff handles repeated-substring cases such as
    `word_drop + sentence_duplicate`), and requires each strict error's declared removed/original/
    inserted text to be grounded in the actual changed text (present in base/candidate and in a
    changed segment or count-decrease/increase evidence). Metadata-only tampering of multi-row
    errors (candidate unchanged) is rejected, not just self-consistent final span slices.
    When a same-row `sentence_duplicate` error exists, grounding also evaluates a **duplicate-
    normalized candidate** (the declared duplicated sentence span plus its generator-inserted
    prefix space removed). `_ground_removed`/`_ground_original` accept change evidence from either
    the raw or normalized base→candidate diff/count decrease, so deletions or edits applied to the
    original copy are still grounded when the duplicated copy preserves the removed/changed text
    (e.g. `sentence_duplicate+parenthetical_delete`, `+word_drop`, `+sentence_delete`, `char_typo`).
    The duplicate span itself is grounded by requiring removal of the declared copy to improve
    similarity to `base_text` (and reject repointing to the original copy). For custom op orders
    where a later `sentence_delete` removes the *original* copy and the surviving copy is the
    inserted duplicate (e.g. `sentence_duplicate` before `sentence_delete`), the validator accepts
    the duplicate only when a same-row `sentence_delete.removed_text` equals the duplicate span
    text and candidate-minus-declared-copy matches `base_text` with that sentence removed using the
    generator whitespace rule (exact equality when the row has only duplicate+delete; high
    similarity >= 0.85 when other errors also edited the text). Duplicate `span_text` must be a
    trimmed sentence unit (leading/trailing whitespace boundary shifts are rejected).
  - `word_drop`: removed span must be a single non-CJK alphabetic content word with note
    `single content word deleted`, grounded in base/candidate change;
  - `char_typo`: non-CJK alphabetic original/span, exactly one-character **interior** deletion or
    adjacent transposition (indices 1..len-2, aligned with generator; boundary first/last edits
    rejected), note matching deletion vs transposition, original/span grounded in base/candidate
    change;
  - `parenthetical_delete`: removed span is a strict parenthetical with matching note, clean
    local candidate punctuation/spacing around the deletion point, and grounded in base/candidate
    change (raw or duplicate-normalized when a duplicate copy preserves the parenthetical);
  - `unrelated_insert`: inserted span must be a strict complete prose sentence with exact note and
    must not already occur in `base_text` (a genuinely new insertion, not existing base prose);
  - `sentence_delete`/`sentence_duplicate`: removed/inserted unit strict complete prose sentence,
    exact note, candidate quote balance; `sentence_delete` is grounded as a base→candidate change;
    `sentence_duplicate` span is verified as a real insertion/duplication (removing the declared
    span must measurably restore similarity to `base_text`, and repointing to the original copy of
    an exact duplicate is rejected);
  - `sentence_truncate`: original sentence strict (>=14 words), `removed_text` non-empty and the
    final suffix of `original_span_text`, truncated candidate sentence strict (no fragment/junk/
    unbalanced quote). Instead of relying on `split_sentences`/unit boundaries (which merge
    lowercase `case_error` continuations or abbreviations), the validator derives the expected
    truncated sentence (`kept prefix + "."`), inverts all later same-row strict errors after
    `sentence_truncate` in final-coordinate descending order (replacement original spans, inserted
    sentence spans incl. generator prefix space, and whitespace-inclusive restoration variants for
    `word_drop`/`parenthetical_delete`/`sentence_delete`, e.g. consumed leading spaces), and
    requires the reconstructed sentence ending at the mapped truncation point to equal the expected
    sentence with sentence boundaries. This handles `sentence_truncate+case_error` on non-first
    sentences (lowercase continuation merge), `sentence_duplicate+sentence_truncate` (removed clause
    surviving in the duplicate copy), and `word_drop`/`parenthetical_delete` applied after truncate
    inside the kept prefix without losing consumed whitespace. `original_span_text` is grounded
    against an exact base sentence, a normalized full original sentence (kept prefix + removed
    suffix) contained in normalized `base_text` for earlier punctuation-deletion sentence merges,
    or (when an earlier composed op edits the kept prefix) a base sentence ending in the same
    removed suffix with a related kept prefix; fabricated clean originals containing or appending
    an arbitrary suffix to `removed_text` fail reconstruction/grounding (the normalized-containment
    check requires the full normalized original, not only the kept prefix).
  Existing type/severity/weight/span/replay/score checks remain active; tests cover single and
  hash-resynced **multi-row** metadata-only tampering for `word_drop`, `parenthetical_delete`,
  `sentence_delete`, `sentence_truncate`, `unrelated_insert`, `sentence_duplicate`, plus
  single-row CJK word_drop/char_typo, interior/boundary char_typo, low-impact/residue
  parentheticals, citation/book-title unrelated insert, citation/quote fragments, wrong notes,
  marker missing/wrong/misplaced, bad config/manifest policy and legacy compatibility; valid
  multi-row toy dataset validates with 0 errors.

## 4. Read-only audit of existing v2 artifacts

### 4.1 Artifact integrity
`scripts/audit_text_policy.py` (read-only) verified v2 JSONL hashes match `manifest.files` and
printed: `documents.jsonl` 40 rows / sha256 `b4847b91…7b08623`, `candidates.jsonl` 3197 rows /
`c4c6fe8f…c5e929`, `triplets.jsonl` 210 rows / `52e92aee…1092e204`, `manifest.json` sha256
`c6ec784e4ab95b904aad2db3bb9972416eaf68ab167e27d2d8bf004d1d0ab2f3` (all unchanged). No dataset
artifact was written.

### 4.2 Existing v2 deterministic rows vs strict text policy
Existing v2 has **3197 rows** (2692 deterministic `perturbed` rows, 5442 deterministic errors).
**No legacy row has `provenance.text_policy`** and config has no text policy, so under full
`strict_v1` all 2692/2692 deterministic rows fail the marker requirement (legacy/unrepaired).
Content strict checks (new helpers, excluding missing markers) flag **297 errors on 288 rows**
(after second correction round: duplicate/insertion grounding, quote decade/apostrophe cleanup,
junk/parenthetical filter narrowing; previous count was 302 errors on 292 rows). The later
validator-only truncate/duplicate grounding fixes do not change the audit script or generator
filters, so these v2 audit counts, the parenthetical dry-run and the 40-doc dry-run below are
unchanged:

| op | errors total | strict-content fail | failure classes (multi-label where noted) |
|----|--------------|---------------------|-------------------------------------------|
| word_drop | 382 | 42 | 42 CJK phrase removed (`ヒトラーとスターリン`, `第一次世界大戦とマロリーのエヴェレスト`, `公共衛生組織視`, …) |
| char_typo | 416 | 48 | 48 CJK text target (`ヒトラーとスターリン`→`ヒトラーとスータリン`, `珠穆朗玛峰高度之谜`, `DNAワクチン`, …) |
| parenthetical_delete | 312 | 130 | 55 year/date/range/number (`(Theory and Applications of Microeconomics, 2012)`, `(Ohio, 18 de agosto de 1969)`), 50 non-substantive/citation/gloss (`(auch Marginalkosten; englisch marginal cost)` etc.), 23 Latin gloss/name in CJK sentence (`(La Divina Commedia)`, `(Edward Lisle Strutt)`), 2 residue (preceding comma before terminal, e.g. `en:poetry:fr:human:neg_parenthetical_delete`) |
| sentence_delete | 470 | 24 | 12 citation/reference/book-title (`Der Holocaust und warum er sich wiederholen kann.`), 7 other non-strict fragments/unbalanced brackets, 5 candidate unbalanced quotes, 4 unbalanced quote fragments (multi-label) |
| sentence_duplicate | 450 | 18 | 6 citation/reference/book-title, 5 unbalanced quote fragment (`Black Earth: … Warning».`), 4 other non-strict, 7 candidate unbalanced quotes (multi-label) |
| sentence_truncate | 272 | 24 | 24 candidate sentence fragment/quote residue, 2 unbalanced quote fragment (multi-label) |
| unrelated_insert | 474 | 11 | 3 archive footer/retrieval (`（原始内容存档于2020-02-19） （中文（简体））.`), 3 citation/book title (`Wall Around the West… (Rowman and Littlefield, 2000).`, `New York: Columbia University Press (1961).`), 3 other non-strict (mis-split brackets), 2 unbalanced quote fragment (multi-label) |
| other ops | 3378 | 0 | no strict content failures under the new affected-op checks |

Refined target-sentence junk hits per op (base sentence at error position, `is_junk_sentence`):
case_error 29, char_typo 26, ne_swap 27, num_swap 27, parenthetical_delete 14, punct_add 16,
punct_delete 12, sentence_delete 29, sentence_duplicate 20, sentence_truncate 14, span_repeat 18,
unrelated_insert 34, word_drop 22, word_swap 22 (heuristic upper-bound flags, not the strict
failure counts above).
Parenthetical deletion dry-run on the 40 documents after the local-window and cross-reference
filter fixes: **267** strict candidates, **204 accepted clean**, **63 rejected locally** (62 stray
unmatched comma after the deleted parenthetical, 1 genuine local `,.` residue) versus the pre-fix
241 candidates / 47 accepted / 189 rejected by far-later document punctuation.
The two exact audit ordinal examples (`Mitte des 18. Jahrhunderts`, `im 17. Jahrhundert`) are now
kept intact by `split_sentences`; old v2 rows produced by the legacy splitter remain legacy and
are not repaired here.

### 4.3 40-doc dry-run: strict eligibility and sentence pool
Per language over all 5 docs (strict `prose_sentences(min_words=8)`; pool = strict eligible
sentences with 8-30 word units and terminal punctuation; `min/median/max` per doc):

| lang | docs with eligible | eligible total | eligible min/median/max | strict pool total | pool min/median/max | skipped (top reasons) |
|------|--------------------|----------------|--------------------------|-------------------|---------------------|-----------------------|
| en | 5/5 | 1,367 | 95/265/554 | 1,066 | 77/210/447 | newline 203, too_short 184, other_non_strict 13, citation/junk/fragment 5 |
| fr | 5/5 | 702 | 18/114/379 | 501 | 10/51/289 | newline 129, too_short 26, other 9, citation/junk/fragment 4, no_terminal 1 |
| de | 5/5 | 915 | 67/121/476 | 776 | 48/88/423 | too_short 173, newline 134, citation/junk/fragment 19, other 19, no_terminal 3 |
| pt | 5/5 | 725 | 2/40/563 | 533 | 2/30/413 | newline 96, too_short 62, other 4, citation/junk/fragment 1 |
| es | 5/5 | 424 | 9/72/199 | 286 | 9/51/124 | newline 150, too_short 86, citation/junk/fragment 5, other 5 |
| zh | 5/5 | 570 | 19/115/222 | 175 | 10/32/63 | newline 106, too_short 92, citation/junk/fragment 9, other 3 |
| ja | 5/5 | 803 | 14/137/379 | 167 | 3/23/71 | newline 149, too_short 62, citation/junk/fragment 8, other 4 |
| ru | 5/5 | 466 | 3/65/233 | 401 | 2/55/199 | too_short 192, newline 91, other 26, citation/junk/fragment 14 |

This is a dry-run only; v2 remains legacy with its 2692 deterministic rows. Examples of retained
strict pool sentences: en `A particular instance of poetry is a poem and is written by a poet.`;
fr `Le coût marginal est le coût induit par une variation de l'activité.`; de
`Der Mount Everest ist ein Berg im Himalaya …`; zh `1856年，英屬印度測量局公布經緯度及海拔。`;
ja strict pool retains Japanese prose sentences (e.g. from the vaccine/poetry docs). The audit
script can be rerun with `uv run python scripts/audit_text_policy.py`.

## 5. Tests and verification

- New `tests/test_deterministic_text_policy.py` (8 tests): ordinal/date/abbrev split guards
  (including `Jänner`, `Okt.`, `Jahrh.`) and audit examples; quote-aware splitting
  (ASCII/German `„…“`/`‚…‘`, French `«…»`, CJK `「…」`, single quotes, inch/foot marks, `'90s`
  decade elision, trailing unmatched apostrophe before punctuation, embedded vs separate CJK
  quote sentences) and orphan fragment rejection; citation/archive/URL/DOI/ISBN/book-title/
  subtitle eligibility + ordinary-prose non-junk tests including `Hello, Mary. How are you
  today?`, `The event happened in Paris, 1998.`, year-bearing explanatory `(organized by local
  volunteers, 2019)` and adjacent-prose retention; strict `unrelated_insert` pool filtering
  (bad-only returns None; good selected only) and strict `_triplet_pools`; CJK `word_drop`/
  `char_typo` skip pure zh/ja phrases with other CJK ops preserved; parenthetical year/date/
  citation/non-substantive/cross-reference (`(see above for details)`, `(see also the table
  below)`)/CJK Latin gloss/local-residue/clean-spacing tests including early-valid +
  later-double-space/punctuation, stray-comma rejection and ordinary `press`/`book` substantive
  parentheticals; v3/v1/v2 config snapshot + `text_policy` validation; offline single-op toy
  build with `text_policy="strict_v1"` and all default deterministic ops (3 anchors, `--no-llm`),
  manifest config/negatives/report/reader policy checks, strict marker on all deterministic rows
  only, hash-resynced tamper rejections for CJK word_drop/char_typo, parenthetical, unrelated
  insert, sentence delete/duplicate/truncate citation/quote fragments, wrong notes, marker
  missing/wrong/non-deterministic, bad config and manifest policy mismatch/missing/extra, and
  legacy config/marker compatibility; offline **multi-op toy build with all 13 default ops**
  (`counts={"1":"all","2":180}`, seed 13, including `sentence_truncate+case_error`) validating
  with 0 errors plus hash-resynced **metadata-only multi-row tamper** rejections (word_drop,
  parenthetical_delete, sentence_delete with another unaffected real base sentence,
  sentence_truncate removed prefix / fabricated strict `original_span_text` containing
  `removed_text`, unrelated_insert and sentence_duplicate repointed to an existing base sentence
  at its base offsets, sentence_duplicate repointed to the original copy, other span-text
  mismatch), interior/boundary char_typo tamper (deletion first/last char and first-pair
  transposition rejected), and truncate `original_span_text` fabricated-suffix tamper (appending a
  benign strict suffix to the real kept prefix rejected). Broader regression test validates
  all-default-ops toys (`counts={"1":0,"2":120}`) for seeds 0..10 plus 13 and 42 (0 errors;
  seed 0 pins the non-first `sentence_truncate+case_error` lowercase-continuation row, seed 1 pins
  `sentence_duplicate+sentence_truncate` where the removed clause survives in the duplicate copy,
  seed 6 pins `sentence_duplicate+parenthetical_delete` where the parenthetical survives in the
  duplicate copy plus a hash-resynced unrelated-parenthetical tamper on that row), custom op-order
  regression (given order with `sentence_duplicate` before `sentence_delete`, pinning the surviving
  duplicate row where the original copy is deleted, plus seven more permutations covering
  duplicate before/after delete, parenthetical_delete, word_drop, truncate and case_error; hash-
  resynced duplicate-repoint tamper on the custom-order row and duplicate span leading/trailing
  whitespace-boundary tampers rejected), the 5-op toy
  (`sentence_truncate,parenthetical_delete,word_drop,char_typo,case_error`; 119 multi rows incl.
  truncate+word_drop where the dropped word is in the kept prefix) and a custom `Test Article` toy
  with a parenthetical inside the truncated kept prefix exercising
  `sentence_truncate+parenthetical_delete` whitespace-inclusive reconstruction.
- **Classic LLM replay + legacy RTT/anchored compatibility:** `llm_perturb.py` sentence
  selection/context uses `legacy_prose_sentences` (pre-P1-4 sentence-pool rules) so archived
  classic replay fixtures keep matching their recorded target sentences (46 LLM perturbed rows
  unchanged); `anchored._is_prose_like` uses `legacy_is_junk_sentence` and `rtt_perturb.py` uses
  `legacy_prose_sentences`, keeping existing v1/v2 RTT rows validators passing and RTT source
  selection unchanged. Strict deterministic ops/pools use the new strict helpers. The real-replay
  regression is **161 rows** (`manifest.counts.by_kind`: `perturbed=70`, `llm_perturbed=46`,
  `doc_stress=30`, `cx_pe=5`, `cx_mt=5`, `agent_improved=5`; junk tightening after the
  correction round restored 3 deterministic perturbed prose rows versus the earlier 158-row
  state; 46 LLM rows unchanged; no LLM/triplet v2/v3 artifact changed).
- `uv run pytest -q` -> **173 passed** (172 previous + 1 new multi-seed truncate-composition
  regression test).
- Scoped ruff on touched Python/tests/scripts
  (`synth_mqm/perturb.py synth_mqm/triplets.py scripts/validate_triplets.py
  scripts/audit_text_policy.py tests/test_deterministic_text_policy.py
  tests/test_pipeline_e2e.py`) -> All checks passed.
- Additional offline all-default-ops toy validation (`counts={"1":0,"2":120}`, seeds 0..10, 13 and
  42), the 5-op toy (119 multi rows) and the custom parenthetical-infix toy all validate with
  **0 errors**; earlier all-default-ops 180-row toys (seeds 7, 13, 42) also re-validate with 0
  errors. Custom order exploration: all 120 permutations of each of 3 five-op sets
  (`{sentence_duplicate,word_drop,sentence_delete,parenthetical_delete,char_typo}`;
  `{sentence_duplicate,sentence_delete,sentence_truncate,case_error,parenthetical_delete}`;
  `{sentence_duplicate,word_drop,sentence_truncate,case_error,unrelated_insert}`), each
  `counts={"1":0,"2":120}` seed 0, validated with **0 errors** (360/360 toys).
- `validate_triplets.py` plain and `--env-file .env` (secret scan) on v2 dataset, v2 staging and
  v1 dataset -> OK (40 documents; 3197/3197/3050 candidates; 210 triplets; all checks passed).
- `validate_dataset.py` plain and `--env-file .env` on v1/v2 datasets -> OK.

## 6. Residual caveats

- **Heuristic splitter/citation/title filters, not a full parser:** ordinal-dot guarding covers
  German months/century/date-unit followers/abbreviation list (`Jänner`, `Okt.`, `Jahrh.`, …);
  other uppercase ordinal constructions could still split. Citation/book-title/subtitle detection
  uses tightened line-local marker/citation-tail regexes and no longer drops neighbor-line prose;
  it cannot recognize every bibliography entry, prose-like citation fragment, or bare
  author/title line without a pattern match (possible over/under-skip). Quote tracking handles
  ASCII single/double, `‚…‘`/`„…“`, French `«…»`, CJK brackets, `'90s` elisions, apostrophes/
  possessives and inch/foot marks; nested quotes and unusual punctuation remain heuristic.
  Multi-row strict grounding uses character+token diff segments, duplicate-normalized candidate
  grounding, duplicate-removal similarity and reverse-coordinate truncated-sentence
  reconstruction with whitespace-inclusive deletion restoration variants (not a full per-op
  replay); metadata-only repointing of insertion/duplicate spans to existing base prose, original
  duplicate copies, fabricated truncate originals (including appended benign strict suffixes),
  unrelated parenthetical deletions on duplicate rows and absent/removed text is rejected.
  Duplicate grounding for custom `sentence_duplicate`-before-`sentence_delete` orders requires a
  matching same-row deleted sentence and exact normalized equality when only those two errors
  exist (high similarity >= 0.85 when other errors edited the text), so coordinated retargeting
  with additional edits/whitespace-only differences remains a heuristic boundary; declared
  duplicate spans must be trimmed sentence units. Whitespace restoration tries a small set of
  leading/trailing space/tab forms for composed deletion ops and accepts only exact reconstructed
  expected-sentence equality; earlier-composed base grounding still uses full-normalized-original
  containment or related base-sentence suffix similarity, so a whitespace-only or closely related
  suffix fabrication at the boundary remains heuristic. Known documented heuristic boundary: a
  `sentence_delete` removed_text changed to a different real base sentence that was itself
  modified by another op (e.g. `char_typo`) can still pass via base/candidate count decrease (or
  duplicate-normalized count decrease); the tamper test therefore selects an unaffected real base
  sentence, and the same residual applies to rare coincidental changed-segment/count evidence.
- **No CJK tokenizer/NER:** CJK `word_drop`/`char_typo` skip CJK tokens rather than using a
  morphological tokenizer/unit model; this is honest but leaves mixed-script documents only
  editable on non-CJK alphabetic tokens and can skip otherwise valid CJK edits.
- **Parentheticals are conservative:** any digit/year/date/range/citation/gloss or Latin-only
  parenthetical in a CJK sentence is rejected; a substantive explanatory parenthetical containing
  a number is also skipped (lower coverage, higher precision). Content-unit filtering is lexical
  (stopword list), not syntactic parsing; cross-reference/see-also phrases are rejected
  conservatively, ordinary `press`/`book` words are allowed, and residue scanning is local
  (±3 chars) with stray unmatched comma/semicolon/colon candidates rejected (62 of 267 v2 doc
  candidates rejected this way, plus 1 local `,.` residue).
- **v2 legacy rows unrepaired:** 2692 deterministic v2 rows lack `text_policy` markers; 288 rows
  (297 errors) additionally fail new content strict checks. v1/v2 artifacts were not modified;
  regeneration/export/staging/eval is deferred to the combined v3 rebuild.
- **No full v3 build/eval:** v3 config with `text_policy="strict_v1"` was load/validated and
  exercised in offline toy builds only; no live calls, dataset export, staging, evaluation or HF
  upload.
- **Anchored/RTT/classic LLM scope:** policy marker/config/validator apply to new triplet
  deterministic rows; anchored pipeline artifacts are untouched, and legacy RTT/anchored/classic
  LLM selectors keep their pre-P1-4 compatibility helpers so existing v1/v2 rows and replay
  fixture validations remain valid. Future deterministic triplet builds use the strict rules.
