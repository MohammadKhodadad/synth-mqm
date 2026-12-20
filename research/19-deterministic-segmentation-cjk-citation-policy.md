# 19 - Deterministic segmentation, citation/title, CJK-unit and parenthetical policy (`text_policy="strict_v1"`)

Status: implementation + offline tests only (2026-12-20). **No full v3 40-doc build, live
LLM/network call, evaluation, export/staging or HF upload was performed.** Existing v1/v2
datasets, exports, staging, evaluations and configs are untouched and still validate.

## 1. Rules and generator fixes (`synth_mqm/perturb.py`)

### 1.1 Ordinal/date-aware sentence splitting and quote-balanced prose units
- `_false_sentence_boundary` now guards ordinal/date dots after 1-4 digits when followed by
  German ordinal followers/months/century/date units (`18. Jahrhunderts`, `im 17. Jahrhundert`,
  `am 26. Mai`) while still splitting real sentence-end years/dates (`1998. The next...`),
  personal initials and abbreviations (`Thomas W. Simons`, `D.Phil.`, `s.s.`).
- `split_sentences` now tracks quote balance (ASCII/fullwidth double quotes, curly English
  `“…”`, German `„…“`, French `«…»`, CJK `「…」『…』【…】`, etc.): punctuation inside an open quote
  does not split until the quote closes, embedded CJK quotes followed by reporting text
  (`「…。」と言った。`) do not split before the reporting clause, and orphan closing/opening quote
  fragments are rejected by strict prose eligibility. `sentence_delete`/`sentence_duplicate`/
  `sentence_truncate` operate on whole strict prose sentence units and never duplicate/delete a
  fragment that leaves unbalanced quotes.
- `is_strict_prose_sentence` is the shared validator/generator strict unit check: capitalised or
  quoted/CJK start, terminal punctuation/closer, min word count (CJK characters counted),
  balanced quotes, balanced parentheses/brackets, no orphan quote fragment, no dangling colon/
  semicolon fragment, not a citation/title/subtitle line.

### 1.2 Citation/reference/URL/DOI/ISBN/archive-footer/book-title/subtitle skips
- Expanded `is_junk_sentence` markers/regexes: URLs (`http://`, `https://`, `www.`), DOI patterns
  (`doi:10.…`, `10.\d{4,9}/`), ISBN/ISSN-like numbers, `pp.`/`vol.`/`no.` citation fields, retrieval/
  archive footers (English + CJK `原始内容存档于`/`原始內容存檔`/`存档于` and other project
  languages), reference/bibliography headings and lines, and citation tails such as
  `(Rowman and Littlefield, 2000)`.
- Context-aware eligibility (`_sentence_context_is_junk`): a sentence on a citation/bibliography
  line or short standalone title/subtitle line inside a citation block (neighbors containing
  ISBN/publisher/year/translation/citation markers) is not eligible. Audit examples now skipped:
  `Wall Around the West: State Power … (Rowman and Littlefield, 2000).`, German book subtitle
  `Der Holocaust und warum er sich wiederholen kann.` in its `Black Earth … ISBN …` bibliography
  line, archive footers `（原始内容存档于2020-02-19） （中文（简体））.`, URL/DOI lines, and
  `Smith, John. … Cambridge University Press, 1998.`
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
- `is_strict_parenthetical` accepts only substantive explanatory parentheticals (3-18 words and
  >=3 content units after stopword/common filtering). It rejects years/dates/ranges/number-like
  content (`(1563-1620)`, `(c. 1500)`, `(1998)`, `(18 August 1969)`, `(Ohio, 18 de agosto de
  1969)`), dynasty/citation/ISBN/publisher/gloss markers (`(auch Marginalkosten; englisch
  marginal cost)`, `(published by Oxford University Press, 1998)`), non-substantive fragments
  (`(or even the electoral)`), and Latin-script glosses/names in CJK sentences
  (`(D… marginal cost)`, `(Edward Lisle Strutt)`, `(La Divina Commedia)` in zh/ja prose; decided
  by the containing sentence's CJK content, not the whole document).
- Deletion computes a clean join: removes adjacent whitespace when safe, skips candidates that
  would leave `, .`/`,.`/double comma/double space/space-before-punctuation/orphan bracket
  residue or join two words, and checks quote balance. Audit residue cases (`",."` after deleting
  a parenthetical at sentence end preceded by comma) are prevented; tests cover year/date,
  non-substantive, CJK Latin gloss, comma-residue and clean spacing.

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
- Strict per-error checks for affected ops (plus hash-resynced tamper tests):
  - `word_drop`: removed span must be a single non-CJK alphabetic content word with note
    `single content word deleted`;
  - `char_typo`: non-CJK alphabetic original/span, exactly one-character deletion or adjacent
    transposition inside a word, note matching deletion vs transposition;
  - `parenthetical_delete`: removed span is a strict parenthetical with matching note and clean
    candidate punctuation/spacing around the deletion point;
  - `unrelated_insert`: inserted span must be a strict complete prose sentence and exact note;
  - `sentence_delete`/`sentence_duplicate`: removed/inserted unit strict complete prose sentence,
    exact note, candidate quote balance;
  - `sentence_truncate`: original sentence strict (>=14 words), note shape, candidate sentence
    after truncation strict (no fragment/junk/unbalanced quote).
  Existing type/severity/weight/span/replay/score checks remain active; tamper tests cover CJK
  word_drop/char_typo, low-impact/residue parentheticals, citation/book-title unrelated insert,
  citation/quote fragments in sentence ops, wrong notes, marker missing/wrong/misplaced, bad
  config/manifest policy and legacy compatibility.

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
Content strict checks (new helpers, excluding missing markers) flag **339 errors on 326 rows**:

| op | errors total | strict-content fail | failure classes (multi-label where noted) |
|----|--------------|---------------------|-------------------------------------------|
| word_drop | 382 | 42 | 42 CJK phrase removed (`ヒトラーとスターリン`, `第一次世界大戦とマロリーのエヴェレスト`, `公共衛生組織視`, …) |
| char_typo | 416 | 48 | 48 CJK text target (`ヒトラーとスターリン`→`ヒトラーとスータリン`, `珠穆朗玛峰高度之谜`, `DNAワクチン`, …) |
| parenthetical_delete | 312 | 152 | 62 non-substantive/citation/gloss (`(ou économies d'échelle)`, `(auch Marginalkosten; englisch marginal cost)`), 52 year/date/range/number (`(Theory and Applications of Microeconomics, 2012)`, `(Ohio, 18 de agosto de 1969)`), 36 Latin gloss/name in CJK sentence (`(La Divina Commedia)`, `(Edward Lisle Strutt)`), 2 residue (preceding comma before terminal, e.g. `en:poetry:fr:human:neg_parenthetical_delete`) |
| sentence_delete | 470 | 29 | 17 citation/reference/book-title (`Der Holocaust und warum er sich wiederholen kann.`), 7 other non-strict fragile fragments/unbalanced brackets, 5 candidate unbalanced quotes, 4 unbalanced quote fragments |
| sentence_duplicate | 450 | 21 | 9 citation/reference/book-title, 5 unbalanced quote fragment (`Black Earth: … Warning».`), 4 other non-strict, 8 candidate unbalanced quotes |
| sentence_truncate | 272 | 35 | 35 candidate sentence fragment/quote residue, 3 unbalanced quote fragment, 1 citation/reference/book-title (multi-label) |
| unrelated_insert | 474 | 12 | 3 archive footer/retrieval (`（原始内容存档于2020-02-19） （中文（简体））.`), 3 citation/book title (`Wall Around the West… (Rowman and Littlefield, 2000).`, `New York: Columbia University Press (1961).`), 3 unbalanced quote fragment, 3 other non-strict (mis-split brackets) |
| other ops | 3378 | 0 | no strict content failures under the new affected-op checks |

Refined target-sentence junk hits per op (base sentence at error position, `is_junk_sentence`):
case_error 42, char_typo 38, ne_swap 33, num_swap 37, parenthetical_delete 39, punct_add 25,
punct_delete 27, sentence_delete 39, sentence_duplicate 30, sentence_truncate 25, span_repeat 25,
unrelated_insert 46, word_drop 34, word_swap 35 (these are heuristic upper-bound flags, not the
P1-4 strict failure counts above; older reviewer counts used a different coarse heuristic).
The two exact audit ordinal examples (`Mitte des 18. Jahrhunderts`, `im 17. Jahrhundert`) are now
kept intact by `split_sentences`; old v2 rows produced by the legacy splitter remain legacy and
are not repaired here.

### 4.3 40-doc dry-run: strict eligibility and sentence pool
Per language over all 5 docs (strict `prose_sentences(min_words=8)`; pool = strict eligible
sentences with 8-30 word units and terminal punctuation; `min/median/max` per doc):

| lang | docs with eligible | eligible total | eligible min/median/max | strict pool total | pool min/median/max | skipped (top reasons) |
|------|--------------------|----------------|--------------------------|-------------------|---------------------|-----------------------|
| en | 5/5 | 1,334 | 95/264/549 | 1,047 | 70/210/447 | newline 203, too_short 184, citation/junk/fragment 19, other_non_strict 13 |
| fr | 5/5 | 715 | 18/127/379 | 510 | 10/60/289 | newline 129, too_short 26, other 9, citation/junk/fragment 5, no_terminal 1 |
| de | 5/5 | 729 | 5/69/474 | 620 | 5/62/421 | too_short 159, newline 102, citation/junk/fragment 17, other 16, no_terminal 3 |
| pt | 5/5 | 724 | 2/40/562 | 533 | 2/30/413 | newline 96, too_short 62, other 4, citation/junk/fragment 2 |
| es | 5/5 | 423 | 8/72/199 | 285 | 8/51/124 | newline 150, too_short 86, citation/junk/fragment 6, other 5 |
| zh | 5/5 | 571 | 19/115/222 | 176 | 10/32/63 | newline 106, too_short 92, citation/junk/fragment 9, other 3 |
| ja | 5/5 | 803 | 14/137/379 | 167 | 3/23/71 | newline 149, too_short 62, citation/junk/fragment 9, other 4 |
| ru | 5/5 | 449 | 3/55/231 | 386 | 2/45/197 | too_short 192, newline 91, other 26, citation/junk/fragment 24 |

This is a dry-run only; v2 remains legacy with its 2692 deterministic rows. Examples of retained
strict pool sentences: en `A particular instance of poetry is a poem and is written by a poet.`;
fr `Le coût marginal est le coût induit par une variation de l'activité.`; de
`Der Mount Everest ist ein Berg im Himalaya …`; zh `1856年，英屬印度測量局公布經緯度及海拔。`;
ja strict pool retains Japanese prose sentences (e.g. from the vaccine/poetry docs). The audit
script can be rerun with `uv run python scripts/audit_text_policy.py`.

## 5. Tests and verification

- New `tests/test_deterministic_text_policy.py` (6 tests): ordinal/date/abbrev split guards and
  audit examples; quote-aware splitting (ASCII/German/French/CJK) and orphan fragment rejection;
  citation/archive/URL/DOI/ISBN/book-title/subtitle eligibility; strict `unrelated_insert` pool
  filtering (bad-only returns None; good selected only) and strict `_triplet_pools`; CJK
  `word_drop`/`char_typo` skip pure zh/ja phrases with other CJK ops preserved; parenthetical
  year/date/citation/non-substantive/CJK Latin gloss/residue/clean-spacing tests including audit
  examples; v3/v1/v2 config snapshot + `text_policy` validation; offline toy build with
  `text_policy="strict_v1"` and all default deterministic ops (3 anchors, `--no-llm`), manifest
  config/negatives/report/reader policy checks, strict marker on all deterministic rows only,
  hash-resynced tamper rejections for CJK word_drop/char_typo, parenthetical, unrelated insert,
  sentence delete/duplicate/truncate citation/quote fragments, wrong notes, marker
  missing/wrong/non-deterministic, bad config and manifest policy mismatch/missing/extra, and
  legacy config/marker compatibility.
- **Classic LLM replay + legacy RTT/anchored compatibility:** `llm_perturb.py` sentence
  selection/context uses `legacy_prose_sentences` (pre-P1-4 sentence-pool rules) so archived
  classic replay fixtures keep matching their recorded target sentences (46 LLM perturbed rows
  unchanged); `anchored._is_prose_like` uses `legacy_is_junk_sentence` and `rtt_perturb.py` uses
  `legacy_prose_sentences`, keeping existing v1/v2 RTT rows validators passing and RTT source
  selection unchanged. Strict deterministic ops/pools use the new strict helpers. The real-replay
  regression updated from 163 to **158 rows** (5 low-quality deterministic rows filtered; no
  LLM/triplet v2/v3 artifact changed).
- `uv run pytest -q` -> **171 passed** (165 previous + 6 new).
- Scoped ruff on touched Python/tests/script
  (`synth_mqm/perturb.py synth_mqm/triplets.py scripts/validate_triplets.py
  scripts/audit_text_policy.py tests/test_deterministic_text_policy.py`) -> All checks passed.
- `validate_triplets.py` plain and `--env-file .env` (secret scan) on v2 dataset, v2 staging and
  v1 dataset -> OK (40 documents; 3197/3197/3050 candidates; 210 triplets; all checks passed).
- `validate_dataset.py` plain and `--env-file .env` on v1/v2 datasets -> OK.

## 6. Residual caveats

- **Heuristic splitter/citation/title filters, not a full parser:** ordinal-dot guarding covers
  German months/century/date-unit followers plus existing abbreviation/initial/lowercase rules;
  other uppercase ordinal constructions could still split. Citation/book-title/subtitle detection
  uses marker/citation-tail/line-context regexes and cannot recognize every bibliography entry,
  prose-like citation fragment, or ordinary sentence adjacent to a citation block (possible
  over/under-skip). Quote pairing approximates nested quotes and ignores straight single-quote
  apostrophes; unusual quote nesting/punctuation may still be conservative.
- **No CJK tokenizer/NER:** CJK `word_drop`/`char_typo` skip CJK tokens rather than using a
  morphological tokenizer/unit model; this is honest but leaves mixed-script documents only
  editable on non-CJK alphabetic tokens and can skip otherwise valid CJK edits.
- **Parentheticals are conservative:** any digit/year/date/range/citation/gloss or Latin-only
  parenthetical in a CJK sentence is rejected; a substantive explanatory parenthetical containing
  a number is also skipped (lower coverage, higher precision). Content-unit filtering is lexical
  (stopword/common lists), not syntactic parsing.
- **v2 legacy rows unrepaired:** 2692 deterministic v2 rows lack `text_policy` markers; 326 rows
  (339 errors) additionally fail new content strict checks. v1/v2 artifacts were not modified;
  regeneration/export/staging/eval is deferred to the combined v3 rebuild.
- **No full v3 build/eval:** v3 config with `text_policy="strict_v1"` was load/validated and
  exercised in offline toy builds only; no live calls, dataset export, staging, evaluation or HF
  upload.
- **Anchored/RTT/classic LLM scope:** policy marker/config/validator apply to new triplet
  deterministic rows; anchored pipeline artifacts are untouched, and legacy RTT/anchored/classic
  LLM selectors keep their pre-P1-4 compatibility helpers so existing v1/v2 rows and replay
  fixture validations remain valid. Future deterministic triplet builds use the strict rules.
