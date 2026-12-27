# Private Wikimedia CX token candidates

This is an **offline, private discovery command**, not a new Base, an approval stage, or a
source of production evidence. All 56 direct directions among `de en es fr ja pt ru zh` are scanned
in their published CX direction. No pivot, reversal, model inference, download, or judge is performed.
All output rows propose `train`. The existing Base command still requires independent per-section
human corroboration. Exact publication-revision matches alone do not demonstrate human origin,
post-editing, or translation quality. Missing or invalid independent proofs are counted and rendered
as missing, never inferred from aggregate edit statistics, a different recorded MT blob, or no
recorded MT. Any section equal to the recorded raw MT is excluded even in discovery.

## Local inputs

- Supply the reviewed CX inventory pin JSON (`release`, `index_sha256`, `dumps` mapping each selected
  basename to its full SHA-256, `evidence_sha256`), its independently verified SHA-256, the exact
  publisher index, every inventoried local compressed shard, and the exact reviewed publication and
  source/target revision evidence JSONL. See the [CX importer evidence format](pairwise-wikimedia-cx-importer.md).
  `section_corroboration` can be absent or empty for this diagnostic only; all other positive
  revision, attribution, structural and exact block matching checks still apply. A missing
  publication, revision, input file, or mismatching pin is not substituted with dump text or
  another revision.
- Supply the SHA-256-pinned, reviewed external holdout JSONL described in the [final Base guide](pairwise-final-v1-usage.md).
  `multi_eurlex_dev_test`, `opus100_test`, and `wmt24pp_all` are mandatory; include all known
  protected work/content identities in this input. The diagnostic follows exact work aliases and
  normalized undirected bilingual content through full eligible runs, constituent blocks and joined
  candidates. This cannot verify unlisted holdouts or semantic overlap.
- [`Unbabel/wmt22-comet-da` at `2760a223ac957f30acfb18c8aa649b01cf1d75f2`](https://huggingface.co/Unbabel/wmt22-comet-da/tree/2760a223ac957f30acfb18c8aa649b01cf1d75f2)
  specifies XLM-R large but does not package a tokenizer. Independently provision **only**
  [`tokenizer.json` from `FacebookAI/xlm-roberta-large` at `c23d21b0620b635a76227c604d44e43a9f0ee389`](https://huggingface.co/FacebookAI/xlm-roberta-large/blob/c23d21b0620b635a76227c604d44e43a9f0ee389/tokenizer.json).
  Store it as a regular file under a local directory named after that revision (copy from a verified
  Hub cache if the cache uses symlinks). The pinned file is 9,096,718 bytes with full SHA-256
  `a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c`.
  No model weights, `transformers`, SentencePiece model, or companion tokenizer config is opened.
  The `tokenizers` implementation is an **optional environment dependency** for this command only;
  provision it separately from an approved local wheel if missing, and pass its exact version
  (for example `0.22.2`). The receipt records the upstream revision, consumed file SHA-256 and bytes,
  and implementation version. Keep the pinned wheel for repeatable environment provisioning.

## Run and interpret

Use a fresh output path under a pre-existing, Git-excluded private directory (mode `0700` on POSIX;
owner/SYSTEM-only protected inheritable DACL on Windows). Create or verify that parent using
`synth_mqm.pairwise_wikimedia.private_workspace(path, create=True)`. Run with the worktree as current
directory; using `python -m` also ensures a reused editable environment imports this worktree:

```powershell
uv run --offline --locked --no-sync python -m synth_mqm.pairwise_wikimedia_token_candidates `
  --out PRIVATE_ROOT\cx-token-discovery --dump-dir CX_DUMPS --index-file CX_INDEX.html `
  --evidence-file CX_EVIDENCE.jsonl --inventory-pins-file CX_PINS.json `
  --inventory-pins-sha256 REVIEWED_PINS_SHA256 --holdout-file HOLDOUT.jsonl `
  --holdout-sha256 REVIEWED_HOLDOUT_SHA256 `
  --tokenizer-snapshot HF_SNAPSHOTS\c23d21b0620b635a76227c604d44e43a9f0ee389 `
  --tokenizer-revision c23d21b0620b635a76227c604d44e43a9f0ee389 `
  --tokenizer-sha256 a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c --tokenizers-version 0.22.2
```

Each side is encoded independently with single-sequence specials and no truncation or padding;
the longer side sets the tier: **1–512**, **513–2,048**, or **2,049–8,192**. Contiguous source and target
revision blocks of a single translation are preferred over synthetic joins. Oversized runs are
greedily split at aligned boundaries without cutting text; a single aligned section over the limit
is excluded. Selection prioritizes native long and medium, favors independently corroborated
excerpts within a tier, and reserves up to 1,000 native shorts before using surplus shorts. It targets
3,000 total long and 1,000 medium, spending the shared 2,000-bundle cap on long first. Long
grouping tries members with the same dominant side before mixing imbalances. Bundles use only shorts
within the same direction and split; their explicit boundaries and actual joined text are recounted,
and member IDs, character spans, and attribution are retained. No selected member is reused as a
standalone or in another bundle. Shared revision block coordinates cannot be reused even across
lanes; the same bilingual section on the same pages also cannot be reused after a revision or
position change. This is not a fuzzy cross-revision overlap detector.

This is deterministic greedy selection, **not a global optimizer**. Short quotas, overlap
precedence, lane fragmentation, imbalanced sides, large individual sections and insufficient reviewed
evidence can leave shortages. Holdout identity checks include the marked bundle, its individual
members, and the ordered concatenation reconstructed from member spans with ordinary whitespace.
A newly joined holdout match can remove that bundle and any linked selected rows; it is not
backfilled. The scanner stages verified inputs and exact overlap identities
on private disk and retains fitting native candidates in memory for ranking.

The `PRIVATE-CANDIDATE-ONLY-wikimedia-token-pairs.jsonl` and
`PRIVATE-CANDIDATE-ONLY-receipt.json` explicitly deny production eligibility and do not use the
approved Base schema or names. The receipt includes input pins, output hash, native/bundled counts,
shortages, lane-level exclusions and missing corroboration counts. The final receipt is written last;
an output directory without a complete, matching receipt is not a completed diagnostic. No
production row, manifest, Base configuration or approval is emitted or consumed.

## Seven-source token Base

Do not feed this diagnostic into a Base build. The separate
[seven-source token Base builder](pairwise-token-base-v1-usage.md) reads aligned sections from
the pinned original Wikimedia CX dumps along with pinned raw assets and holdouts. It does not
consume this diagnostic's candidates or infer human editing from the dump text.
