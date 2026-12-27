# Wikimedia Content Translation → pairwise Base

## The 20261225 release is partitioned, not duplicated

The [official release directory](https://dumps.wikimedia.org/other/contenttranslation/20261225/) returned
146,134 bytes, SHA-256 `dc5cacec3b79059c3cc4c8f98d88d504f88c5ec65787b69c39aacc2be9554496`.
There are 33 named directed project files, eight `_2TARGET` project-target shards, and one `_2_`
catch-all. Combined compressed size of these 42 objects is 2,049,444,943 bytes. The catch-all JSON is
75,213,379 bytes; catch-all TMX is 73,813,183 bytes.

The [publisher's partition implementation][dump] assigns large directed pairs first, then remaining
pairs for a target if the target meets the split threshold, and only finally assigns the remaining
pairs to `_2_`. **`_2_` does not have complete release coverage.** Applying that publisher rule to
this inventory puts 33 project directions in named files and the remaining 23 potential lanes under
target files (`de`: 5, `en`: 0, `es`: 2, `fr`: 2, `ja`: 3, `pt`: 3, `ru`: 3, `zh`: 5).
This is a routing map, not proof of nonzero coverage or eligibility. A target shard's existence does
not prove all its potential directions exist. The importer checks actual source and target record
fields, reads the catch-all and all eight target shards too, and fails on a project record in an
unexpected shard rather than silently skipping it. If published machinery differs from the
inspected implementation, independently review the observed layout before pinning/promoting.

Only bounded schema probes were made; no full dump was downloaded. Each row below is the SHA-256 of
**the first 8,192 compressed bytes**, returned as HTTP 206, not a full-content pin.

| Official object | Prefix SHA-256 |
| --- | --- |
| `cx-corpora._2_.text.json.gz` | `10b69804a650ce5947e581557a70fd0539219d7b8fcbbd8376f6f77259027528` |
| `cx-corpora._2_.text.tmx.gz` | `f1016981ddd6367c2599d61c6f9f6f7066f10d4280eb707e84c9514de742e838` |
| `cx-corpora._2en.text.json.gz` | `604c2135ddc2068b4fa593af227b6d165631eb68c3e3ac48c63740c7bce38d77` |
| `cx-corpora._2de.text.json.gz` | `d2d9ab0c82107b0848aa4307940fc12c8b9829da815fcb05adb97dfecea622d6` |
| `cx-corpora._2zh.text.json.gz` | `a88b0a06ea38cdfd943faf3ffdd10f3c343b3b3c01a0e3d6f9555a7c012c6ef3` |
| `cx-corpora.de2fr.text.json.gz` | `7576c460d3e148c26b5ba498ee7eabd9654af126740a210459fff533127af5cb` |

Observed confirmed JSON schema: array of objects with `id: "<translationId>/<sectionId>"`,
`sourceLanguage`, `targetLanguage`, `source: {content}`, `target: {content}` and
`mt: null | {engine, content}`. Sections can have numeric or opaque IDs. The probe found
`1,10,3,4,…` numeric ordering within one translation; other IDs were opaque `mw…` values.
[JSON formatting][json] drops timestamps and omits the stored sequence ID; the
[corpora layer][corpora] filters out units missing source or user blobs. Neither JSON position,
lexical ID order, numeric ID order nor section-ID gaps prove page contiguity. Observed TMX is
1.4, block-level, with `tu srclang` and `tuv xml:lang`/`prop type="origin"` (`source`, `user`, `mt`).
[TMX formatting][tmx] does not emit section/translation IDs. TMX is not an importer input.

The [published API documentation][api] calls `user` the final user version and describes
`human` as edited, including edits to MT. Neither `human` nor an exact published-revision match plus
a different last-exported MT blob rules out unchanged output from an earlier engine or external MT.
The [actual published condition][store] is `status=published
OR target_url IS NOT NULL`; the API dates are last-update timestamps and independently fetched
metadata can drift. Positive target text must therefore be verified **in the publication revision**,
not accepted just because the dump had a `target` blob and an API join succeeded. A one-row
`de→fr` API probe yielded the documented fields and also demonstrated `0` revisions. Its 490-byte
JSON capture SHA-256 was `b6b3355ed290118cf092b0116a5431e1f917ac0c547f5a0522526a5ec4df5774`.

## Integration API

For the separate offline, token-tier diagnostic, see [private Wikimedia token candidates](pairwise-wikimedia-token-candidates.md).
It does not produce files accepted by Base append or approval; the requirements for `iter_candidates` below are unchanged.

```python
from pathlib import Path
from synth_mqm.pairwise_wikimedia import Receipts, iter_candidates, parse_inventory

inventory = parse_inventory("20261225", Path("inputs/cx-index.html").read_bytes())
receipts = Receipts()
rows = iter_candidates(
    inventory, dump_path_pin_pairs, Path("inputs/cx-evidence.jsonl"), approved_evidence_sha256,
    scratch=Path("data/cx-private-review/work/import-stage"), receipts=receipts,
    protected_work_keys=known_wikipedia_holdout_keys,
)
# Consume rows into a provisional output; promote only after successful exhaustion and QC.
```

- `fetch_inventory(release)` returns the parsed inventory and exact index bytes. `fetch_dump(inventory,
  name, directory, expected_sha256=...)` fetches **one** fixed official object, rejects redirects,
  enforces compressed bytes and atomically creates (never overwrites) the destination. First capture
  without an expected digest returns a proposed `DumpPin(release, name, size, sha256)`; persist it
  with the index hash and independently verify before use. Do not use prefix hashes as file pins.
- `capture_publication_page(source, target, offset=0, limit=100)` and
  `capture_revision(language, revision_id, rendered=False)` return exact `ApiCapture(url, payload,
  sha256)` bytes for an explicit page of live metadata or an exact revision. Use
  `rendered=True` for exact-revision rendered text. Caller owns pacing, pagination and capture time,
  secure archive paths, and approval; there are no hidden requests in the importer. This live data
  must not be reported as the 20261225 release's own contemporaneous metadata.
- `iter_candidates` expects every file in `inventory.sizes` as `(Path, DumpPin)`. It verifies
  complete compressed content and gzip/JSON framing before yielding. Inputs must be immutable
  while importing. `scratch` names a new exclusive directory, not the database file. On POSIX its
  caller-chosen parent must be owned by the current effective user and have no group/other access;
  the directory is owner-only and `stage.sqlite` has mode `0600`. On Windows the parent must be owned
  by the current user and already have a protected inheritable DACL granting only owner/SYSTEM.
  Create or verify a dedicated parent with `private_workspace(path, create=True)` on a trusted
  DACL-supporting volume. Both new and resumed directories are checked, and ordinary shared or
  inheriting directories are refused. Library workspaces must be outside Git or entirely ignored
  and untracked; a per-artifact suffix ignore (`*.jsonl`) is not sufficient.
  Scratch is removed on exhaustion, exceptions or closing the iterator. A hard kill or power loss
  can leave a private directory: use a new path and manually remove the old one after confirming
  the process is gone. It does not access the base, append rows, produce live candidates
  without evidence, download anything, or run an MQM judge. Bounds: 1 GiB compressed and 8 GiB
  decompressed per shard, 2 MiB per section, 16 MiB per translation/evidence row, 8 GiB evidence
  artifact, 16 MiB per API response. Size/hash/framing/partition failures invalidate the run.
- `Receipts.report()` is serializable and records pins, route, raw scope counts, attribution and
  provenance failures, section rejection reasons, and `candidate_{tier}_{native|contiguous}` counts
  by directed lane. A lane without records is not silently relabelled as eligible. Counts describe
  different accounting units and are not additive; one translation may fail both side gates.
  `complete` means iteration finished, not coverage, quality, or publication approval.

### Evidence JSONL

One object per CX translation ID, with the unmodified API row in `publication` and verified
source/target revisions under `source` and `target`. Each revision object has `language`,
`revision_id`, `page_id`, `title`, integer `namespace`, `license`, `evidence_sha256`, `blocks`,
`shadow_blocks`, and optional `credits` and `wikidata_id`. `evidence_sha256` points into the approved acquisition
manifest; it should bind the original revision metadata/render capture, its retrieval time and URL,
and extraction/rights procedure. This module verifies the JSONL's whole hash and checks the evidence
contract, not the provenance of caller-supplied claims. Do not manufacture evidence from CX text.

The caller should confirm requested/returned revision IDs and page IDs, that the content is readable
and main namespace (`0`), and verify licensing/exceptions. Use a conservative ordered projection of
the exact historical page, with every intervening block represented (a blank placeholder is allowed
for an unextractable block). Do not filter gaps away; if extraction or rights cannot be verified,
omit that evidence. Inclusion requires CC BY-SA 4.0 support per side; record authors/credits when
available. Retain canonical revision, article and contributor-history URLs and original CX URL/title
for available attribution, per [Wikimedia Terms of Use][terms]. This importer does not apply a blanket
license to unscreened pages or accept unsupported use of third-party content that requires separate
attribution. Historical rendering may reflect template drift; no approximate matches are accepted.

The normalized source **and** target of each CX section must each match exactly one block in the
respective revision, with no potential duplicate in the `shadow_blocks` text from omitted markup.
Shadows preserve normalized text of skipped/nested subtrees while their blank slots still break
contiguity. Their substring check is deliberately conservative and may miss opportunities rather
than risk a false match. A normal text-hash attestation does not prove which occurrence was paired;
this version quarantines ambiguous occurrences and offers no occurrence-specific override. Earlier
evidence without `shadow_blocks` must be re-reviewed. No raw MT is emitted.
Target identity with recorded raw MT (including changes
only in case, whitespace or punctuation), copied source, malformed MT and nonlexical text are rejected
separately. `recorded_mt_differs` and `raw_mt_not_recorded` are observations only, not human-origin labels.
`section_corroboration` must additionally contain a single entry per eligible section: `translation_id`,
`section_id`, `source_revision_id`, `target_revision_id`,
`source_sha256`, `target_sha256` (hashes of exact normalized UTF-8 blob text), `method` (`verified_human_translation`
or `verified_human_post_edit`) and `evidence_sha256` for an independently reviewed corroboration record.
Proof must establish the specific text's human production or actual human editing (for example a consented,
authenticated contributor statement identifying the exact final section and method, or an authenticated
section edit history with a verified manual intervention). A second automated MT output, changed engine,
human-looking prose, publication history by itself, and page-level CX statistics do not qualify.
Any missing, conflicting or text-mismatched corroboration is quarantined and counted. The importer
checks the content bindings against the approved evidence artifact; it cannot independently authenticate
the source of a caller's claims. Rows carry canonical article/revision/history/license attribution and
only the section proof method/digest, not the raw corroboration or private review identity. Corroboration
does not confer a translation-quality judgment.
Repeated IDs or ambiguous block positions are excluded. Only adjacent positions on **both** sides
within the same translation are combined. Maximal runs and individual sections are all excerpts;
the importer never reports an entire historical page or whole translation as reconstructed. No
quota/balancing applies. Roles and IDs are directed, length metrics/tiers reuse Base policy.

The importer deduplicates exact directed content and retains separately evidenced reverse directions
and different spans. Use `provenance.source_detail.work_keys` (per-side wiki page, title and optional
Wikidata identities), the unordered `work_fingerprint` and `undirected_content_fingerprint` for
downstream cross-source dedup/leakage analysis. Before append-only promotion, account for connected
work/content identities across all candidate sources and the approved train/holdout base; direct
protected-key exclusion in this importer is not a cross-source or transitive holdout guarantee.

### Small evidence-pack procedure (separate from generation)

Use a fresh private stage folder owned by the review operator. `data\cx-private-review` is the
repository's safe default because `data/` is Git-excluded; with custom paths the helper verifies
priority ignore rules and rejects already tracked descendants before writing. Keep review decisions
and manually obtained private captures in the same excluded protected workspace. On resume, each
directory from the protected root to a capture, proof, or nested output must be owner-only and must
not be a symlink, junction or other reparse point. New nested directories receive private permissions
at creation. If an older workspace contains inherited or shared children, use a fresh protected
workspace; the helper does not repair existing permissions or follow links. Separately supplied
review or evidence files must be under a protected, Git-excluded (or external) parent.
These are explicit operator commands,
not automatic downloads in training. `capture` uses a bounded sequence of Wikimedia API queries;
`queue`, `prepare` and `audit` are offline. Choose one real translation from the archived publication
page with positive exact revisions and a project shard already locally available. Keep all raw captures
and content pins private; do not upload them or any personal data.

```powershell
$helper = 'synth_mqm.pairwise_wikimedia_prepare'
$stage = 'data\cx-private-review-20261225'
uv run python -m $helper --stage $stage inventory 20261225
uv run python -m $helper --stage $stage capture de-fr --page-size 5 --max-pages 1 --requests 12 --delay 1.5
# Repeat with the same page size to resume captured pages/revisions; avoid simultaneous runs.
uv run python -m $helper --stage $stage queue de-fr $translationId $localOfficialShard $reviewedFullShardSha256
uv run python -m $helper --stage $stage prepare $decisionsJson $reviewedDecisionsSha256 "$stage\prepared"
# $evidenceFile and $evidenceSha256 come from the preparation receipt.
uv run python -m $helper --stage $stage queue de-fr $translationId $localOfficialShard $reviewedFullShardSha256 --evidence $evidenceFile --evidence-sha256 $evidenceSha256
```

1. `inventory` retains exact HTML bytes and a SHA-256 route manifest, without downloading any dump.
   `capture` retains immutable live publication-page, per-revision metadata, and rendered-revision
   captures (URL, retrieval time, original bytes SHA-256). No automatic retries: for throttling or
   an unknown API failure, stop, wait, review the response or API changes, and resume. Repeated
   pages are reported; offset pagination of the live API is not a completeness guarantee. Identical
   publication observations collapse into one row with all distinct capture references. Substantive
   disagreements quarantine the translation rather than picking an observation. The private evidence
   preserves URL/retrieval time/content pins; Base provenance carries only the capture reference hashes. For a
   small nonzero-offset pilot, set `--start-offset` on the first capture of the lane and keep it
   unchanged on resume. Use new
   stages for repeat captures; do not overwrite a reviewed capture.
2. For each side, compare `revisions\<language>\<revision>\proposal-v2.json` with both capture envelopes.
   The projection preserves unambiguous direct rendered paragraphs, barriers and the shadow
   text of unsupported siblings. Raw captures from earlier versions can be reused, but v2 proposals
   have new review pins. Verify order/gaps, shadow coverage, exact identity, licensing and separate attribution
   obligations; reject uncertain projections, historical rendering drift, or unsupported rights.
   For the decision file, populate `reviews["LANG:REV"]` with `decision`, exact `proposal_sha256`,
   `reviewer`, `license`, `projection_reviewed: true`, `rights_basis`, and optional publicly
   attributable `credits`/`wikidata_id`. Unsupported rich markup requires a separately reviewed
   projection; there is no override to silently treat it as contiguous.
3. For each independently corroborated section only, preserve its authentic evidence bytes at
   `independent\<capture-sha256>.capture` inside the private stage. Populate
   `sections["TRANSLATION_ID"]["SECTION_ID"]` with `decision: "approve"`, `method`, `reviewer`, `basis`,
   `capture_sha256`, `source_revision_id`, `target_revision_id` (strings) and the two section hashes from
   `queue`. Leave unresolved cases absent or reject them. A pinned opaque capture does not itself prove
   its content; the reviewer must check authenticity, content association, and documented method.
4. `prepare` verifies the decisions file pin and exact review/capture links; it retains content-addressed
   proof packages, evidence JSONL and gap counts. The second `queue` call reports strict section matches
   and rejection counts for one real translation, **not** an approved full inventory. A full local
   `audit DUMP_DIR EVIDENCE_JSONL EVIDENCE_SHA256 OUT` uses the importer with every required shard,
   recording actual candidate receipts and a proposed full `inventory-pins-*.json` for independent
   review; first-seen local hashes are not authority.

**Current blocker:** no authentic section-level human-origin/post-edit capture was identified or reviewed
for an official candidate in this work. Without such a reviewed capture, preparation can demonstrate
revision and rights review but must produce zero eligible positives for that section. The bounded live
probes verified API shapes only; offline invented fixtures exercise the small-pack procedure end to end.
Full release promotion remains blocked, not waived.

### Reproducing bounded network checks

```powershell
uv run python -c "from synth_mqm.pairwise_wikimedia import fetch_inventory; i, raw = fetch_inventory('20261225'); print(len(raw), i.sha256, len(i.sizes), len(i.lane_files), sum(i.sizes.values())); print({x:list(i.lane_files.values()).count(x) for x in i.sizes if '._2' in x})"
uv run python -c "from synth_mqm.pairwise_wikimedia import capture_publication_page; from json import loads; c=capture_publication_page('de','fr',limit=1); d=loads(c.payload); print(c.url, len(c.payload), c.sha256, list(d['result']['translations'][0]))"
@'
import hashlib, urllib.request, zlib
from synth_mqm.pairwise_wikimedia import DUMP_ROOT
for name in ("_2_.text.json", "_2_.text.tmx", "_2en.text.json", "_2de.text.json", "_2zh.text.json", "de2fr.text.json"):
    url = f"{DUMP_ROOT}20261225/cx-corpora.{name}.gz"
    request = urllib.request.Request(url, headers={"Range": "bytes=0-8191", "User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=20) as response:
        assert response.status == 206
        prefix = response.read(8192)
        decompressed = zlib.decompressobj(31).decompress(prefix, 16000)
        print(name, response.headers["Content-Range"], hashlib.sha256(prefix).hexdigest(), len(decompressed))
'@ | uv run python -
```

[dump]: https://github.com/wikimedia/mediawiki-extensions-ContentTranslation/blob/e968465dfb7f2e5b16d57001560b9a41b5d580c4/scripts/dump-corpora.php
[json]: https://github.com/wikimedia/mediawiki-extensions-ContentTranslation/blob/e968465dfb7f2e5b16d57001560b9a41b5d580c4/includes/JsonDumpFormatter.php
[tmx]: https://github.com/wikimedia/mediawiki-extensions-ContentTranslation/blob/e968465dfb7f2e5b16d57001560b9a41b5d580c4/includes/TmxDumpFormatter.php
[corpora]: https://github.com/wikimedia/mediawiki-extensions-ContentTranslation/blob/e968465dfb7f2e5b16d57001560b9a41b5d580c4/includes/Manager/TranslationCorporaManager.php
[store]: https://github.com/wikimedia/mediawiki-extensions-ContentTranslation/blob/e968465dfb7f2e5b16d57001560b9a41b5d580c4/includes/Store/TranslationStore.php
[api]: https://www.mediawiki.org/wiki/Content_translation/Published_translations
[terms]: https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use
