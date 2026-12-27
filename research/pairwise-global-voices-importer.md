# Global Voices OPUS v2018q4: private review runbook

This runbook starts from an **already provisioned local cache** of the pinned
release. It does not fetch, append, publish, or establish that any real
excerpts have been reviewed. The importer can discover within-article
aligned text; the released `fromDoc`/`toDoc` order and sentence links do not
establish translation direction, human authorship, or reuse rights.

## 1. Discover candidates offline

For the example lane `en-zhs`, the cache must have `raw/en.zip`,
`raw/zhs.zip` and `xml/en-zhs.xml.gz`, with the release's exact byte sizes.
Use OPUS lane names in inputs (`de-en`, `en-jp`, `en-zhs`, `en-zht`,
`zhs-zht`); emitted language tags retain `ja`, `zh-Hans` and `zh-Hant`.
`pairs=None` scans all 36 direct project-language lanes and requires their
objects. It does not construct pairs through an English pivot.

Store the cache, output, and notes in access-controlled, unsynced local
directories outside the checkout. On POSIX, the cache and its `raw` and
`xml` directories must be user-owned with no group/other access. Use
`umask 077`. On Windows, restrict the cache and output parent's NTFS ACLs
to authorized reviewers **before** use; Python's Unix modes do not enforce
those ACLs. Do not send excerpts, review notes, or output to Git, logs, or
Hugging Face.

From the repository root, using an existing project environment, save this
snippet as `discover.py` in the private working directory:

```python
import argparse
import hashlib
import json
import os
from pathlib import Path

from synth_mqm.pairwise_assemble import encode
from synth_mqm.pairwise_global_voices import iter_candidates


def write_private(path):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    return os.fdopen(os.open(path, flags, 0o600), "wb")


parser = argparse.ArgumentParser()
parser.add_argument("cache", type=Path)
parser.add_argument("output", type=Path, help="new directory under an existing private parent")
parser.add_argument("pairs", nargs="+", help="OPUS release lane names")
parser.add_argument("--max-groups-per-pair", type=int)
args = parser.parse_args()
args.output.mkdir(mode=0o700)
staged = args.output / "quarantine.jsonl"
report = args.output / "receipt.json"
pins = args.output / "object-inputs.json"
try:
    receipt, digest, count = {}, hashlib.sha256(), 0
    with write_private(staged) as out:
        for row in iter_candidates(
            args.cache, receipt, pairs=args.pairs, fetch=False,
            max_groups_per_pair=args.max_groups_per_pair, include_staged=True,
        ):
            if row["split"] != "quarantine":
                raise RuntimeError("discovery produced a non-quarantine row")
            line = (encode(row) + "\n").encode("utf-8")
            out.write(line)
            digest.update(line)
            count += 1
    if (not receipt.get("complete") or receipt["emitted_rows"] != count
            or receipt["emitted_sha256"] != digest.hexdigest()):
        raise RuntimeError("incomplete staging or mismatched receipt")
    with write_private(pins) as out:
        inputs = {name: obj["sha256"] for name, obj in receipt["inputs"].items()}
        out.write((json.dumps(inputs, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    with write_private(report) as out:
        out.write((json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8"))
except BaseException:
    for path in (report, pins, staged):
        path.unlink(missing_ok=True)
    args.output.rmdir()
    raise
```

Run it with your own paths. For example, on POSIX:

```bash
umask 077
uv run --no-sync --offline python "$PRIVATE/discover.py" \
  "$GV_CACHE" "$PRIVATE/gv-discovery-01" en-zhs --max-groups-per-pair 200
```

On PowerShell, with `$Private` and `$GvCache` set to your local paths:

```powershell
uv run --no-sync --offline python (Join-Path $Private 'discover.py') `
  $GvCache (Join-Path $Private 'gv-discovery-01') en-zhs --max-groups-per-pair 200
```

The optional cap reads a **prefix** of each lane, not a representative
sample or release-wide yield estimate. Check `receipt.json` for
`complete`, `emitted_rows`, `emitted_sha256`, and each lane's
`group_cap_truncated`, `fully_scanned`, eligibility, tier and issue counts.
`complete` means the requested scope was consumed; `full_scan` is true
only if every selected lane reached EOF. A complete prefix is useful for
review but is never appendable. An empty output is possible. If the process
is interrupted and leaves files behind, do not use them without a complete,
matching receipt. Use a fresh output path to restart. Every emitted row is
private quarantine, never Base input. Discovery suppresses only repeated
`review_key` values (`duplicate_occurrence` in the receipt). The same
bilingual content can occur in different archive members, and the first
occurrence may lack usable publication metadata. Keep those occurrences
separate for review even when they share a Base `id`. The reviewed run
deduplicates approved bilingual content (`duplicate_content`) and rejects
conflicting publication versions and overlapping extents.

`object-inputs.json` contains observed SHA-256s of the exact local objects;
they are **not publisher-signed checksums** or review approval. Independently
verify the release origin, byte sizes and digests before accepting them as
pins. Retain all objects used to discover reviewed excerpts. A later run
may select fewer lanes; its `inputs` must still cover every required raw ZIP
and link gzip, with names relative to the cache, not absolute paths.

## 2. Review exact excerpts

For each candidate, take `provenance.source_detail.review_key` **from the
row**, not `id`. The key binds release, lane, both article members, both
sentence extents, and normalized text. Use `provenance.raw_location`,
`provenance.constituents` (spans and linked sentence IDs), and
`provenance.source_detail.released_publications_in_opus_order` to identify
the exact excerpts and start locating publisher evidence. Archive URLs
and credits are leads, not independently confirmed facts. Keep the
matching candidate, publisher URLs or dated snapshots, reviewer decision,
and evidence references in a private evidence ledger.

- **Publications and work identity:** Record the canonical URL for each
  actual publication. `source` is the publication the human translated
  **from**, and `target` is the resulting published translation. Do not use
  OPUS lane order, a date heuristic, or an English default to decide this.
  `work_url` is the canonical **original story** across all translations.
  If the direct source is itself a translation, identify the original
  separately and record the direct source in `source`. Use the same original
  URL for the work across lanes; `work_fingerprint(work_url)` is its Base
  holdout key.
- **Direction and human provenance:** Reference dated publisher evidence
  that the target was translated from the exact source publication (for
  example, a target page naming and linking to its source), plus evidence
  of the credited human translation. An OPUS link, a generic Lingua policy,
  or credits alone do not establish that a particular excerpt is a human
  translation in that direction. Do not approve raw MT, script conversion
  inferred to be translation, or unverified relay direction.
- **Attribution and rights:** Preserve published author names for both
  publications, credited translator names (at least one on the target),
  and publication dates where verified. Verify both **exact released
  excerpts** against the publisher evidence, not only the current page
  titles. [Global Voices' policy][gv-rights] applies
  [CC BY 3.0][cc-by] to its own content unless otherwise stated. Check both
  pages and excerpts for explicit exceptions, quotations, syndicated
  writing, and other third-party material. Do not mark an exception or
  third-party material cleared under that policy. Preserve the original
  story link and byline, license link, and notice that excerpts were
  extracted and normalized. Follow the policy's attribution placement
  requirements if separately authorized to republish.

Use `rights: "cleared_cc_by_3_0"` **only** when the independent evidence
supports that conclusion for both extents. Otherwise use
`"explicit_exception"`, `"third_party"` or `"unverified"`, or leave the
candidate absent from the review map. Even a favorable rights decision is
not enough if direction, human provenance, or attribution is unresolved.

## 3. Prepare a review manifest and select reviewed lanes

The final pipeline consumes one private JSON object with `inputs` and
`reviews`. Copy the approved map from `object-inputs.json` as `inputs`
(not the nested receipt objects, which also carry URL and byte counts).
Use the staged `review_key` as the dictionary key for each reviewed excerpt.
This is the **shape only**; the placeholders below are not real approval,
and must not be used as config values:

```json
{
  "inputs": {
    "raw/en.zip": "<verified SHA-256>",
    "raw/zhs.zip": "<verified SHA-256>",
    "xml/en-zhs.xml.gz": "<verified SHA-256>"
  },
  "reviews": {
    "<review_key copied from quarantine.jsonl>": {
      "work_url": "<canonical original Global Voices story URL>",
      "source": {
        "language": "en",
        "canonical_url": "<canonical publisher URL for the direct source>",
        "authors": ["<published author name>"],
        "translators": [],
        "published_at": null
      },
      "target": {
        "language": "zh-Hans",
        "canonical_url": "<canonical publisher URL for the translated story>",
        "authors": ["<published author name>"],
        "translators": ["<credited human translator name>"],
        "published_at": null
      },
      "direction_evidence": "<private evidence reference for exact source-to-target relationship>",
      "human_evidence": "<private evidence reference for human translation>",
      "rights": "unverified",
      "rights_evidence": "<private reference for both extent checks and any exclusions>"
    }
  }
}
```

`source` and `target` use the staged BCP 47 language tags, in verified
translation order. `authors` and `translators` must be JSON arrays of
nonblank strings, not individual names as bare strings. `translators`
may be omitted when none is credited on the source; `published_at` is
optional (use a verified date or `null`).
The pipeline instantiates `Publication` and `ExcerptReview` directly from
these fields. The importer checks nonempty evidence references for
eligible rows; it does not open the ledger or independently validate what
those notes claim. Prefer opaque, non-guessable evidence item IDs in the
manifest. Keep reviewer notes, private evidence URLs, and the reference-to-
evidence mapping in the ledger. Rows preserve public canonical publication
URLs and credits, but carry only `direction_evidence_sha256`,
`human_evidence_sha256`, and `rights_evidence_sha256` (hashes of the
corresponding exact UTF-8 reference strings). Review the ledger and
manifest together, and record independent approval of the **exact
manifest bytes**.

Set `pipeline.source_imports.global_voices.cache_dir`, `review_file`, and
`review_sha256` in the final config. Get the exact lowercase SHA-256 of
the reviewed JSON file (for example, `sha256sum` on POSIX or
`(Get-FileHash -Algorithm SHA256 $ReviewFile).Hash.ToLowerInvariant()` on
PowerShell). Do not reserialize the manifest after approval. Set `pairs` to
the distinct OPUS lanes with independently approved rows, using each row's
`provenance.source_detail.opus_pair`, **not** its normalized `pair`.
Set `max_groups_per_pair` to `null` for append, even if discovery used a
prefix; you do not have to approve every discovered row. An empty or
unverified review cannot satisfy the final append. The final pipeline
reads this config offline and requires a complete (`complete`), fully
scanned (`full_scan`), nonempty training stream before it writes an
expanded manifest.

There is no common script required to produce the staged keys or assemble
this JSON. The outstanding blocker for real rows is verified publisher
evidence and approval, not the file format. In particular, the current
importer requires an unambiguous released URL per side that matches the
reviewed canonical URL after routine normalization (legacy hostname,
HTTP/HTTPS, trailing slash, query and fragment). Missing or ambiguous
released URLs, or canonical redirects that change the normalized host or
path, remain quarantined under this API even if a reviewer locates a
plausible page. Do not substitute a guessed URL or fill in a missing credit.

[gv-rights]: https://globalvoices.org/about/global-voices-attribution-policy/
[cc-by]: https://creativecommons.org/licenses/by/3.0/
