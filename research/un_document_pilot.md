# UN Parallel Corpus document pilot

This is an aggregate-only internal audit of the **United Nations Parallel
Corpus v1.0** TEI documents and OPUS-distributed CES sentence links for
`en-zh`, `en-ru`, and `ru-zh`. It produces neither a text dataset nor a
training eligibility decision. The pair labels are not translation directions.

## Run on Hetzner only

After the supervisor has pushed, pulled, and verified the reviewed commit
in an isolated Hetzner checkout, run from that checkout as an unprivileged
account. `python3` must be at least 3.11; there are no project dependencies.
Do not copy publisher data, cache artifacts, or credentials by SSH. The
range cache contains private document/link bytes; retrieve only the aggregate
JSON for review.

```sh
umask 077
work="$HOME/un-document-pilot-v1"
mkdir -m 700 "$work"
python3 -B -m synth_mqm.un_document_pilot \
  --cache-dir "$work/ranges" --max-groups-per-pair 30 --fetch \
  > "$work/report.json"
```

Check the exit status. A missing/changed input, range mismatch, HTTP redirect,
or exhausted budget fails rather than trying a full download or a different
source. A pair without any verified contiguous block is `unmeasured`, with
a reason and null length metrics; the audit exits nonzero if any pair is
unmeasured. A pair with a verified block can report measured zero at a
length threshold. For a fresh fetch,
use a new private work directory; a failed fetch can leave a partial cache.
There is no resume or overwrite mode. Offline replay uses the same range
coordinates and validates each cached range hash:

```sh
python3 -B -m synth_mqm.un_document_pilot \
  --cache-dir "$work/ranges" --max-groups-per-pair 30 \
  > "$work/replay.json" &&
cmp "$work/report.json" "$work/replay.json"
```

Reserve at least 150 MiB disk for up to **100,663,296 bytes (96 MiB)** of
response payloads plus cache overhead. No ZIP is extracted to the filesystem
and no full source archive is read. There are three 524,288-byte alignment
prefixes, three ZIP64 central directories totaling 50,039,726 bytes, small
ZIP headers, and selected compressed document members only (at most 180
distinct members across all three pairs, at most 256 KiB compressed and
2 MiB uncompressed per member). The report records exact bytes consumed,
sizes and ETags, and SHA-256 digests over the ordered range coordinates and
each range's SHA-256, not whole-object or publisher-signed checksums.

Offline test command from the checkout (synthetic inputs only):

```sh
uv run --no-sync pytest -q tests/test_un_document_pilot.py \
  --basetemp=.pytest_cache/un_document_pilot
```

## Release and bounded access

- The [UN release](https://www.un.org/dgacm/en/content/uncorpus) documents
  manually translated official records from 1990–2014 and **automatically**
  aligned sentences, by publication symbol. The [direct downloads](https://www.un.org/dgacm/en/content/uncorpus/Download)
  expose serialized tar+gzip streams, not independently retrievable members.
  Browser-UA range GETs returned `206` for all nine relevant chunks; plain
  shell HEAD and range requests returned a CloudFront `403` in this
  environment. The direct artifacts are not assumed unavailable on Hetzner.
- Observed direct sizes (bytes, in published chunk order):

  | Archive | `.00` | `.01` | `.02` | `.03` |
  | --- | ---: | ---: | ---: | ---: |
  | TEI English | 1,073,741,824 | 561,469,189 | — | — |
  | TEI Russian | 1,073,741,824 | 865,495,188 | — | — |
  | TEI Chinese | 1,003,524,419 | — | — | — |
  | TEI links | 1,073,741,824 | 1,073,741,824 | 1,073,741,824 | 60,721,990 |

  Together these are **7,859,919,906 bytes** (~7.32 GiB). The first 256 KiB
  of the link stream held Spanish–French links, and gzip chunks cannot in
  general be decompressed independently at a guessed time or pair offset.
  Candidate individual publisher XML and link paths returned 404; no
  document-level range index is released on the download page.
- The implemented route explicitly uses the [OPUS UNPC v1.0 distribution](https://object.pouta.csc.fi/OPUS-UNPC/v1.0/xml/README)
  of UN TEI documents and OPUS-distributed CES alignments, not flattened
  Hugging Face data. Bounded upstream probes saw `206` and exact range/ETag
  responses on this route. The first official 2002 XML member
  was byte-identical to the corresponding OPUS ZIP member for each of
  `en`, `ru` and `zh` (XML spot check only, not full-repack equivalence).
  We did not verify whether the OPUS link files match the publisher's link
  files in bytes, link inventory, scores, or order. OPUS alignment prefixes
  contain document-specific `linkGrp`, `fromDoc`,
  `toDoc`, `xtargets`, `type` and `score` fields. Bounded member probes also
  found matching archived years and sentence inventories at early
  referenced paths, including both `en/1994/s/res/918_1994_.xml.gz` and
  `zh/1994/s/res/918_1994_.xml.gz` in the English–Chinese prefix.
  Raw ZIPs retain the UN TEI document header and paragraph/sentence IDs.
  A structural check found 175, 262, and 164 complete groups in the
  English–Chinese, English–Russian, and Russian–Chinese prefixes,
  respectively; those counts do not measure readable or usable yield.

  | OPUS path | Whole-object bytes (not downloaded) |
  | --- | ---: |
  | `raw/en.zip` | 1,869,258,967 |
  | `raw/ru.zip` | 2,154,666,538 |
  | `raw/zh.zip` | 1,146,951,769 |
  | `xml/en-zh.xml.gz` | 171,171,551 |
  | `xml/en-ru.xml.gz` | 240,053,736 |
  | `xml/ru-zh.xml.gz` | 178,478,815 |

## Selection and interpretation

- Take the first up to 30 complete, path-matching link groups per pair in
  each compressed prefix, before document parsing or length checks. This is
  a convenience sample in OPUS CES prefix order, not an estimate of corpus-wide
  yield. Trailing incomplete groups are not candidates. Require matching
  archive year/relative document path and embedded UN symbol/publication
  date, language header and distinct translation job numbers. The 2015
  official dev/test release is separate (3,620,708 bytes, range metadata only);
  it is not read. Paths and document dates must be in the publication year
  range 1990–2014 and agree. This is not a cross-release text or benchmark
  overlap check; `train_ready` is always `false`.
- Validate OPUS CES sentence IDs against document order. Unknown, repeated,
  non-consecutive within a link, or crossing IDs reject the pair candidate.
  Null-sided links, omitted sentences, empty text, and wrong-language
  sentence tags break a run. Mixed language tags occur in upstream Russian
  examples: the sentence remains in the inventory, but its link cannot add
  length. Boundaries never cross documents. Deduplicate accepted candidates
  per pair by exact symbol and normalized two-sided document content (NFC,
  case folding, collapsed whitespace); this is not near-duplicate detection.
- Thresholds are document counts at **1,000** and **3,000**, separately
  for each language and jointly (`both`, where the same run reaches both
  thresholds). Runs are never summed for length. English/Russian words
  are Unicode alphanumeric runs, with internal hyphens and apostrophes
  joined; Chinese counts characters from the CJK ideograph blocks and
  ideographic zero, not words. Length comparisons use different units and
  can reach thresholds on different runs. Reported alignment coverage and
  mean link score are descriptive, not human quality ratings; no score
  cutoff or bilingual adequacy review is applied. Link totals and coverage
  denominators are for accepted candidates, while outcome counts account
  for sampled groups; omitted counters denote zero.
- The UN identifies the corpus as public domain and requires acknowledgement
  and citation. Acknowledge the **United Nations** and cite: Ziemski, Michał,
  Marcin Junczys-Dowmunt, and Bruno Pouliquen. 2016.
  [The United Nations Parallel Corpus v1.0](https://aclanthology.org/L16-1561/).
  No publication, redistribution, translation-direction claims, or
  acceptance into training are part of this pilot.
