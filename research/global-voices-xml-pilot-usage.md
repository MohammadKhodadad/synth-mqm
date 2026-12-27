# Global Voices OPUS XML pilot

This stdlib-only pilot measures sampled English-linked **article** alignment
yield. It does not build a training set, judge translation quality, or export
text, article IDs, or publisher URLs. It requires Python 3.11+ as tested.

## Run on an authorized server

From an isolated checkout of the reviewed pilot, as an unprivileged user:

```sh
umask 077
mkdir -p "$HOME/.cache"
uv run --no-project python -B -m synth_mqm.global_voices \
  --cache-dir "$HOME/.cache/synth-mqm-global-voices-v2018q4" \
  --fetch --sample-per-pair 1000 --seed 1729 \
  > "$HOME/global-voices-v2018q4-pilot.json"
```

Use `python3 -B -m ...` in place of `uv run --no-project python -B -m ...`
if preferred. Ensure permission to cache publisher content and network access
to `object.pouta.csc.fi`. Root is unnecessary. Cache outside the checkout,
restricted to the invoking user (cache directories must be user-owned with
no group/other access on POSIX; ensure equivalent ACLs on Windows).
Expected cache is **315,734,768 bytes** (~301 MiB); budget 350 MiB or more.
No ZIPs are extracted. Omit `--fetch` for an offline rerun. Successful inputs
are reused; inspect a failed run's exit status and remove a stale `.part`
only after confirming that no fetch is active. A missing or wrong-sized input
fails rather than producing a smaller, misleading pilot. Preserve the aggregate
JSON for its exact input byte counts and observed SHA-256 digests (not
publisher-signed checksums); compare these digests on reruns.

## Why these inputs

Official object prefix: `https://object.pouta.csc.fi/OPUS-GlobalVoices/v2018q4/`.
HEAD returned 200 and these lengths for the pinned release. Bounded byte
ranges returned 206 with exact Content-Range. No full release objects were
downloaded for implementation.

| Language | OPUS code | `raw/<code>.zip` bytes | `xml/<code>.zip` bytes (not used) | `xml/<pair>.xml.gz` | Alignment bytes |
| --- | --- | ---: | ---: | --- | ---: |
| English | `en` | 115069300 | 365757955 | — | — |
| German | `de` | 7316324 | 24295135 | `de-en` | 395823 |
| Spanish | `es` | 80028192 | 284202868 | `en-es` | 4082911 |
| French | `fr` | 37776586 | 124208204 | `en-fr` | 1693015 |
| Japanese (`ja`) | `jp` | 6383403 | 8462220 | `en-jp` | 318984 |
| Portuguese | `pt` | 12177926 | 26322747 | `en-pt` | 550901 |
| Russian | `ru` | 18252479 | 35632041 | `en-ru` | 725897 |
| Simplified Chinese (`zh-Hans`) | `zhs` | 14277544 | 18680144 | `en-zhs` | 742638 |
| Traditional Chinese (`zh-Hant`) | `zht` | 15144914 | 19813056 | `en-zht` | 797931 |

On the bounded probes, the alignment gzip contained CES `linkGrp` elements
whose `fromDoc`/`toDoc` are `LANG/NAME.xml.gz` and child `link` elements with
two `xtargets` sides divided by `;` (each side is a whitespace-separated
list of sentence IDs). The direct German/English sample article references
were not separately available: both `raw/` and `xml/` per-member paths under
the object prefix returned 404 (with and without the `.gz` suffix for the
English member). The ZIP central directories and a few member ranges instead
showed `GlobalVoices/raw/LANG/NAME.xml` versus
`GlobalVoices/xml/LANG/NAME.xml`. A raw German sample had plain `<s id="1.1">`
text; the corresponding tokenized member had `<w>` children. The first link
in each of the eight files resolved on both raw sides in the bounded probe.
The block logic accepted at least one block for each first article pair and
split encountered omissions; these probes are not yield estimates. The raw
ZIPs are substantially smaller, avoid thousands of per-member range requests,
and support an offline replay with whole-object digests; the pilot reads only
selected ZIP members for analysis.
TMX and plain bitext are not input substitutes because this pilot needs
released document boundaries, sentence IDs, and link groups.

## Interpret the report

- Two streaming passes over each link gzip: first count all groups, then select
  one seeded ordinal in each of up to 1,000 equal-width strata across that file.
  If the file has fewer groups than the cap, all are selected. `sampled_link_groups`
  is the actual denominator (including bad groups); groups without two readable
  articles are sampled minus readable, including malformed groups and
  references. Coverage denominators include only groups with both documents
  readable. `member_*` counters count
  attempts and completed ZIP member reads, including repeat reads, not distinct
  works. The full compressed objects are separately read to compute SHA-256.
- The XML parser accepts the release's external DOCTYPE without loading the DTD
  and rejects internal subsets. Unsupported encodings are counted as article
  issues or, for alignment files, reported as metadata-only pair failures.
- Linked ranges must be nonempty, use known consecutive IDs in article order,
  and advance on both sides. Gaps or unusable links terminate runs; any
  overlapping or crossing valid ranges reject the article alignment. Disjoint
  blocks may contribute to pooled coverage but never add together for a length
  threshold. Coverage records sentence counts on both sides, English words,
  and target alphanumeric characters (not a target word count).
- `contiguous_N`: the longest valid block has at least N English words;
  it can qualify even if most of the article is not aligned. `whole_N`:
  the English article has at least N words and one valid block covers at least
  90% of both sentence inventories, English words, and target alphanumeric
  characters. The two measures can therefore differ in either direction.
  English words are Unicode alphanumeric runs, with internal hyphens and
  apostrophes kept together. Source metadata outside `s` is not counted.
- Candidate counts are link groups, not necessarily unique translations.
  Unique works use the normalized English publisher URL path, with HTTP(S),
  legacy English publisher hostname, trailing slash, query and fragment
  differences ignored; works without a usable URL are reported separately.
  Cross-pair counts deduplicate this proxy rather than summing pair counts.
  No redirect/alias resolution or title-based deduplication is attempted.
  Partial file failures produce an explicit nonzero exit status. Sample results
  must not be presented as release-wide yield estimates.
- [Global Voices' policy](https://globalvoices.org/about/global-voices-attribution-policy/)
  says CC BY 3.0 for its own content unless indicated otherwise. This aggregate
  audit is not a rights clearance; check each source and translated page for
  bylines, attribution obligations, third-party content, and exceptions before
  any redistribution or training. An English-linked work is not necessarily
  English-original; links do not prove translation lineage or quality.

Offline test command:

```sh
uv run --no-project python -B -m unittest discover -s tests -p test_global_voices.py -v
```
