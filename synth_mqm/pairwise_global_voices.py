"""Stream private Base candidates from the pinned OPUS GlobalVoices release."""

import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from bisect import bisect_left
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack, closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

from . import global_voices as gv
from .pairwise_adapters import Block, Unit, blocks_text, clean, pair_order
from .pairwise_assemble import CJK, count_units, encode, fingerprint, record, tier_for

SOURCE = "global_voices"
LICENSE = "https://creativecommons.org/licenses/by/3.0/"
RIGHTS_POLICY = "https://globalvoices.org/about/global-voices-attribution-policy/"
LINGUA_POLICY = "https://lingua.globalvoices.org/about/"
OPUS_INVENTORY = "https://opus.nlpl.eu/opusapi/?corpus=GlobalVoices&version=v2018q4&preprocessing=xml"
LINK_BYTES = dict(sorted({
    **gv.LINK_BYTES,
    "de-es": 392165, "de-fr": 212467, "de-jp": 61579, "de-pt": 71499, "de-ru": 105448,
    "de-zhs": 76980, "de-zht": 82886, "es-fr": 1616380, "es-jp": 312771, "es-pt": 534105,
    "es-ru": 764002, "es-zhs": 677766, "es-zht": 745907, "fr-jp": 156158, "fr-pt": 283746,
    "fr-ru": 325454, "fr-zhs": 358750, "fr-zht": 398628, "jp-pt": 56896, "jp-ru": 72383,
    "jp-zhs": 78354, "jp-zht": 83626, "pt-ru": 113871, "pt-zhs": 136927, "pt-zht": 160732,
    "ru-zhs": 66925, "ru-zht": 98651, "zhs-zht": 49210,
}.items()))
MIN_LENGTH = 20
MAX_SIDE_CHARS = 65_536
PAIR_READ_ERRORS = (ET.ParseError, OSError, zipfile.BadZipFile, zlib.error, EOFError)
HOST = re.compile(r"(?:[a-z0-9-]+\.)?globalvoices(?:online)?\.org")


@dataclass(frozen=True)
class Publication:
    language: str
    canonical_url: str
    authors: Sequence[str]
    translators: Sequence[str] = ()
    published_at: str | None = None

    def __post_init__(self):
        for field in ("authors", "translators"):
            names = getattr(self, field)
            if (not isinstance(names, Sequence) or isinstance(names, (str, bytes, bytearray))
                    or not all(clean(name) for name in names)):
                raise ValueError(f"publication {field} must be an array of nonblank strings")
            object.__setattr__(self, field, tuple(names))


@dataclass(frozen=True)
class ExcerptReview:
    """Independent evidence keyed by the candidate's review_key, not an inferred approval.

    `work_url` is the canonical original story for grouping all translations, even
    for a verified relay. `direction_evidence` supports the exact source→target
    publication relationship; `human_evidence` substantiates human provenance.
    `rights_evidence` refers to the evidence record for both released excerpts.
    Only digests of these references are emitted; keep the references private.
    Set `rights` to `cleared_cc_by_3_0` only after checking both text extents
    against the publications, including notices, quotes and syndicated material.
    Use `explicit_exception`, `third_party`, or `unverified` otherwise.
    """

    work_url: str
    source: Publication
    target: Publication
    direction_evidence: str
    human_evidence: str
    rights: str
    rights_evidence: str


@dataclass(frozen=True)
class _File:
    path: str
    kind: str = SOURCE
    repo: str = "OPUS-GlobalVoices"
    revision: str = gv.VERSION


def _story_key(value):
    try:
        url = urlsplit(value)
        host = url.hostname or ""
    except ValueError:
        return None
    if (url.scheme not in {"http", "https"} or url.netloc.lower() != host
            or not HOST.fullmatch(host) or not url.path.strip("/")
            or any(c.isspace() or ord(c) < 32 for c in value)):
        return None
    host = host.removeprefix("www.").replace("globalvoicesonline.org", "globalvoices.org")
    return f"https://{host}{url.path.rstrip('/')}"


def work_fingerprint(canonical_work_url):
    """Return the namespace-compatible key for the append stage's work holdouts."""
    key = _story_key(canonical_work_url)
    if key is None:
        raise ValueError("invalid Global Voices work URL")
    return fingerprint((SOURCE, key))


def _released_url(article):
    keys = {_story_key(value) for value in article.metadata.get("URL", ())}
    return next(iter(keys)) if len(keys) == 1 else None


def _review_order(review, langs, urls, hashes_pinned):
    if review is None:
        return None, "review_missing"
    if review.rights in {"explicit_exception", "third_party"}:
        return None, review.rights
    if review.rights != "cleared_cc_by_3_0" or not clean(review.rights_evidence):
        return None, "rights_unverified"
    if not clean(review.direction_evidence):
        return None, "direction_unverified"
    if not clean(review.human_evidence):
        return None, "human_provenance_unverified"
    if _story_key(review.work_url) is None:
        return None, "canonical_work_unverified"
    if {review.source.language, review.target.language} != set(langs):
        return None, "review_languages_mismatch"
    order = tuple(langs.index(pub.language) for pub in (review.source, review.target))
    for index, pub in zip(order, (review.source, review.target), strict=True):
        if urls[index] is None or _story_key(pub.canonical_url) != urls[index]:
            return None, "canonical_publication_unverified"
        if not pub.authors or not all(clean(name) for name in (*pub.authors, *pub.translators)):
            return None, "credits_unverified"
    if not review.target.translators:
        return None, "translator_unverified"
    if not hashes_pinned:
        return None, "object_hashes_unpinned"
    return order, "eligible"


def _windows(links, articles, issues):
    for run in gv.aligned_runs(links, *articles, issues=issues):
        window, sizes = [], [0, 0]
        for ordinal, spans, ids in run:
            texts = tuple(clean(" ".join(article.sentences[start:end]))
                          for article, (start, end) in zip(articles, spans, strict=True))
            new_sizes = [size + len(text) + bool(window) for size, text in zip(sizes, texts, strict=True)]
            if max(new_sizes) > MAX_SIDE_CHARS and window:
                yield tuple(window)
                window, sizes = [], [0, 0]
            if max(map(len, texts)) > MAX_SIDE_CHARS:
                issues["link_text_cap"] += 1
                continue
            window.append(Block(texts, spans, ordinal, ids))
            sizes = [size + len(text) + (len(window) > 1) for size, text in zip(sizes, texts, strict=True)]
        if window:
            yield tuple(window)


def _extent(blocks):
    return tuple((start, end) for (start, _), (_, end) in zip(blocks[0].spans, blocks[-1].spans, strict=True))


def _row(file, location, langs, blocks, texts, detail, work, order, whole):
    if order == (1, 0):
        langs, texts = langs[::-1], texts[::-1]
        blocks = tuple(Block(block.texts[::-1], block.spans[::-1], block.key, block.ids[::-1]) for block in blocks)
    roles = ("source_publication", "human_translation") if order else ("released_side", "released_side")
    unit = Unit(langs, roles, texts, "full_document" if whole else "excerpt", "opus_ces_sentence_links",
                blocks, work, detail, not whole and len(blocks) > 1)
    result = record(file, location, unit)
    if result is None:
        return None
    row, _ = result
    # Older Base counting recognizes bare CJK tags only; keep the actual script tags on the row.
    if all(lang.split("-", 1)[0] in CJK for lang in langs):
        side = langs.index(min(langs))
        length = count_units(texts[side], "cjk_units")
        row["length"] = {"side": langs[side], "unit": "cjk_units", "count": length}
        row["tier"] = tier_for(length)
    if order is None:
        row["split"] = "quarantine"
    return row


class _Seen:
    def __init__(self):
        self.ids = set()
        self.extents = {}
        self.versions = {}

    def observe(self, ident, keys, extent):
        if ident in self.ids:
            return "duplicate_content"
        insertions = []
        for (member, publication), (start, end) in zip(keys, extent, strict=True):
            if publication and self.versions.get(publication, member) != member:
                return "conflicting_publication_member"
            intervals = self.extents.setdefault(member, [])
            index = bisect_left(intervals, (start,))
            if ((index and intervals[index - 1][1] > start)
                    or (index < len(intervals) and intervals[index][0] < end)):
                return "overlapping_publication"
            insertions.append((intervals, index, (start, end)))
        self.ids.add(ident)
        for intervals, index, span in insertions:
            intervals.insert(index, span)
        self.versions.update((publication, member) for member, publication in keys if publication)
        return None


def _credits(pub):
    return {
        "language": pub.language, "canonical_url": pub.canonical_url, "authors": list(pub.authors),
        "translators": list(pub.translators), "published_at": pub.published_at,
    }


def _lane(cache, file, pair, archives, stats, reviews, pinned, holdouts, cap, include_staged):
    codes = tuple(pair.split("-"))
    langs = tuple(gv.LANGUAGES[code] for code in codes)
    eligible_seen, staging_keys = _Seen(), set()
    with closing(gv.link_groups(cache / file.path, all_links=True)) as groups:
        for ordinal, attrs, links in groups:
            if cap is not None and ordinal >= cap:
                stats["group_cap_truncated"] = True
                break
            stats["groups"] += 1
            if links is None or attrs.get("targType", "s") != "s":
                stats["group_issues"]["malformed_link_group"] += 1
                continue
            stats["links"] += len(links)
            if not links:
                stats["group_issues"]["empty_link_group"] += 1
                continue
            try:
                members = tuple(gv.member_name(attrs.get(attr), code)
                                for attr, code in zip(("fromDoc", "toDoc"), codes, strict=True))
                articles = tuple(gv.read_article(archives[code], member, english=False,
                                                 counts=stats["reads"], retain_content=True)
                                 for code, member in zip(codes, members, strict=True))
            except gv.PilotError as exc:
                stats["group_issues"][str(exc)] += 1
                continue
            except (*PAIR_READ_ERRORS, ValueError, RuntimeError) as exc:
                stats["group_issues"][f"unreadable_article_{type(exc).__name__}"] += 1
                continue
            stats["readable_groups"] += 1
            urls = tuple(map(_released_url, articles))
            released = [{"language": lang, "archive": f"raw/{code}.zip", "member": member,
                         "urls": article.metadata.get("URL", []), "authors": article.metadata.get("AUTHOR", []),
                         "translators": article.metadata.get("TRANSLATOR", [])}
                        for lang, code, member, article in zip(langs, codes, members, articles, strict=True)]
            keys = tuple((member, (lang, url) if url else None)
                         for lang, member, url in zip(langs, members, urls, strict=True))
            for blocks in _windows(links, articles, stats["link_issues"]):
                texts, extent = blocks_text(blocks), _extent(blocks)
                if texts[0].casefold() == texts[1].casefold():
                    stats["candidate_issues"]["identical_sides"] += 1
                    continue
                whole = all(span == (0, len(article.sizes)) for span, article in zip(extent, articles, strict=True))
                location = {"link_group": ordinal, "from_member": members[0], "to_member": members[1]}
                # Bind review to the two publications, exact linked spans and normalized text.
                review_key = fingerprint((gv.VERSION, file.path, members, extent, texts))
                review = reviews.get(review_key)
                order, reason = _review_order(review, langs, urls, pinned)
                work = _story_key(review.work_url) if order else None
                detail = {
                    "review_key": review_key, "eligibility": reason, "opus_pair": pair,
                    "released_publications_in_opus_order": released, "rights_policy": RIGHTS_POLICY,
                    "text_changes": "Aligned extract; sentences joined with spaces; NFC and collapsed whitespace.",
                }
                if order:
                    detail.update({
                        "canonical_work_url": review.work_url, "source_publication": _credits(review.source),
                        "target_publication": _credits(review.target), "translation_direction": "verified",
                        "human_provenance": "verified", "license": "CC-BY-3.0", "license_url": LICENSE,
                        "direction_evidence_sha256": sha256(review.direction_evidence.encode("utf-8")).hexdigest(),
                        "human_evidence_sha256": sha256(review.human_evidence.encode("utf-8")).hexdigest(),
                        "rights_evidence_sha256": sha256(review.rights_evidence.encode("utf-8")).hexdigest(),
                    })
                row = _row(file, location, langs, blocks, texts, detail, work, order, whole)
                if row is None or row["length"]["count"] < MIN_LENGTH:
                    stats["candidate_issues"]["below_min_length"] += 1
                    continue
                if order:
                    duplicate = eligible_seen.observe(row["id"], keys, extent)
                else:
                    duplicate = "duplicate_occurrence" if review_key in staging_keys else None
                    staging_keys.add(review_key)
                if duplicate:
                    stats["candidate_issues"][duplicate] += 1
                    continue
                if order and row["provenance"]["work_fingerprint"] in holdouts:
                    stats["candidate_issues"]["holdout_work"] += 1
                    continue
                stats["eligibility"][reason] += 1
                tier = stats["tiers"][row["tier"]]
                state = "eligible" if order else "quarantined"
                tier[f"{state}_{row['origin']}"] += 1
                tier[f"{state}_{'merged' if row['merged'] else 'native'}"] += 1
                if row["length"]["count"] >= 3000:
                    stats["ge_3000_by_unit"][row["length"]["unit"]] += 1
                if (order is None) == include_staged:
                    stats["emitted"] += 1
                    yield row


def iter_candidates(cache, receipt, *, pairs=None, fetch=False, expected_sha256=None,
                    reviews=None, holdout_work_fingerprints=(), max_groups_per_pair=None, include_staged=False):
    """Yield Base-contract rows; require both `complete` and `full_scan` before append.

    `pairs` takes OPUS lane names, default all 36; an optional group cap processes
    a prefix per lane (not a yield estimate). Pass the previous receipt's object
    SHA-256s as `expected_sha256` (name → digest) to enforce content pins.
    `reviews` maps `source_detail.review_key` to independent ExcerptReview
    records. With no reviews or hashes no train rows are emitted. Opt-in
    `include_staged` switches the stream to private quarantine rows only.
    `complete` verifies consumption of the requested scope; `full_scan` verifies
    every selected lane reached EOF. Stage and append into different destinations;
    never append a capped prefix, partial or failed stream, and enforce existing
    row/holdout checks at append time.
    """
    receipt.clear()
    receipt.update(complete=False, full_scan=False)
    pairs = tuple(LINK_BYTES if pairs is None else pairs)
    if not pairs or len(set(pairs)) != len(pairs) or any(pair not in LINK_BYTES for pair in pairs):
        raise ValueError("expected distinct pinned OPUS lanes")
    if max_groups_per_pair is not None and (type(max_groups_per_pair) is not int or max_groups_per_pair < 1):
        raise ValueError("group cap must be a positive integer")
    codes = sorted({code for pair in pairs for code in pair.split("-")})
    objects = ({f"raw/{code}.zip": gv.RAW_BYTES[code] for code in codes}
               | {f"xml/{pair}.xml.gz": LINK_BYTES[pair] for pair in pairs})
    cache = Path(cache)
    receipt.update({
        "schema_version": 1, "source": SOURCE, "release": gv.VERSION,
        "opus_inventory": OPUS_INVENTORY, "rights_policy": RIGHTS_POLICY, "lingua_policy": LINGUA_POLICY,
        "opus_language_tags": {code: gv.LANGUAGES[code] for code in codes},
        "input_limits": {"article_xml_bytes": gv.MAX_ARTICLE_BYTES, "link_xml_bytes": gv.MAX_LINK_XML_BYTES,
                         "links_per_group": gv.MAX_LINKS_PER_GROUP},
        "min_length": MIN_LENGTH, "max_side_chars": MAX_SIDE_CHARS, "max_groups_per_pair": max_groups_per_pair,
        "include_staged": include_staged, "pairs": {},
    })
    inputs = receipt["inputs"] = gv.catalog(cache, fetch=fetch, objects=objects)
    if expected_sha256 is not None and any(
        expected_sha256.get(name) != item["sha256"] for name, item in inputs.items()
    ):
        raise gv.PilotError("Global Voices content pin mismatch")
    pinned = receipt["content_pins_verified"] = expected_sha256 is not None
    holdouts = frozenset(holdout_work_fingerprints)
    digest, emitted = sha256(), 0
    with ExitStack() as stack:
        archives = {code: stack.enter_context(gv.ArticleArchive(cache / f"raw/{code}.zip")) for code in codes}
        for pair in pairs:
            normalized = "-".join(pair_order(tuple(gv.LANGUAGES[code] for code in pair.split("-"))))
            stats = receipt["pairs"][normalized] = {
                "opus_pair": pair, "groups": 0, "links": 0, "readable_groups": 0, "emitted": 0,
                "group_cap_truncated": False, "fully_scanned": False, "reads": Counter(), "group_issues": Counter(),
                "link_issues": Counter(), "candidate_issues": Counter(), "eligibility": Counter(),
                "tiers": {tier: Counter() for tier in ("short", "medium", "long")}, "ge_3000_by_unit": Counter(),
            }
            try:
                for row in _lane(cache, _File(f"xml/{pair}.xml.gz"), pair, archives, stats, reviews or {}, pinned,
                                 holdouts, max_groups_per_pair, include_staged):
                    digest.update((encode(row) + "\n").encode("utf-8"))
                    emitted += 1
                    yield row
            except (gv.PilotError, *PAIR_READ_ERRORS) as exc:
                stats["error"] = str(exc) if isinstance(exc, gv.PilotError) else type(exc).__name__
                raise gv.PilotError(f"{pair}: {stats['error']}") from None
            stats["fully_scanned"] = not stats["group_cap_truncated"]
    receipt.update(complete=True, full_scan=all(stats["fully_scanned"] for stats in receipt["pairs"].values()),
                   emitted_rows=emitted, emitted_sha256=digest.hexdigest())
