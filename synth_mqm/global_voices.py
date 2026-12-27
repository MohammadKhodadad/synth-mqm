"""Bounded, aggregate-only pilot for the OPUS GlobalVoices v2018q4 release."""

import argparse
import gzip
import hashlib
import json
import os
import re
import stat
import sys
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener
from xml.parsers import expat

VERSION = "v2018q4"
BASE = f"https://object.pouta.csc.fi/OPUS-GlobalVoices/{VERSION}/"
LANGUAGES = {
    "en": "en", "de": "de", "es": "es", "fr": "fr", "jp": "ja",
    "pt": "pt", "ru": "ru", "zhs": "zh-Hans", "zht": "zh-Hant",
}
RAW_BYTES = {
    "en": 115069300, "de": 7316324, "es": 80028192, "fr": 37776586, "jp": 6383403,
    "pt": 12177926, "ru": 18252479, "zhs": 14277544, "zht": 15144914,
}
LINK_BYTES = {
    "de-en": 395823, "en-es": 4082911, "en-fr": 1693015, "en-jp": 318984,
    "en-pt": 550901, "en-ru": 725897, "en-zhs": 742638, "en-zht": 797931,
}
OBJECTS = {**{f"raw/{lang}.zip": size for lang, size in RAW_BYTES.items()},
           **{f"xml/{pair}.xml.gz": size for pair, size in LINK_BYTES.items()}}
MAX_SAMPLE = 1000
DEFAULT_SEED = 1729
MAX_ARTICLE_BYTES = 8 * 1024**2
MAX_LINK_XML_BYTES = 256 * 1024**2
MAX_LINKS_PER_GROUP = 20_000
THRESHOLDS = (1000, 3000)
WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"
RIGHTS = (
    "Global Voices states CC BY 3.0 for its own content unless otherwise noted; verify "
    "per-work authors, translators, source links, exceptions, and third-party material "
    "before any redistribution or training. OPUS links and counts do not establish "
    "translation direction, human provenance, alignment quality, or reuse permission."
)


class PilotError(Exception):
    """An error whose message is safe to include in aggregate output."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def pinned_file(path, size):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size != size:
        raise PilotError("not a regular file of the pinned size")


def private_dir(path, create=False):
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise PilotError("cache must be a real directory")
    if os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077):
        raise PilotError("cache directories must be user-owned with no group/other access")


def download(url, destination, size):
    partial = destination.with_suffix(destination.suffix + ".part")
    # Exclusive creation avoids interleaving simultaneous fetches.
    with partial.open("xb") as out:
        try:
            opener = build_opener(NoRedirect)
            with opener.open(url, timeout=60) as src:
                if src.status != 200 or src.headers.get("Content-Length") != str(size):
                    raise PilotError("response does not match the pinned size")
                remaining = size
                while remaining:
                    chunk = src.read(min(1024**2, remaining))
                    if not chunk:
                        raise PilotError("truncated response")
                    out.write(chunk)
                    remaining -= len(chunk)
                if src.read(1):
                    raise PilotError("response exceeds pinned size")
        except BaseException:
            out.close()
            partial.unlink()
            raise
    partial.replace(destination)


def catalog(cache, *, fetch=False, objects=None):
    private_dir(cache, create=fetch)
    for kind in ("raw", "xml"):
        private_dir(cache / kind, create=fetch)
    results = {}
    for name, size in (OBJECTS if objects is None else objects).items():
        path = cache / name
        try:
            if fetch and not path.exists() and not path.is_symlink():
                download(BASE + name, path, size)
            pinned_file(path, size)
            digest = hashlib.sha256()
            hashed = 0
            with path.open("rb") as src:
                while chunk := src.read(1024**2):
                    digest.update(chunk)
                    hashed += len(chunk)
            if hashed != size:
                raise PilotError("cache object changed during hashing")
            results[name] = {"url": BASE + name, "bytes": hashed, "sha256": digest.hexdigest()}
        except (PilotError, OSError) as exc:
            reason = str(exc) if isinstance(exc, PilotError) else type(exc).__name__
            raise PilotError(f"{name}: {reason}") from None
    return results


def tag(element):
    return element.tag.rsplit("}", 1)[-1]


def qualified_name(name):
    return "{" + name if "}" in name else name


def refuse_internal_subset(_name, _system_id, _public_id, has_internal_subset):
    if has_internal_subset:
        raise PilotError("xml_internal_subset_not_allowed")


class CheckedXML:
    """Use Expat's parsed DTD boundary, never loading an external subset."""

    def __init__(self, events=None):
        tree = self.tree = ET.TreeBuilder()
        self.parser = expat.ParserCreate(namespace_separator="}")

        def start(name, attrs):
            element = tree.start(
                qualified_name(name), {qualified_name(key): value for key, value in attrs.items()}
            )
            if events is not None:
                events.append(("start", element))

        def end(name):
            element = tree.end(qualified_name(name))
            if events is not None:
                events.append(("end", element))

        self.parser.StartElementHandler = start
        self.parser.EndElementHandler = end
        self.parser.CharacterDataHandler = self.tree.data
        self.parser.StartDoctypeDeclHandler = refuse_internal_subset
        self.parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
        self.parser.ExternalEntityRefHandler = lambda *_: 0

    def parse(self, data, *, final=False):
        try:
            self.parser.Parse(data, final)
        except (LookupError, ValueError):
            raise PilotError("unsupported_xml_encoding") from None
        except expat.ExpatError:
            raise ET.ParseError("malformed XML") from None
        return self.tree.close() if final else None


class LimitedXML:
    def __init__(self, stream, limit):
        self.stream = stream
        self.remaining = limit

    def read(self, size):
        data = self.stream.read(min(size, self.remaining + 1))
        self.remaining -= len(data)
        if self.remaining < 0:
            raise PilotError("alignment XML exceeds byte limit")
        return data


def xml_events(stream):
    events = []
    parser = CheckedXML(events)
    while chunk := stream.read(64 * 1024):
        parser.parse(chunk)
        yield from events
        events.clear()
    parser.parse(b"", final=True)
    yield from events


def link_groups(path, selected=None, *, all_links=False):
    """Read the complete link file, retaining links only for selected group ordinals."""
    with gzip.open(path, "rb") as stream:
        nodes = []
        ordinal = -1
        links = None
        malformed = False
        for event, node in xml_events(LimitedXML(stream, MAX_LINK_XML_BYTES)):
            if event == "start":
                nodes.append(node)
                depth = len(nodes)
                if (depth == 1 and tag(node) != "cesAlign") or (
                    depth == 2 and tag(node) != "linkGrp"
                ):
                    raise PilotError("unexpected alignment XML structure")
                if depth == 2:
                    ordinal += 1
                    links = [] if all_links or (selected is not None and ordinal in selected) else None
                    malformed = False
                elif links is not None and (
                    depth > 3 or (depth == 3 and tag(node) != "link")
                ):
                    malformed = True
                continue
            depth = len(nodes)
            if depth == 3 and links is not None:
                if len(links) == MAX_LINKS_PER_GROUP:
                    malformed = True
                elif tag(node) == "link":
                    links.append(node.get("xtargets"))
            if depth == 2:
                yield ordinal, dict(node.attrib), None if malformed else links
            if depth > 1:
                nodes[-2].remove(node)
            nodes.pop()


def sample_ordinals(total, limit, seed, pair):
    """Take one ordinal from each equal-width stratum of the full link file."""
    strata = min(limit, total)
    picks = set()
    for i in range(strata):
        start, end = i * total // strata, (i + 1) * total // strata
        salt = hashlib.sha256(f"{seed}:{pair}:{i}".encode()).digest()
        picks.add(start + int.from_bytes(salt, "big") % (end - start))
    return picks


def member_name(reference, language):
    # Release paths are language/filename.xml.gz, while raw ZIP members are plain XML.
    if not reference or "\\" in reference or any(ord(c) < 32 for c in reference):
        raise PilotError("invalid_document_reference")
    parts = reference.split("/")
    if (len(parts) != 2 or parts[0] != language
            or not parts[1].endswith(".xml.gz") or len(parts[1]) == len(".xml.gz")):
        raise PilotError("invalid_document_reference")
    return "GlobalVoices/raw/" + reference[:-3]


def work_key(raw_url):
    try:
        url = urlsplit(raw_url.strip())
    except ValueError:
        return None
    if (url.scheme not in {"http", "https"}
            or url.netloc.lower() not in {"globalvoices.org", "www.globalvoices.org",
                                         "globalvoicesonline.org", "www.globalvoicesonline.org"}
            or not url.path.strip("/")):
        return None
    return url.path.rstrip("/")


@dataclass
class Article:
    positions: dict
    sizes: list
    key: str | None = None
    sentences: list | None = None
    metadata: dict | None = None


def parse_article(data, *, english, retain_content=False):
    root = CheckedXML().parse(data, final=True)
    if tag(root) != "document":
        raise PilotError("unexpected_article_root")
    keys = {work_key("".join(elem.itertext())) for elem in root if tag(elem) == "URL"} if english else set()
    key = next(iter(keys)) if len(keys) == 1 else None
    positions, sizes = {}, []
    sentences = [] if retain_content else None
    for node in root.iter():
        if tag(node) != "s":
            continue
        if any(tag(child) in {"s", "w"} for child in node.iter() if child is not node):
            raise PilotError("nested_sentence_or_tokenized_article")
        ident, xml_id = node.get("id"), node.get(XML_ID)
        if ident is not None and xml_id is not None and ident != xml_id:
            raise PilotError("conflicting_sentence_ids")
        ident = ident or xml_id
        if not ident or ident.split() != [ident] or ";" in ident or ident in positions:
            raise PilotError("invalid_or_duplicate_sentence_id")
        positions[ident] = len(sizes)
        text = "".join(node.itertext())
        if sentences is not None:
            sentences.append(text)
        sizes.append(len(WORD.findall(text)) if english else sum(c.isalnum() for c in text))
    if not sizes or not any(sizes):
        raise PilotError("empty_article")
    metadata = None
    if retain_content:
        metadata = {}
        for node in root:
            name = tag(node)
            if name in {"URL", "AUTHOR", "TRANSLATOR"}:
                value = (node.get("name") if name != "URL" else None) or "".join(node.itertext())
                if value.strip():
                    metadata.setdefault(name, []).append(value.strip())
    return Article(positions, sizes, key, sentences, metadata)


def read_article(archive, member, *, english, counts, retain_content=False):
    if member in archive.duplicates:
        raise PilotError("duplicate_zip_member")
    try:
        info = archive.getinfo(member)
    except KeyError:
        raise PilotError("missing_zip_member") from None
    if info.file_size > MAX_ARTICLE_BYTES:
        raise PilotError("article_byte_limit")
    counts["member_reads_attempted"] += 1
    with archive.open(info) as src:
        data = src.read(MAX_ARTICLE_BYTES + 1)
    counts["member_reads_complete"] += 1
    counts["member_zip_payload_bytes_read"] += info.compress_size
    counts["member_xml_bytes_read"] += len(data)
    return parse_article(data, english=english, retain_content=retain_content)


def contiguous_ids(ids, article):
    try:
        positions = [article.positions[ident] for ident in ids]
    except KeyError:
        raise PilotError("unknown_sentence_id") from None
    first, last = positions[0], positions[-1]
    if positions != list(range(first, first + len(positions))):
        raise PilotError("noncontiguous_or_unordered_ids")
    if any(not article.sizes[pos] for pos in positions):
        raise PilotError("empty_sentence")
    return first, last + 1


@dataclass(frozen=True)
class Block:
    en: int
    target: int
    words: int
    chars: int

    def lengths(self):
        return self.en, self.target, self.words, self.chars


def aligned_runs(links, left_article, right_article, *, issues):
    """Separate broken runs; reject the entire document alignment on overlap/crossing."""
    runs, run = [], []
    previous_end = None
    crossing = False

    def close():
        nonlocal run
        if run:
            runs.append(run)
            run = []

    for ordinal, link in enumerate(links):
        try:
            if link is None or link.count(";") != 1:
                raise PilotError("invalid_xtargets")
            left, right = (side.split() for side in link.split(";"))
            if not left or not right:
                raise PilotError("one_sided_or_empty_link")
            a0, a1 = contiguous_ids(left, left_article)
            b0, b1 = contiguous_ids(right, right_article)
        except PilotError as exc:
            issues[str(exc)] += 1
            close()
            continue
        start, end = (a0, b0), (a1, b1)
        if previous_end is not None and (a0 < previous_end[0] or b0 < previous_end[1]):
            issues["overlap_or_crossing"] += 1
            crossing = True
            close()
            continue
        if run and start != previous_end:
            issues["forward_gap"] += 1
            close()
        previous_end = end
        run.append((ordinal, ((a0, a1), (b0, b1)), (tuple(left), tuple(right))))
    close()
    return [] if crossing else runs


def block_metrics(links, english, target, *, en_first, issues):
    articles = (english, target) if en_first else (target, english)
    blocks = []
    for run in aligned_runs(links, *articles, issues=issues):
        spans = [(start, end) for (start, _), (_, end) in zip(run[0][1], run[-1][1], strict=True)]
        (e0, e1), (t0, t1) = spans if en_first else reversed(spans)
        blocks.append(Block(e1 - e0, t1 - t0, sum(english.sizes[e0:e1]), sum(target.sizes[t0:t1])))
    return blocks


def heavy(block, totals):
    return all(value * 10 >= total * 9 for value, total in zip(block.lengths(), totals, strict=True))


METRICS = ("english_sentences", "target_sentences", "english_words", "target_alnum_characters")


def measure(archive_en, archive_target, groups, *, source, destination, total, limit, seed):
    counts, problems, links_issues = Counter(), Counter(), Counter()
    candidates = Counter()
    known = {f"{kind}_{n}": set() for kind in ("whole", "contiguous") for n in THRESHOLDS}
    missing_key = Counter()
    totals = [0] * len(METRICS)
    aligned = [0] * len(METRICS)
    en_first = source == "en"
    for _, attributes, links in groups:
        counts["sampled_link_groups"] += 1
        if links is None or attributes.get("targType", "s") != "s":
            problems["malformed_link_group"] += 1
            continue
        counts["sampled_link_entries"] += len(links)
        if not links:
            problems["empty_link_group"] += 1
        try:
            left = member_name(attributes.get("fromDoc"), source)
            right = member_name(attributes.get("toDoc"), destination)
        except PilotError:
            problems["invalid_document_reference"] += 1
            continue
        en_member, target_member = (left, right) if en_first else (right, left)
        articles = []
        for side, archive, name, english in (
            ("english", archive_en, en_member, True),
            ("target", archive_target, target_member, False),
        ):
            try:
                articles.append(read_article(archive, name, english=english, counts=counts))
            except PilotError as exc:
                problems[f"{side}_{exc}"] += 1
            except (ET.ParseError, OSError, zipfile.BadZipFile, zlib.error, EOFError, ValueError,
                    RuntimeError) as exc:
                problems[f"{side}_unreadable_article_{type(exc).__name__}"] += 1
        if len(articles) != 2:
            continue
        english, target = articles
        articles.clear()
        key = english.key
        counts["groups_with_two_readable_articles"] += 1
        if not key:
            counts["readable_pairs_without_english_work_key"] += 1
        doc_totals = len(english.sizes), len(target.sizes), sum(english.sizes), sum(target.sizes)
        blocks = block_metrics(links, english, target, en_first=en_first, issues=links_issues)
        del english, target
        for i, value in enumerate(doc_totals):
            totals[i] += value
        for block in blocks:
            for i, value in enumerate(block.lengths()):
                aligned[i] += value
        if not blocks:
            counts["readable_pairs_without_accepted_block"] += 1
            continue
        counts["readable_pairs_with_accepted_block"] += 1
        longest = max(block.words for block in blocks)
        is_whole = any(heavy(block, doc_totals) for block in blocks)
        counts["heavily_aligned_article_pairs"] += is_whole
        for n in THRESHOLDS:
            for kind, qualifies in (("whole", is_whole and doc_totals[2] >= n),
                                    ("contiguous", longest >= n)):
                if qualifies:
                    metric = f"{kind}_{n}"
                    candidates[metric] += 1
                    if key:
                        known[metric].add(key)
                    else:
                        missing_key[metric] += 1
    counts["groups_without_two_readable_articles"] = (
        counts["sampled_link_groups"] - counts["groups_with_two_readable_articles"]
    )
    by_threshold = {
        metric: {
            "candidate_link_groups": candidates[metric],
            "unique_english_works": len(keys),
            "candidate_link_groups_without_english_work_key": missing_key[metric],
        }
        for metric, keys in known.items()
    }
    return {
        "opus_from": source, "opus_to": destination,
        "english_linked_target": LANGUAGES[destination if en_first else source],
        "sample_seed": seed, "sample_limit": limit, "link_groups_in_release_file": total,
        "read_counts": {key: counts[key] for key in (
            "sampled_link_groups", "sampled_link_entries", "member_reads_attempted",
            "member_reads_complete", "member_zip_payload_bytes_read", "member_xml_bytes_read",
            "groups_without_two_readable_articles", "groups_with_two_readable_articles",
            "readable_pairs_without_english_work_key", "readable_pairs_without_accepted_block",
            "readable_pairs_with_accepted_block", "heavily_aligned_article_pairs",
        )},
        "group_and_article_issues": dict(problems), "link_issues": dict(links_issues),
        "pooled_coverage": {
            metric: {"aligned": aligned[i], "total": totals[i],
                     "fraction": round(aligned[i] / totals[i], 6) if totals[i] else None}
            for i, metric in enumerate(METRICS)
        },
        "thresholds": by_threshold,
    }, known


class ArticleArchive(zipfile.ZipFile):
    def __init__(self, path):
        super().__init__(path, "r")
        self.duplicates = {name for name, count in Counter(self.namelist()).items() if count > 1}


def analyze(cache, inputs, limit, seed):
    pairs, union = {}, {}
    with ArticleArchive(cache / "raw/en.zip") as english:
        for pair in LINK_BYTES:
            path = cache / f"xml/{pair}.xml.gz"
            source, destination = pair.split("-")
            target = destination if source == "en" else source
            try:
                total = sum(1 for _ in link_groups(path))
                chosen = sample_ordinals(total, limit, seed, pair)
                selected = (g for g in link_groups(path, chosen) if g[0] in chosen)
                with ArticleArchive(cache / f"raw/{target}.zip") as target_zip:
                    result, works = measure(
                        english, target_zip, selected, source=source, destination=destination,
                        total=total, limit=limit, seed=seed,
                    )
                if result["read_counts"]["sampled_link_groups"] != len(chosen):
                    raise PilotError("alignment sample changed between passes")
                pairs[pair] = {"status": "ok", "alignment_full_passes": 2,
                               "alignment_gzip_bytes_per_full_pass": inputs[f"xml/{pair}.xml.gz"]["bytes"],
                               **result}
                for metric, keys in works.items():
                    union.setdefault(metric, set()).update(keys)
            except (PilotError, ET.ParseError, OSError, zipfile.BadZipFile, zlib.error, EOFError) as exc:
                pairs[pair] = {
                    "status": "unreadable_input",
                    "error_type": str(exc) if isinstance(exc, PilotError) else type(exc).__name__,
                }
    return {
        "schema_version": 1, "corpus": "OPUS GlobalVoices", "version": VERSION,
        "language_codes": LANGUAGES, "rights_and_lineage": RIGHTS, "inputs": inputs,
        "sample": {"max_groups_per_pair": limit, "seed": seed, "method": "sha256_uniform_strata"},
        "pairs": pairs,
        "unique_english_works_across_readable_pairs": {
            f"{kind}_{n}": len(union.get(f"{kind}_{n}", ()))
            for kind in ("whole", "contiguous") for n in THRESHOLDS
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true", help="allow downloads from the pinned OPUS host")
    parser.add_argument("--sample-per-pair", type=int, default=MAX_SAMPLE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    if not 1 <= args.sample_per_pair <= MAX_SAMPLE:
        parser.error(f"--sample-per-pair must be between 1 and {MAX_SAMPLE}")
    try:
        inputs = catalog(args.cache_dir, fetch=args.fetch)
        report = analyze(args.cache_dir, inputs, args.sample_per_pair, args.seed)
    except (PilotError, OSError, zipfile.BadZipFile, zlib.error, EOFError) as exc:
        reason = str(exc) if isinstance(exc, PilotError) else type(exc).__name__
        print(f"Global Voices pilot: {reason}", file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True, indent=2))
    return int(any(pair["status"] != "ok" for pair in report["pairs"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
