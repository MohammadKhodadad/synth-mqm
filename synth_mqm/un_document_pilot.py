"""Bounded audit of UN Parallel Corpus v1.0 TEI and OPUS-distributed alignments."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import stat
import sys
import unicodedata
import zipfile
import zlib
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from xml.etree import ElementTree as ET

BASE = "https://object.pouta.csc.fi/OPUS-UNPC/v1.0/"
PAIRS = ("en-zh", "en-ru", "ru-zh")
LANGUAGES = ("en", "ru", "zh")
UNITS = {"en": "words", "ru": "words", "zh": "Han characters"}
LIMIT = 30
PREFIX = 512 * 1024
XML_LIMIT = 2 * 1024**2
LINK_XML_LIMIT = 8 * 1024**2
ZIP_MEMBER_LIMIT = 256 * 1024
READ_LIMIT = 24 * 1024**2
TOTAL_LIMIT = 96 * 1024**2
THRESHOLDS = (1000, 3000)
DOCTYPE = '<!DOCTYPE cesAlign PUBLIC "-//CES//DTD XML cesAlign//EN" "">'
WORD = re.compile(r"[^\W_]+(?:[-’'][^\W_]+)*")
HAN = re.compile(r"[\u3007\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
                 r"\U00020000-\U0002ee5f\U0002f800-\U0002fa1f\U00030000-\U000323af]")
PATH = re.compile(r"(en|ru|zh)/([0-9]{4}/(?:[A-Za-z0-9_.,()+~%@=-]+/)*[A-Za-z0-9_.,()+~%@=-]+\.xml)\.gz")
SENTENCE_ID = re.compile(r"[0-9]+:[0-9]+")


class PilotError(Exception):
    """An aggregate-safe failure code."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Returning None sends the response to urllib's error handler without reading its body.
        return None


HTTP = build_opener(NoRedirect())


@dataclass(frozen=True)
class Asset:
    size: int
    etag: str


ASSETS = {
    "raw/en.zip": Asset(1869258967, "2f7ed1f39933c7fd82964289bfa3061e"),
    "raw/ru.zip": Asset(2154666538, "8e1671b1e5fb18537007275387fc1806"),
    "raw/zh.zip": Asset(1146951769, "da9c13eb4faf3b7e7882b4e5121597f4"),
    "xml/en-zh.xml.gz": Asset(171171551, "355a74e56881defe78eb8a20454603be"),
    "xml/en-ru.xml.gz": Asset(240053736, "6a69228c47fb0d0dec9d6836f637c24d"),
    "xml/ru-zh.xml.gz": Asset(178478815, "96f842842096babfbb9fe4ffda527e64"),
}


class RangeCache:
    def __init__(self, directory: Path, fetch: bool):
        self.directory = directory
        self.fetch = fetch
        self.total = 0
        self.observed: dict[str, dict[tuple[int, int], str]] = {}
        if fetch:
            directory.mkdir(mode=0o700)
        check_private(directory, directory=True)

    def read(self, key: str, start: int, length: int) -> bytes:
        if not length:
            return b""
        asset = ASSETS[key]
        if not (0 < length <= READ_LIMIT and 0 <= start <= asset.size - length):
            raise PilotError("input_range_out_of_bounds")
        records = self.observed.setdefault(key, {})
        interval = (start, length)
        path = self.directory / f"{asset.etag}.{start}.{length}.range"
        if interval not in records and self.total + length > TOTAL_LIMIT:
            raise PilotError("input_byte_budget_exhausted")
        if self.fetch and interval not in records:
            data = fetch_range(key, asset, start, length)
            digest = hashlib.sha256(data).digest()
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
                file.write(digest)
                file.write(data)
        else:
            check_private(path)
            with path.open("rb") as file:
                expected = file.read(32)
                data = file.read(length + 1)
            digest = hashlib.sha256(data).digest()
            if len(data) != length or digest != expected or (
                interval in records and digest.hex() != records[interval]
            ):
                raise PilotError("cached_range_integrity_failure")
        if interval not in records:
            records[interval] = digest.hex()
            self.total += length
        return data

    def report(self) -> dict:
        return {
            key: {
                "object_bytes": ASSETS[key].size,
                "etag": ASSETS[key].etag,
                "range_count": len(records),
                "range_bytes": sum(length for _, length in records),
                "ranges_sha256": hashlib.sha256(
                    "".join(f"{start}:{length}:{sha256}\n" for (start, length), sha256 in sorted(records.items())).encode()
                ).hexdigest(),
            }
            for key, records in sorted(self.observed.items())
        }


def check_private(path: Path, *, directory: bool = False) -> None:
    try:
        st = path.lstat()
    except FileNotFoundError:
        raise PilotError("required_cache_missing") from None
    if not (stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode)):
        raise PilotError("wrong_cache_type")
    if os.name == "posix" and (st.st_uid != os.getuid() or st.st_mode & 0o077):
        raise PilotError("cache_must_be_private_and_user_owned")


def fetch_range(key: str, asset: Asset, start: int, length: int) -> bytes:
    end = start + length - 1
    url = BASE + key
    tag = f'"{asset.etag}"'
    request = Request(url, headers={"Range": f"bytes={start}-{end}", "If-Match": tag, "Accept-Encoding": "identity"})
    try:
        with HTTP.open(request, timeout=30) as response:
            if (
                response.status != 206
                or response.geturl() != url
                or response.headers.get("ETag") != tag
                or response.headers.get("Content-Range") != f"bytes {start}-{end}/{asset.size}"
                or response.headers.get("Content-Length") != str(length)
                or response.headers.get("Content-Encoding", "identity") != "identity"
            ):
                raise PilotError("unexpected_range_response")
            data = response.read(length + 1)
    except HTTPError as exc:
        exc.close()
        raise PilotError("range_request_failed") from None
    except (URLError, TimeoutError):
        raise PilotError("range_request_failed") from None
    if len(data) != length:
        raise PilotError("range_size_mismatch")
    return data


class RangeZip(io.RawIOBase):
    """Seekable facade: zipfile reads the index plus only selected members."""

    def __init__(self, cache: RangeCache, key: str):
        self.cache = cache
        self.key = key
        self.size = ASSETS[key].size
        self.pos = 0

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self.pos, os.SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise OSError("negative ZIP seek")
        self.pos = base + offset
        return self.pos

    def seekable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        remaining = max(0, self.size - self.pos)
        length = remaining if size < 0 else min(size, remaining)
        data = self.cache.read(self.key, self.pos, length)
        self.pos += len(data)
        return data


@dataclass(frozen=True)
class Link:
    ids: tuple[tuple[str, ...], tuple[str, ...]]
    score: float


@dataclass(frozen=True)
class Group:
    path: str
    links: tuple[Link, ...] | None


@dataclass(frozen=True)
class Document:
    symbol: str
    date: str
    job: str
    sentences: dict[str, int]
    counts: tuple[int | None, ...]
    digest: str


def safe_xml(data: bytes, *, prefix: bool = False, allow_doctype: bool = False) -> str:
    # A prefix may end mid UTF-8 character, but corruption anywhere else is rejected.
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        if not prefix or exc.end != len(data) or exc.reason != "unexpected end of data":
            raise PilotError("invalid_xml_encoding") from None
        text = data[:exc.start].decode("utf-8-sig")
    if allow_doctype:
        text = text.replace(DOCTYPE, "", 1)
    if re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", text, re.IGNORECASE):
        raise PilotError("prohibited_xml_declaration")
    return text


def parse_links(group: ET.Element) -> tuple[Link, ...]:
    out = []
    for element in group:
        if element.tag != "link" or len(element) or (element.text or "").strip():
            raise PilotError("invalid_alignment_links")
        left, separator, right = element.get("xtargets", "").partition(";")
        ids = (tuple(left.split()), tuple(right.split()))
        if not separator or not any(ids) or element.get("type") != f"{len(ids[0])}-{len(ids[1])}":
            raise PilotError("invalid_alignment_links")
        try:
            score = float(element.get("score", ""))
        except ValueError:
            raise PilotError("invalid_alignment_links") from None
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise PilotError("invalid_alignment_links")
        out.append(Link(ids, score))
    return tuple(out)


def link_prefix(packed: bytes, pair: str, limit: int) -> tuple[list[Group], Counter]:
    decoder = zlib.decompressobj(31)
    try:
        data = decoder.decompress(packed, LINK_XML_LIMIT + 1)
    except zlib.error:
        raise PilotError("invalid_alignment_gzip") from None
    if len(data) > LINK_XML_LIMIT or decoder.unused_data:
        raise PilotError("alignment_prefix_limit_or_trailing_data")
    text = safe_xml(data, prefix=not decoder.eof, allow_doctype=True)
    parser = ET.XMLPullParser(("start", "end"))
    depth = 0
    root = None
    groups: list[Group] = []
    stats: Counter = Counter()
    langs = pair.split("-")
    for i in range(0, len(text), 16384):
        parser.feed(text[i:i + 16384])
        for event, node in parser.read_events():
            if event == "start":
                depth += 1
                if depth == 1:
                    root = node
                if depth > 3 or (depth <= 2 and node.tag != ("cesAlign" if depth == 1 else "linkGrp")):
                    raise PilotError("invalid_alignment_structure")
                continue
            if depth == 2 and root is not None:
                stats["complete_prefix_groups"] += 1
                left = PATH.fullmatch(node.get("fromDoc", ""))
                right = PATH.fullmatch(node.get("toDoc", ""))
                if (
                    not left or not right or [left[1], right[1]] != langs or left[2] != right[2]
                    or {".", ".."}.intersection(left[2].split("/"))
                ):
                    stats["invalid_or_mismatched_reference"] += 1
                elif not 1990 <= int(left[2][:4]) <= 2014:
                    stats["outside_release_years"] += 1
                elif len(groups) < limit:
                    try:
                        links = parse_links(node)
                    except PilotError:
                        links = None
                    groups.append(Group(left[2], links))
                else:
                    stats["not_selected_due_to_cap"] += 1
                root.remove(node)
            depth -= 1
    if decoder.eof:
        parser.close()
    if not groups:
        raise PilotError("no_matching_groups_in_bounded_prefix")
    return groups, stats


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def parse_document(data: bytes, lang: str, path: str) -> Document:
    root = ET.fromstring(safe_xml(data))
    pub = root.find("./teiHeader/fileDesc/publicationStmt")
    body = root.find("./text/body")
    language = root.findall("./teiHeader/profileDesc/langUsage/language")
    if (
        root.tag != "TEI.2"
        or pub is None
        or body is None
        or [node.get("ident") for node in language] != [lang]
        or (body.text or "").strip()
    ):
        raise PilotError("invalid_document")
    symbol, job, pubdate = (
        pub.findtext("idno[@type='symbol']", "").strip(),
        pub.findtext("idno[@type='jobno']", "").strip(),
        pub.findtext("date", "").strip(),
    )
    if not symbol or not job or not re.fullmatch(r"[0-9]{8}", pubdate) or pubdate[:4] != path[:4]:
        raise PilotError("invalid_document")
    try:
        date.fromisoformat(pubdate)
    except ValueError:
        raise PilotError("invalid_document") from None
    sentences: dict[str, int] = {}
    counts = []
    texts = []
    counter = HAN if lang == "zh" else WORD
    for paragraph in body:
        if paragraph.tag != "p" or (paragraph.text or "").strip() or (paragraph.tail or "").strip():
            raise PilotError("invalid_document")
        for sentence in paragraph:
            sid = sentence.get("id", "")
            if (
                sentence.tag != "s"
                or not SENTENCE_ID.fullmatch(sid)
                or sid in sentences
                or (sentence.tail or "").strip()
                or sentence.find(".//s") is not None
            ):
                raise PilotError("invalid_document")
            text = "".join(sentence.itertext())
            sentences[sid] = len(counts)
            counts.append(
                sum(1 for _ in counter.finditer(unicodedata.normalize("NFC", text)))
                if sentence.get("lang") == lang and text.strip() else None
            )
            texts.append(text)
    if not any(count is not None for count in counts):
        raise PilotError("invalid_document")
    return Document(symbol, pubdate, job, sentences, tuple(counts),
                    hashlib.sha256(normalized(" ".join(texts)).encode()).hexdigest())


def read_documents(cache: RangeCache, lang: str, paths: set[str]) -> dict[str, Document | str]:
    documents: dict[str, Document | str] = {}
    with RangeZip(cache, f"raw/{lang}.zip") as stream, zipfile.ZipFile(stream) as archive:
        selected = {f"UNPC/raw/{lang}/{path}": path for path in paths}
        seen = set()
        for info in archive.infolist():
            path = selected.get(info.filename)
            if path is None:
                continue
            if path in seen:
                documents[path] = "ambiguous_member"
                continue
            seen.add(path)
            if (
                info.is_dir() or not 0 < info.file_size <= XML_LIMIT
                or not 0 < info.compress_size <= ZIP_MEMBER_LIMIT
                or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
            ):
                documents[path] = "oversized_or_unsupported_member"
                continue
            # Read the complete selected member to enforce the ZIP CRC.
            with archive.open(info) as file:
                data = file.read(XML_LIMIT + 1)
            if len(data) != info.file_size:
                raise PilotError("unexpected_zip_member_size")
            try:
                documents[path] = parse_document(data, lang, path)
            except (PilotError, ET.ParseError):
                documents[path] = "invalid_document"
    return documents


def aligned_blocks(
    documents: tuple[Document, Document], links: tuple[Link, ...]
) -> tuple[list[tuple[int, int]], list[float], list[int], int]:
    blocks = []
    scores = []
    covered = [0, 0]
    last = [0, 0]
    current = [0, 0]
    active = False
    unusable = 0
    for link in links:
        ranges = []
        for i, (doc, ids) in enumerate(zip(documents, link.ids, strict=True)):
            if not ids:
                ranges.append(None)
                continue
            try:
                indices = tuple(doc.sentences[sid] for sid in ids)
            except KeyError:
                raise PilotError("invalid_alignment_links") from None
            start, end = indices[0], indices[-1] + 1
            if start < last[i] or any(index != start + offset for offset, index in enumerate(indices)):
                raise PilotError("invalid_alignment_links")
            ranges.append((start, end))
        left, right = ranges
        counts = None
        adjacent = False
        if left is not None and right is not None:
            adjacent = [left[0], right[0]] == last
            slices = (documents[0].counts[left[0]:left[1]], documents[1].counts[right[0]:right[1]])
            if all(None not in side for side in slices):
                counts = slices
            else:
                unusable += 1
        if active and (counts is None or not adjacent):
            blocks.append((current[0], current[1]))
            current = [0, 0]
            active = False
        for i, span in enumerate(ranges):
            if span is not None:
                last[i] = span[1]
        if counts is not None:
            active = True
            scores.append(link.score)
            for i, side in enumerate(counts):
                current[i] += sum(count for count in side if count is not None)
                covered[i] += len(side)
    if active:
        blocks.append((current[0], current[1]))
    return blocks, scores, covered, unusable


def profile_pair(pair: str, groups: list[Group], stats: Counter, documents: dict[str, dict[str, Document | str]]) -> dict:
    left_lang, right_lang = pair.split("-")
    langs = (left_lang, right_lang)
    outcomes: Counter = Counter()
    thresholds = {key: {str(n): 0 for n in THRESHOLDS} for key in (*langs, "both")}
    max_units = dict.fromkeys(langs, 0)
    eligible_symbols = set()
    eligible_digest_pairs = set()
    score_sum = 0.0
    link_count = block_count = unusable_links = 0
    linked_sentences = dict.fromkeys(langs, 0)
    total_sentences = dict.fromkeys(langs, 0)
    has_both = False
    for group in groups:
        a, b = (documents[lang].get(group.path, "missing_member") for lang in langs)
        if isinstance(a, str) or isinstance(b, str):
            outcomes[a if isinstance(a, str) else b] += 1
            continue
        has_both = True
        if a.symbol != b.symbol or a.date != b.date or a.job == b.job:
            outcomes["metadata_mismatch"] += 1
            continue
        digest_pair = (a.digest, b.digest)
        if a.symbol in eligible_symbols or digest_pair in eligible_digest_pairs:
            outcomes["duplicate_pair"] += 1
            continue
        try:
            if group.links is None:
                raise PilotError("invalid_alignment_links")
            blocks, scores, covered, unusable = aligned_blocks((a, b), group.links)
        except PilotError:
            outcomes["invalid_alignment_links"] += 1
            continue
        unusable_links += unusable
        if not blocks:
            outcomes["no_aligned_block"] += 1
            continue
        eligible_symbols.add(a.symbol)
        eligible_digest_pairs.add(digest_pair)
        outcomes["accepted"] += 1
        block_count += len(blocks)
        link_count += len(scores)
        score_sum += math.fsum(scores)
        for i, (lang, doc) in enumerate(zip(langs, (a, b), strict=True)):
            linked_sentences[lang] += covered[i]
            total_sentences[lang] += len(doc.sentences)
            maximum = max(block[i] for block in blocks)
            max_units[lang] = max(max_units[lang], maximum)
            for n in THRESHOLDS:
                thresholds[lang][str(n)] += maximum >= n
        for n in THRESHOLDS:
            thresholds["both"][str(n)] += any(min(block) >= n for block in blocks)
    result = {
        "status": "measured" if block_count else "unmeasured",
        "prefix": dict(stats),
        "sampled_groups": len(groups),
        "outcomes": dict(outcomes),
        "units": {lang: UNITS[lang] for lang in langs},
        "contiguous_documents_at_least": thresholds if block_count else None,
        "maximum_contiguous_units": max_units if block_count else None,
        "accepted_blocks": block_count,
        "accepted_two_sided_links": link_count,
        "two_sided_links_with_empty_or_wrong_language_sentence": unusable_links,
        "mean_opus_link_score": score_sum / link_count if link_count else None,
        "linked_sentences": linked_sentences,
        "total_sentences_in_accepted_documents": total_sentences,
    }
    if not block_count:
        result["unmeasured_reason"] = "no_verified_blocks" if has_both else "no_readable_document_pairs"
    return result


def run(cache: RangeCache, limit: int) -> dict:
    if not 1 <= limit <= LIMIT:
        raise PilotError("group_cap_out_of_bounds")
    groups = {
        pair: link_prefix(cache.read(f"xml/{pair}.xml.gz", 0, PREFIX), pair, limit)
        for pair in PAIRS
    }
    docs = {
        lang: read_documents(cache, lang, {g.path for pair, (gs, _) in groups.items() for g in gs if lang in pair.split("-")})
        for lang in LANGUAGES
    }
    return {
        "source": "United Nations Parallel Corpus v1.0 (OPUS UNPC v1.0 TEI/CES distribution)",
        "alignment_source": "OPUS UNPC v1.0 CES link files (publisher link equivalence not verified)",
        "train_ready": False,
        "publication_years": [1990, 2014],
        "selection": {"link_prefix_bytes_per_pair": PREFIX, "group_cap_per_pair": limit, "order": "opus_ces_prefix"},
        "pairs": {pair: profile_pair(pair, *groups[pair], docs) for pair in PAIRS},
        "range_bytes": cache.total,
        "inputs": cache.report(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true", help="fetch bounded ranges into a new private cache; otherwise offline")
    parser.add_argument("--max-groups-per-pair", type=int, default=LIMIT)
    args = parser.parse_args()
    if not 1 <= args.max_groups_per_pair <= LIMIT:
        parser.error(f"--max-groups-per-pair must be between 1 and {LIMIT}")
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        parser.error("run as a non-root user")
    try:
        report = run(RangeCache(args.cache_dir, args.fetch), args.max_groups_per_pair)
    except PilotError as exc:
        print(f"un_document_pilot: {exc}", file=sys.stderr)
        return 1
    except (OSError, EOFError, ValueError, RuntimeError, ET.ParseError, zipfile.BadZipFile, zlib.error):
        print("un_document_pilot: input_or_cache_failure", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return int(any(pair["status"] != "measured" for pair in report["pairs"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
