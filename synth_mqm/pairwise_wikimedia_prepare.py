"""Stage local CX evidence: inventory, capture LANE, prepare REVIEW.json, audit DUMP_DIR.

Use a fresh --stage directory per release. Capture defaults to one requested publication
page and 12 network requests; repeat the same command to resume archived responses.
Review v2 proposals under revisions/ against BOTH archived API responses. Explicitly
sign off on ordered blocks, licensing exceptions
and attribution. A proposal or a matching CX section cannot establish rights.
The helper never downloads dumps; audit reads already obtained local files and
reports actual importer matches, without adding to the Base.
"""

import argparse
import json
import os
import sqlite3
import stat
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, datetime
from gzip import GzipFile
from hashlib import file_digest, sha256
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from . import pairwise_wikimedia as cx
from .pairwise_adapters import clean
from .pairwise_assemble import encode

_MAX_FILE = 32 << 20
_FORMS = ("metadata", "render")
_ROLES = ("source", "target")
_VOID = set("area base br col embed hr img input link meta param source track wbr".split())
_INLINE = set("a abbr b bdi bdo cite code em i kbd q s small span strong sub time var".split())


def _digest(data):
    return sha256(data).hexdigest()


def _blob(value):
    return (encode(value) + "\n").encode()


def _descendant(root, path, *, directory=False, create=False):
    root = root.absolute()
    parts = path.absolute().relative_to(root).parts
    if ".." in parts:
        raise ValueError("private Wikimedia CX path must stay inside its workspace")
    current = root
    pending = []
    for name in parts if directory else parts[:-1]:
        current /= name
        info = cx._unlinked_info(current)
        if info is None:
            if os.name == "nt":
                cx._windows_acl_check(*pending)
                pending.clear()
            if not create:
                return False
            cx._create_private_dir(current)
            info = cx._unlinked_info(current)
        cx._private_dir_shape(current, info)
        if os.name == "nt":
            pending.append(current)
    if os.name == "nt":
        cx._windows_acl_check(*pending)
    if directory:
        return True
    info = cx._unlinked_info(path)
    if info is not None and not stat.S_ISREG(info.st_mode):
        raise ValueError(f"expected regular Wikimedia CX artifact: {path}")
    return info is not None


def _input(path, *roots):
    if ".." in path.parts:
        raise ValueError("parent traversal is not allowed in Wikimedia CX input paths")
    for root in roots:
        if path.absolute().is_relative_to(root.absolute()):
            return _descendant(root, path)
    for component in reversed(path.absolute().parents):
        cx._unlinked_info(component)
    info = cx._unlinked_info(path)
    if info is not None and not stat.S_ISREG(info.st_mode):
        raise ValueError(f"expected regular Wikimedia CX input: {path}")
    return info is not None


def _private_input(path, *roots):
    if not any(path.absolute().is_relative_to(root.absolute()) for root in roots):
        cx.private_workspace(path.parent)
        roots = (path.parent,)
    if not _input(path, *roots):
        raise FileNotFoundError(path)


def _read(path, limit=_MAX_FILE, *, root=None):
    present = _input(path) if root is None else _input(path, root)
    if not present:
        raise FileNotFoundError(path)
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"oversized local capture or review: {path}")
    return data


def _local_dir(path, *, root=None):
    if root is not None and path.absolute().is_relative_to(root.absolute()):
        _descendant(root, path, directory=True, create=True)
    else:
        cx.private_workspace(path, create=True)


def _new(root, path, data):
    _descendant(root, path, create=True)
    part = path.with_name(f".cx-{uuid4().hex}.part")
    try:
        fd = os.open(part, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(part, path)
        except FileExistsError:
            if _read(path) != data:
                raise ValueError(f"refusing to replace changed artifact: {path}") from None
    finally:
        part.unlink(missing_ok=True)


def _inventory(stage, release=None):
    index = stage / "index.html"
    path = stage / "inventory.json"
    if release is None and cx._unlinked_info(stage) is None:
        raise ValueError("stage inventory first")
    _local_dir(stage)
    if _descendant(stage, path):
        recorded = json.loads(_read(path, root=stage))
        if release is not None and release != recorded["release"]:
            raise ValueError("a stage cannot change its release")
        result = cx.parse_inventory(recorded["release"], _read(index, root=stage))
        if result.sha256 != recorded["index_sha256"]:
            raise ValueError("local index is no longer pinned")
        return result
    if release is None:
        raise ValueError("stage inventory first")
    if _descendant(stage, index):
        result = cx.parse_inventory(release, _read(index, root=stage))
    else:
        result, data = cx.fetch_inventory(release)
        _new(stage, index, data)
    _new(stage, path, _blob({
        "release": release, "index_sha256": result.sha256, "project_sizes": result.sizes,
        "lane_files": {"-".join(lane): name for lane, name in result.lane_files.items()},
    }))
    return result


class _Budget:
    def __init__(self, requests, delay):
        self.remaining = requests
        self.delay = delay
        self.next_at = 0

    def get(self, fetch):
        if not self.remaining:
            raise _Pause
        time.sleep(max(0, self.next_at - time.monotonic()))
        self.remaining -= 1
        self.next_at = time.monotonic() + self.delay
        return fetch()


class _Pause(Exception):
    """Normal end of a bounded invocation."""


def _archive(stage, path, budget=None, fetch=None):
    if not _descendant(stage, path):
        if budget is None:
            raise FileNotFoundError(path)
        capture = budget.get(fetch)
        _new(stage, path, _blob({
            "url": capture.url, "sha256": capture.sha256, "raw": capture.payload.decode(),
            "retrieved_utc": datetime.now(UTC).isoformat(),
        }))
    envelope = json.loads(_read(path))
    raw = envelope["raw"].encode()
    if _digest(raw) != envelope["sha256"]:
        raise ValueError(f"archived payload hash mismatch: {path}")
    proof = {key: envelope[key] for key in ("url", "sha256", "retrieved_utc")}
    return json.loads(raw), proof


def _assert_capture_parameters(proof, lang, **expected):
    url = urlsplit(proof["url"])
    query = parse_qs(url.query)
    if ((url.scheme, url.netloc, url.path) != ("https", f"{lang}.wikipedia.org", "/w/api.php")
            or any(query.get(k) != [str(value)] for k, value in expected.items())):
        raise ValueError("archived API request does not match its publication or revision slot")


def _page_settings(stage, lane, page_size=None, start_offset=0):
    directory = stage / "publications" / "-".join(lane)
    path = directory / "paging.json"
    if page_size is not None:
        _new(stage, path, _blob({"lane": lane, "size": page_size, "start_offset": start_offset}))
    if not _descendant(stage, path):
        return directory, None, None
    recorded = json.loads(_read(path))
    if tuple(recorded["lane"]) != lane or not 1 <= recorded["size"] <= 500 or not 0 <= recorded["start_offset"] < 10**9:
        raise ValueError("bad publication page settings")
    return directory, recorded["size"], recorded["start_offset"]


def _page(stage, directory, lane, offset, limit, budget=None):
    fetched, proof = _archive(
        stage, directory / f"{offset:012d}.json", budget,
        lambda: cx.capture_publication_page(*lane, offset=offset, limit=limit),
    )
    _assert_capture_parameters(proof, "en", action="query", list="cxpublishedtranslations",
                               **{"from": lane[0], "to": lane[1], "offset": offset, "limit": limit})
    rows = fetched.get("result", {}).get("translations")
    if not isinstance(rows, list) or len(rows) > limit or not all(isinstance(row, dict) for row in rows):
        raise ValueError("unexpected cxpublishedtranslations page")
    return rows, proof


def _publication(row, lane, release):
    if (row.get("sourceLanguage"), row.get("targetLanguage")) != lane:
        return "publication_direction_mismatch"
    if not cx._id(row.get("translationId")):
        return "publication_invalid_id"
    date = row.get("publishedDate")
    if not cx._date(date, "%Y%m%d%H%M%S") or date[:8] > release:
        return "publication_date_unverified_or_after_release"
    if not all(cx._id(row.get(f"{role}RevisionId")) for role in _ROLES):
        return "publication_missing_exact_revision"
    return None


class _Paragraphs(HTMLParser):
    """Only safe direct paragraphs; every skipped sibling is a barrier."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.root = 0
        self.closed = False
        self.bad = False
        self.blocks = []
        self.shadow_blocks = []
        self.parts = None
        self.shadow_parts = None
        self.root_text = []

    def _flush_root_text(self):
        if text := clean("".join(self.root_text)):
            self.blocks.append("")
            self.shadow_blocks.append(text)
        self.root_text.clear()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if not self.root:
            if tag == "div" and "mw-parser-output" in (attrs.get("class") or "").split() and not self.closed:
                self.stack = ["div"]
                self.root = 1
            else:
                self.bad = True
            return
        if len(self.stack) == self.root:
            self._flush_root_text()
            self.blocks.append("")
            self.parts = [] if tag == "p" and not ({"style", "hidden"} & attrs.keys()) else None
            self.shadow_parts = [] if tag not in _VOID else None
        else:
            if self.shadow_parts is not None and tag not in _INLINE:
                self.shadow_parts.append(" ")
            if self.parts is not None and (tag not in _INLINE or {"style", "hidden"} & attrs.keys()):
                self.parts = None
        if tag not in _VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if not self.root:
            self.bad = True
        elif not self.stack or self.stack[-1] != tag:
            self.bad = True
        else:
            self.stack.pop()
            if len(self.stack) == self.root:
                if self.parts is not None:
                    self.blocks[-1] = clean("".join(self.parts))
                elif text := clean("".join(self.shadow_parts or ())):
                    self.shadow_blocks.append(text)
                self.parts = None
                self.shadow_parts = None
            elif len(self.stack) < self.root:
                self._flush_root_text()
                self.root = 0
                self.closed = True
            elif self.shadow_parts is not None and tag not in _INLINE:
                self.shadow_parts.append(" ")

    def handle_data(self, data):
        if self.parts is not None:
            self.parts.append(data)
        if self.shadow_parts is not None:
            self.shadow_parts.append(data)
        elif len(self.stack) == self.root:
            if self.root:
                self.root_text.append(data)
            elif data.strip():
                self.bad = True


def _propose(meta, render, metadata_pin, render_pin, language, revision, release):
    pages = meta.get("query", {}).get("pages")
    if not isinstance(pages, list) or len(pages) != 1 or not isinstance(pages[0], dict):
        return None, "revision_metadata_unavailable"
    page = pages[0]
    revisions = page.get("revisions", [])
    if not isinstance(revisions, list) or len(revisions) != 1 or not isinstance(revisions[0], dict):
        return None, "revision_metadata_unavailable"
    parsed = render.get("parse")
    page_id = cx._id(page.get("pageid"))
    if type(page.get("ns")) is not int or page["ns"] != 0:
        return None, "revision_not_main_namespace"
    timestamp = revisions[0].get("timestamp")
    if not cx._date(timestamp, "%Y-%m-%dT%H:%M:%SZ") or timestamp[:10].replace("-", "") > release:
        return None, "revision_date_unverified_or_after_release"
    if (cx._id(revisions[0].get("revid")) != revision or not isinstance(parsed, dict) or not page_id
            or cx._id(parsed.get("revid")) != revision or cx._id(parsed.get("pageid")) != page_id
            or not isinstance(page.get("title"), str) or parsed.get("title") != page["title"]):
        return None, "revision_metadata_render_identity_mismatch"
    if not isinstance(parsed.get("text"), str):
        return None, "revision_render_unavailable"
    parser = _Paragraphs()
    parser.feed(parsed["text"])
    parser.close()
    if parser.bad or not parser.closed or not any(parser.blocks):
        return None, "revision_no_safe_paragraph_projection"
    return {
        "policy": "direct-paragraphs-with-shadow-v2", "language": language, "revision_id": revision,
        "page_id": page_id, "namespace": 0, "title": page["title"], "revision_timestamp": timestamp,
        "captures": {"metadata": metadata_pin, "render": render_pin}, "blocks": parser.blocks,
        "shadow_blocks": parser.shadow_blocks,
    }, None


def _revision(stage, lang, revision, release, budget=None):
    folder = stage / "revisions" / lang / revision
    seen = []
    for form in _FORMS:
        try:
            seen.append(_archive(stage, folder / f"{form}.json", budget,
                                 lambda form=form: cx.capture_revision(lang, revision, rendered=form == "render")))
        except FileNotFoundError:
            return None, "revision_capture_pending"
    (meta, metadata_pin), (render, render_pin) = seen
    _assert_capture_parameters(metadata_pin, lang, action="query", revids=revision)
    _assert_capture_parameters(render_pin, lang, action="parse", oldid=revision)
    proposal, reason = _propose(meta, render, metadata_pin, render_pin, lang, revision, release)
    if proposal and budget is not None:
        _new(stage, folder / "proposal-v2.json", _blob(proposal))
    return proposal, reason


def capture(stage, lane, *, page_size=5, max_pages=1, requests=12, delay=1.5, start_offset=0):
    """Bounded online staging for one lane; immutable page and revision archives are the resume state."""
    if (lane not in cx.LANES or not 1 <= max_pages <= 10 or not 1 <= requests <= 100
            or not 1 <= page_size <= 500 or not 0 <= start_offset < 10**9):
        raise ValueError("invalid Wikimedia capture bounds")
    if not 1.5 <= delay <= 120:
        raise ValueError("Wikimedia capture delay must be between 1.5 and 120 seconds")
    release = _inventory(stage).release
    directory, limit, offset = _page_settings(stage, lane, page_size, start_offset)
    budget = _Budget(requests, delay)
    counts = Counter()
    seen_pages = set()
    seen_revisions = set()
    complete = False
    try:
        while True:
            new = not _descendant(stage, directory / f"{offset:012d}.json")
            if new and counts["new_pages"] >= max_pages:
                break
            rows, proof = _page(stage, directory, lane, offset, limit, budget)
            counts["new_pages"] += new
            if proof["sha256"] in seen_pages:
                counts["publication_repeated_payload"] += 1
            seen_pages.add(proof["sha256"])
            for row in rows:
                reason = _publication(row, lane, release)
                if reason:
                    counts[reason] += 1
                    continue
                for role, lang in zip(_ROLES, lane, strict=True):
                    revision = cx._id(row[f"{role}RevisionId"])
                    if (lang, revision) in seen_revisions:
                        continue
                    seen_revisions.add((lang, revision))
                    proposal, reason = _revision(stage, lang, revision, release, budget)
                    counts[reason if not proposal else "revision_proposal_needs_rights_and_projection_review"] += 1
            if len(rows) < limit:
                complete = True
                break
            offset += limit
    except _Pause:
        counts["paused_at_request_budget"] += 1
    return {"lane": lane, "publication_pagination_exhausted": complete, "start_offset": start_offset, "offset": offset,
            "requests": requests - budget.remaining, "counts": dict(counts)}


def _joined_publications(stage, out, counts, lanes):
    with cx._scratch(out / f".cx-join-{uuid4().hex}") as path, closing(sqlite3.connect(path)) as db:
        db.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA temp_store=MEMORY;
            PRAGMA cache_size=-8192;
            CREATE TABLE publications(tid TEXT PRIMARY KEY,payload TEXT,lane TEXT,conflict INTEGER DEFAULT 0)
            WITHOUT ROWID;
            CREATE TABLE captures(tid TEXT,ref TEXT,PRIMARY KEY(tid,ref)) WITHOUT ROWID;
        """)
        for lane, row, proof in _cached_rows(stage):
            label = "-".join(lane)
            local = lanes.setdefault(label, Counter())
            counts["publication_rows_examined"] += 1
            local["publication_rows_examined"] += 1
            tid = cx._id(row.get("translationId"))
            if tid is None:
                counts["publication_invalid_id"] += 1
                local["publication_invalid_id"] += 1
                continue
            payload = encode(row)
            existing = db.execute("SELECT payload,lane FROM publications WHERE tid=?", (tid,)).fetchone()
            if existing is None:
                db.execute("INSERT INTO publications(tid,payload,lane) VALUES (?,?,?)", (tid, payload, label))
            elif existing == (payload, label):
                counts["publication_identical_observation_deduplicated"] += 1
                local["publication_identical_observation_deduplicated"] += 1
            else:
                db.execute("UPDATE publications SET conflict=1 WHERE tid=?", (tid,))
            db.execute("INSERT OR IGNORE INTO captures VALUES (?,?)", (tid, encode(proof)))
        for tid, payload, label, conflict in db.execute("SELECT tid,payload,lane,conflict FROM publications ORDER BY tid"):
            if conflict:
                counts["publication_conflicting_observations"] += 1
                lanes[label]["publication_conflicting_observations"] += 1
                continue
            refs = [json.loads(ref) for (ref,) in db.execute(
                "SELECT ref FROM captures WHERE tid=? ORDER BY ref LIMIT 4097", (tid,)
            )]
            if len(refs) > 4096:
                raise ValueError("too many capture references for one Wikimedia CX translation")
            yield tuple(label.split("-")), json.loads(payload), refs


def _cached_rows(stage) -> Iterator[tuple]:
    for lane in cx.LANES:
        directory, limit, offset = _page_settings(stage, lane)
        if limit is None:
            continue
        while _descendant(stage, directory / f"{offset:012d}.json"):
            rows, proof = _page(stage, directory, lane, offset, limit)
            yield from ((lane, row, proof) for row in rows)
            if len(rows) < limit:
                break
            offset += limit


def _approve(proposal, decision):
    if not isinstance(decision, dict) or decision.get("decision") not in ("approve", "reject"):
        return None, "revision_needs_rights_and_projection_review"
    if decision.get("proposal_sha256") != _digest(_blob(proposal)):
        return None, "revision_review_pin_mismatch"
    if decision["decision"] == "reject":
        return None, "revision_review_rejected"
    if (decision.get("license") != cx.LICENSE or decision.get("projection_reviewed") is not True
            or not isinstance(decision.get("reviewer"), str) or not decision["reviewer"].strip()
            or not isinstance(decision.get("rights_basis"), str) or not decision["rights_basis"].strip()):
        return None, "revision_review_missing_license_attribution_or_projection"
    return {
        **{key: proposal[key] for key in ("language", "revision_id", "page_id", "namespace", "title", "blocks",
                                         "shadow_blocks")},
        "license": decision["license"], "evidence_sha256": _digest(_blob({"proposal": proposal, "review": decision})),
        "credits": decision.get("credits"), "wikidata_id": decision.get("wikidata_id"),
    }, None


def review_queue(stage, lane, translation_id, dump, dump_sha256, *, evidence=None, evidence_sha256=None):
    """List bounded deidentified text hashes for one requested translation in a pinned local shard."""
    inventory = _inventory(stage)
    tid = cx._id(translation_id)
    if not tid or lane not in cx.LANES:
        raise ValueError("expected one official translation ID and directed project lane")
    name = inventory.lane_files[lane]
    items = []
    rows = []
    size = 0
    if dump.name != name or not _input(dump, stage):
        raise ValueError(f"translation lane routes to {name}")
    with dump.open("rb") as raw:
        cx._verified(raw, inventory.sizes[name], dump_sha256)
        with GzipFile(fileobj=raw) as gz:
            for index, rec in enumerate(cx._records(gz), 1):
                langs = (rec.get("sourceLanguage"), rec.get("targetLanguage"))
                key = rec.get("id")
                if langs != lane or not isinstance(key, str) or not key.startswith(tid + "/"):
                    continue
                if len(items) == 256:
                    raise ValueError("single review queue exceeds 256 sections")
                sid = key.split("/", 1)[1]
                if not cx._SECTION.fullmatch(key):
                    continue
                payload = encode(rec)
                size += len(payload)
                if size > cx._MAX_TRANSLATION:
                    raise ValueError("translation exceeds reviewed importer size bound")
                rows.append((tid, sid, name, index, payload))
                left, right = (cx._content(rec, role) for role in _ROLES)
                mt = cx._content(rec, "mt")
                status = "needs_revision_and_independent_section_review"
                if not left or not right:
                    status = "unpaired"
                elif mt and cx._score_key(mt) == cx._score_key(right):
                    status = "recorded_raw_mt_identity"
                items.append({"section_id": sid, "source_sha256": _digest(left.encode()),
                              "target_sha256": _digest(right.encode()), "status": status})
    counts = Counter(item["section_id"] for item in items)
    for item in items:
        if counts[item["section_id"]] > 1:
            item["status"] = "duplicate_section_id"
    report = {"release": inventory.release, "lane": lane, "translation_id": tid, "dump_sha256": dump_sha256,
              "sections": items}
    if evidence is not None:
        report["screen"] = _screen(tid, lane, rows, inventory.release, evidence, evidence_sha256, stage)
    return report


def _screen(tid, lane, rows, release, evidence, digest, stage):
    _private_input(evidence, stage)
    data = _read(evidence)
    if _digest(data) != digest:
        raise ValueError("sample evidence hash mismatch")
    published = None
    for line in data.splitlines():
        item = cx._load(line)
        if cx._id(item.get("publication", {}).get("translationId")) == tid:
            item, _ = cx._evidence_parts(item)
            if published is not None and published != item:
                return {"counts": {"translation_conflicting_publication": 1}}
            published = item
    if not published:
        return {"counts": {"translation_missing_publication": 1}}
    metadata = published["publication"]
    if reason := _publication(metadata, lane, release):
        return {"counts": {reason: 1}}
    article = [cx._article(metadata, published.get(role), role, lang)
               for role, lang in zip(_ROLES, lane, strict=True)]
    reasons = {reason for _, reason in article if reason}
    if reasons:
        return {"counts": dict.fromkeys(sorted(reasons), 1)}
    positions = tuple(side[1] for side, _ in article)
    receipt = cx.Receipts()
    sections = cx._sections(rows, positions, cx._corroborations(published), receipt, lane)
    runs = [[item[1] for item in run] for run in cx._runs(sections, receipt, lane)]
    return {"counts": dict(receipt.counts), "strictly_matched_section_runs": runs}


def _section_reviews(stage, out, reviews, publication, lane):
    tid = cx._id(publication["translationId"])
    entries = reviews.get(tid, {})
    proofs = []
    counts = Counter()
    for sid, decision in sorted(entries.items()):
        if not isinstance(decision, dict) or decision.get("decision") != "approve":
            counts["section_review_rejected_or_pending"] += 1
            continue
        keys = ("source_sha256", "target_sha256", "capture_sha256")
        if (not all(cx._sha(decision.get(key)) for key in keys)
                or decision.get("method") not in cx.CORROBORATION_METHODS
                or not all(isinstance(decision.get(key), str) and decision[key].strip()
                           for key in ("reviewer", "basis"))
                or any(decision.get(role + "_revision_id") != cx._id(publication[f"{role}RevisionId"])
                       for role in _ROLES)):
            counts["section_review_invalid_binding"] += 1
            continue
        pin = decision["capture_sha256"]
        source = stage / "independent" / f"{pin}.capture"
        if not _descendant(stage, source) or _digest(_read(source)) != pin:
            counts["section_independent_capture_missing_or_unpinned"] += 1
            continue
        bundle = {"translation_id": tid, "lane": lane, "section_id": sid, "review": decision}
        digest = _digest(_blob(bundle))
        _new(out, out / "proofs" / f"{digest}.json", _blob(bundle))
        proofs.append({
            "translation_id": tid, "section_id": sid, "method": decision["method"], "evidence_sha256": digest,
            **{key: decision[key] for role in _ROLES for key in (f"{role}_revision_id", f"{role}_sha256")},
        })
        counts["section_review_attestation_prepared"] += 1
    return proofs, counts


def prepare(stage, review_path, review_sha256, out):
    """Publish immutable evidence and a pinned receipt from explicit offline review decisions."""
    inventory = _inventory(stage)
    _private_input(review_path, stage)
    data = _read(review_path)
    if _digest(data) != review_sha256:
        raise ValueError("review has a different SHA-256")
    reviewed = json.loads(data)
    reviews = reviewed["reviews"]
    sections = reviewed.get("sections", {})
    if not isinstance(reviews, dict) or not isinstance(sections, dict) or not all(
        isinstance(value, dict) for value in sections.values()
    ):
        raise ValueError("expected reviews keyed by wiki:revision and section decisions by translation/section")
    _local_dir(out, root=stage)
    part = out / f".cx-{uuid4().hex}.part"
    digest = sha256()
    counts = Counter()
    lanes = {}
    try:
        fd = os.open(part, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "wb") as output, closing(_joined_publications(stage, out, counts, lanes)) as publications:
            for lane, row, page_refs in publications:
                local = lanes["-".join(lane)]
                reason = _publication(row, lane, inventory.release)
                evidence = {"publication": row}
                links = {}
                if reason is None:
                    for role, lang in zip(_ROLES, lane, strict=True):
                        revision = cx._id(row[f"{role}RevisionId"])
                        proposal, reason = _revision(stage, lang, revision, inventory.release)
                        if not proposal:
                            break
                        decision = reviews.get(f"{lang}:{revision}")
                        article, reason = _approve(proposal, decision)
                        if not article:
                            break
                        package = {"proposal": proposal, "review": decision}
                        _new(out, out / "proofs" / f"{article['evidence_sha256']}.json", _blob(package))
                        evidence[role] = article
                        links[role] = article["evidence_sha256"]
                if reason:
                    counts[reason] += 1
                    local[reason] += 1
                    continue
                proofs, section_counts = _section_reviews(stage, out, sections, row, lane)
                if not proofs:
                    section_counts["publication_without_independent_section_approval"] += 1
                evidence["section_corroboration"] = proofs
                counts.update(section_counts)
                local.update(section_counts)
                review_origin = {"publication_captures": page_refs, "revision_proofs": links}
                payload = _blob(evidence | {"review_origin": review_origin})
                if len(payload) > cx._MAX_TRANSLATION:
                    raise ValueError("prepared evidence row exceeds reviewed importer size bound")
                output.write(payload)
                digest.update(payload)
                counts["approved_evidence_rows"] += 1
                local["approved_evidence_rows"] += 1
            output.flush()
            os.fsync(output.fileno())
        filename = f"evidence-{digest.hexdigest()}.jsonl"
        destination = out / filename
        _descendant(out, destination)
        try:
            os.link(part, destination)
        except FileExistsError:
            with destination.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != digest.hexdigest():
                    raise ValueError("existing evidence failed hash verification") from None
    finally:
        part.unlink(missing_ok=True)
    report = {"release": inventory.release, "review_sha256": review_sha256, "index_sha256": inventory.sha256,
              "evidence_file": filename, "evidence_sha256": digest.hexdigest(), "counts": dict(counts), "lanes": lanes}
    _new(out, out / f"preparation-{_digest(_blob(report))}.json", _blob(report))
    return report


def audit(stage, directory, evidence, expected_sha256, out):
    """Record full local hashes and the reviewed importer's true strict-match/rejection receipts."""
    inventory = _inventory(stage)
    sizes = inventory.sizes
    dumps = []
    for name, size in sizes.items():
        path = directory / name
        if not _input(path, stage) or path.stat().st_size != size:
            raise ValueError(f"missing or wrong-sized official dump: {name}")
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        dumps.append((path, cx.DumpPin(inventory.release, name, size, digest)))
    _local_dir(out, root=stage)
    _private_input(evidence, stage, out)
    receipts = cx.Receipts()
    rows = cx.iter_candidates(inventory, dumps, evidence, expected_sha256,
                              scratch=out / f".cx-audit-{uuid4().hex}.sqlite", receipts=receipts)
    emitted = sum(1 for _ in rows)
    proposed_pins = {"release": inventory.release, "index_sha256": inventory.sha256,
                     "dumps": {pin.name: pin.sha256 for _, pin in dumps}, "evidence_sha256": expected_sha256}
    report = {"candidates": emitted, "proposed_inventory_pins": proposed_pins, "receipt": receipts.report()}
    _new(out, out / f"audit-{_digest(_blob(report))}.json", _blob(report))
    _new(out, out / f"inventory-pins-{_digest(_blob(proposed_pins))}.json", _blob(proposed_pins))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    inventory = commands.add_parser("inventory")
    inventory.add_argument("release")
    capt = commands.add_parser("capture")
    capt.add_argument("lane", choices=["-".join(lane) for lane in cx.LANES])
    capt.add_argument("--page-size", default=5, type=int)
    capt.add_argument("--start-offset", default=0, type=int)
    capt.add_argument("--max-pages", default=1, type=int)
    capt.add_argument("--requests", default=12, type=int)
    capt.add_argument("--delay", default=1.5, type=float)
    prep = commands.add_parser("prepare", help="review JSON: {'reviews': {'en:REV': DECISION}}")
    prep.add_argument("review", type=Path)
    prep.add_argument("review_sha256")
    prep.add_argument("out", type=Path)
    queue = commands.add_parser("queue", help="inspect one translation's section hashes, no network")
    queue.add_argument("lane", choices=["-".join(lane) for lane in cx.LANES])
    queue.add_argument("translation_id")
    queue.add_argument("dump", type=Path)
    queue.add_argument("dump_sha256")
    queue.add_argument("--evidence", type=Path)
    queue.add_argument("--evidence-sha256")
    match = commands.add_parser("audit")
    match.add_argument("dump_dir", type=Path)
    match.add_argument("evidence", type=Path)
    match.add_argument("evidence_sha256")
    match.add_argument("out", type=Path)
    args = parser.parse_args()
    for name in ("stage", "out"):
        path = getattr(args, name, None)
        if path is not None and (path.is_absolute() or not path.resolve().is_relative_to(Path.cwd())):
            parser.error(f"{name} must be a relative path within the working directory")
    if args.command == "inventory":
        info = _inventory(args.stage, args.release)
        report = {"release": info.release, "index_sha256": info.sha256, "project_shards": len(info.sizes)}
    elif args.command == "capture":
        report = capture(args.stage, tuple(args.lane.split("-")), page_size=args.page_size, max_pages=args.max_pages,
                         requests=args.requests, delay=args.delay, start_offset=args.start_offset)
    elif args.command == "prepare":
        report = prepare(args.stage, args.review, args.review_sha256, args.out)
    elif args.command == "queue":
        if (args.evidence is None) != (args.evidence_sha256 is None):
            parser.error("queue requires --evidence and --evidence-sha256 together")
        report = review_queue(args.stage, tuple(args.lane.split("-")), args.translation_id, args.dump,
                              args.dump_sha256, evidence=args.evidence, evidence_sha256=args.evidence_sha256)
    else:
        report = audit(args.stage, args.dump_dir, args.evidence, args.evidence_sha256, args.out)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
