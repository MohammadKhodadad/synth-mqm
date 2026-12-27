"""Pinned Wikimedia CX acquisition and directed, revision-grounded Base candidates."""

import json
import os
import re
import sqlite3
import stat
import subprocess
import unicodedata
import uuid
from codecs import getincrementaldecoder
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from functools import cache
from gzip import GzipFile
from hashlib import file_digest, sha256
from itertools import groupby
from pathlib import Path
from urllib.parse import quote, unquote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .pairwise_adapters import clean
from .pairwise_assemble import count_units, counting_side, encode, fingerprint, tier_for

DUMP_ROOT = "https://dumps.wikimedia.org/other/contenttranslation/"
SOURCE = "wikimedia_cx"
EVIDENCE = "cx_revision_paired_sections_with_independent_human_corroboration"
CORROBORATION_METHODS = ("verified_human_translation", "verified_human_post_edit")
LANGUAGES = ("en", "de", "es", "fr", "ja", "pt", "ru", "zh")
LANES = tuple((src, tgt) for src in LANGUAGES for tgt in LANGUAGES if src != tgt)
LICENSE = "CC-BY-SA-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
TERMS_URL = "https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use"
_AGGREGATE = "cx-corpora._2_.text.json.gz"
_FILE = r"cx-corpora\.([a-z-]+|_)2([a-z-]+|_)\.text\.json\.gz"
_SHA = re.compile(r"[a-f0-9]{64}")
_ID = re.compile(r"[1-9][0-9]{0,19}")
_SECTION = re.compile(r"([1-9][0-9]{0,19})/([A-Za-z0-9_-]{1,200})")
_CHUNK = 1 << 16
_MAX_INDEX = 1 << 20
_MAX_COMPRESSED = 1 << 30
_MAX_EXPANDED = 8 << 30
_MAX_RECORD = 2 << 20
_MAX_TRANSLATION = 16 << 20
_MAX_API_RESPONSE = 16 << 20
_MAX_SHADOW_SEARCH = 128 << 20
_USER_AGENT = "SynthMQM/1.0 (https://github.com/MohammadKhodadad/synth-mqm)"
_WINDOWS_PRIVATE_DACL = "D:P(A;OICI;FA;;;OW)(A;OICI;FA;;;SY)"
_SHADOW_OCCURRENCE = object()


def _date(value, fmt):
    try:
        return isinstance(value, str) and datetime.strptime(value, fmt).strftime(fmt) == value
    except ValueError:
        return False


def _id(value):
    return str(value) if type(value) in (int, str) and _ID.fullmatch(str(value)) else None


def _sha(value):
    return isinstance(value, str) and _SHA.fullmatch(value) is not None


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate field in Wikimedia JSON")
        result[key] = value
    return result


def _non_json_constant(value):
    raise ValueError(f"non-JSON constant in Wikimedia JSON: {value}")


def _load(payload):
    return json.loads(payload, object_pairs_hook=_object, parse_constant=_non_json_constant)


def _name(src, tgt):
    return f"cx-corpora.{src}2{tgt}.text.json.gz"


def _release(release):
    if not _date(release, "%Y%m%d"):
        raise ValueError("expected a pinned Wikimedia CX release date")
    return DUMP_ROOT + release + "/"


@dataclass(frozen=True)
class Inventory:
    release: str
    sha256: str
    sizes: dict[str, int]
    lane_files: dict[tuple[str, str], str]


def parse_inventory(release: str, html: bytes) -> Inventory:
    """Select the publisher's mutually exclusive named, target and residual partitions."""
    _release(release)
    if len(html) > _MAX_INDEX:
        raise ValueError("oversized Wikimedia CX index")
    pairs = re.findall(
        rf'<a href="({_FILE})">\1</a>\s+\S+\s+\S+\s+([0-9]+)', html.decode("utf-8")
    )
    files = {}
    for name, _, _, size in pairs:
        if name in files or not 0 < int(size):
            raise ValueError(f"invalid or duplicate index entry: {name}")
        files[name] = int(size)
    if _AGGREGATE not in files:
        raise ValueError("official CX residual partition missing from inventory")
    lanes = {
        (src, tgt): next(name for name in (_name(src, tgt), _name("_", tgt), _AGGREGATE) if name in files)
        for src, tgt in LANES
    }
    # Probe the catch-all and all project target shards even when a future release assigns no lane to one.
    wanted = set(lanes.values()) | {_AGGREGATE} | {_name("_", tgt) for tgt in LANGUAGES if _name("_", tgt) in files}
    if any(files[name] > _MAX_COMPRESSED for name in wanted):
        raise ValueError("selected Wikimedia CX shard exceeds compressed size limit")
    return Inventory(release, sha256(html).hexdigest(), {name: files[name] for name in sorted(wanted)}, lanes)


@dataclass(frozen=True)
class DumpPin:
    release: str
    name: str
    size: int
    sha256: str

    @property
    def url(self):
        if not re.fullmatch(_FILE, self.name):
            raise ValueError("invalid Wikimedia CX dump basename")
        return _release(self.release) + self.name


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open(url):
    request = Request(url, headers={"User-Agent": _USER_AGENT, "Accept-Encoding": "identity"})
    response = build_opener(_NoRedirect()).open(request, timeout=60)
    if response.geturl() != url or response.status != 200 or response.headers.get("Content-Encoding", "identity") != (
        "identity"
    ):
        response.close()
        raise ValueError("unexpected Wikimedia response URL, status or encoding")
    return response


def fetch_inventory(release: str) -> tuple[Inventory, bytes]:
    """Fetch the bounded official index; retain the returned exact bytes for the audit."""
    with _open(_release(release)) as response:
        raw = response.read(_MAX_INDEX + 1)
    return parse_inventory(release, raw), raw


@dataclass(frozen=True)
class ApiCapture:
    url: str
    payload: bytes
    sha256: str


def _capture(lang, *, allowed_errors=(), **parameters):
    url = f"https://{lang}.wikipedia.org/w/api.php?" + urlencode({"format": "json", "formatversion": 2} | parameters)
    with _open(url) as response:
        body = response.read(_MAX_API_RESPONSE + 1)
    if len(body) > _MAX_API_RESPONSE:
        raise ValueError("oversized Wikimedia API response")
    obj = _load(body)
    error = obj.get("error") if isinstance(obj, dict) else None
    if not isinstance(obj, dict) or ("error" in obj and (
        not isinstance(error, dict) or error.get("code") not in allowed_errors
    )):
        raise ValueError("Wikimedia API returned an error")
    return ApiCapture(url, body, sha256(body).hexdigest())


def capture_publication_page(source: str, target: str, *, offset: int = 0, limit: int = 100) -> ApiCapture:
    """Fetch one live, auditable page; callers own pagination, throttling and archival."""
    if ((source, target) not in LANES or type(offset) is not int or offset < 0
            or type(limit) is not int or not 1 <= limit <= 500):
        raise ValueError("invalid Wikimedia CX publication page")
    return _capture("en", action="query", list="cxpublishedtranslations",
                    **{"from": source, "to": target, "offset": offset, "limit": limit})


def capture_revision(language: str, revision_id: str, *, rendered: bool = False) -> ApiCapture:
    """Capture one exact revision's article metadata or rendered body (not a license determination)."""
    if language not in LANGUAGES or not (revision_id := _id(revision_id)):
        raise ValueError("invalid Wikimedia revision query")
    if rendered:
        return _capture(language, action="parse", oldid=revision_id, prop="text|revid",
                        allowed_errors=("missingrev", "nosuchrevid", "missingtitle"))
    return _capture(language, action="query", revids=revision_id, prop="revisions", rvprop="ids|timestamp")


def fetch_dump(inventory: Inventory, name: str, directory: Path, *, expected_sha256: str | None = None) -> DumpPin:
    """Fetch one inventoried shard to a new file. First capture is not independent approval."""
    size = inventory.sizes[name]
    pin = DumpPin(inventory.release, name, size, expected_sha256 or "")
    if not 0 < size <= _MAX_COMPRESSED or (expected_sha256 is not None and not _sha(expected_sha256)):
        raise ValueError("invalid Wikimedia CX fetch pin")
    destination = directory / name
    part = directory / (".cx-" + uuid.uuid4().hex)
    digest = sha256()
    with _open(pin.url) as response:
        if response.headers.get("Content-Length") not in (None, str(size)):
            raise ValueError("Wikimedia CX Content-Length disagrees with inventory")
        try:
            with part.open("xb") as stream:
                remaining = size
                while remaining:
                    block = response.read(min(_CHUNK, remaining))
                    if not block:
                        raise ValueError("truncated Wikimedia CX dump response")
                    remaining -= len(block)
                    digest.update(block)
                    stream.write(block)
                if response.read(1):
                    raise ValueError("Wikimedia CX dump response exceeds inventory size")
                if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
                    raise ValueError("Wikimedia CX dump hash mismatch")
                stream.flush()
                os.fsync(stream.fileno())
            os.link(part, destination)
        finally:
            part.unlink(missing_ok=True)
    return DumpPin(pin.release, name, size, digest.hexdigest())


def _verified(stream, size, digest):
    if not _sha(digest) or os.fstat(stream.fileno()).st_size != size or (
        file_digest(stream, "sha256").hexdigest() != digest
    ):
        raise ValueError("Wikimedia CX input size or hash mismatch")
    stream.seek(0)


def _records(stream):
    expanded = 0
    buf = ""
    pos = 0
    decoder = json.JSONDecoder(object_pairs_hook=_object, parse_constant=_non_json_constant)
    utf8 = getincrementaldecoder("utf-8")()
    whitespace = re.compile(r"[ \t\r\n]*")

    def read(n):
        nonlocal expanded
        chunk = stream.read(min(n, _MAX_EXPANDED - expanded + 1))
        expanded += len(chunk)
        if expanded > _MAX_EXPANDED:
            raise ValueError("Wikimedia CX dump expands beyond limit")
        return utf8.decode(chunk, final=not chunk)

    def peek():
        nonlocal buf, pos
        while True:
            pos = whitespace.match(buf, pos).end()
            if pos < len(buf):
                return buf[pos]
            buf, pos = read(_CHUNK), 0
            if not buf:
                return ""

    if peek() != "[":
        raise ValueError("expected a CX JSON array")
    pos += 1
    if peek() != "]":
        while True:
            if peek() != "{":
                raise ValueError("expected a CX JSON object")
            while True:
                try:
                    row, end = decoder.raw_decode(buf, pos)
                except json.JSONDecodeError as exc:
                    buf, pos = buf[pos:], 0
                    if len(buf) >= _MAX_RECORD:
                        raise ValueError("oversized Wikimedia CX JSON record") from exc
                    chunk = read(min(_CHUNK, _MAX_RECORD - len(buf)))
                    if not chunk:
                        raise ValueError("malformed or oversized Wikimedia CX JSON record") from exc
                    buf += chunk
                else:
                    if len(buf[pos:end].encode("utf-8")) > _MAX_RECORD:
                        raise ValueError("oversized Wikimedia CX JSON record")
                    pos = end
                    yield row
                    break
            if peek() != ",":
                break
            pos += 1
    if peek() != "]":
        raise ValueError("expected closing CX JSON array delimiter")
    pos += 1
    if peek():
        raise ValueError("trailing data after CX JSON array")


@dataclass
class Receipts:
    """Counts are separate by unit; lane keys are in source-target order."""

    counts: Counter = field(default_factory=Counter)
    lanes: dict = field(default_factory=lambda: defaultdict(Counter))
    inputs: dict = field(default_factory=dict)
    complete: bool = False
    emitted_rows: int = 0
    emitted_sha256: str | None = None

    def add(self, reason, lane=None, n=1):
        self.counts[reason] += n
        if lane:
            self.lanes["-".join(lane)][reason] += n

    def report(self):
        return {
            "complete": self.complete, "inputs": self.inputs, "counts": dict(sorted(self.counts.items())),
            "emitted_rows": self.emitted_rows, "emitted_sha256": self.emitted_sha256,
            "lanes": {"-".join(lane): dict(sorted(self.lanes.get("-".join(lane), {}).items())) for lane in LANES},
        }


def _title(value):
    if not isinstance(value, str):
        return ""
    return unicodedata.normalize("NFC", " ".join(value.replace("_", " ").split()))


def _keep_url(value, lang, title):
    if not isinstance(value, str):
        return False
    parsed = urlsplit(value.replace(" ", "%20"))
    return (
        parsed.scheme in ("", "https", "http") and parsed.netloc == f"{lang}.wikipedia.org"
        and parsed.path.startswith("/wiki/") and _title(unquote(parsed.path[6:])) == title
        and not parsed.query and not parsed.fragment
    )


def _history(lang, title):
    return f"https://{lang}.wikipedia.org/w/index.php?title={quote(title.replace(' ', '_'), safe='')}&action=history"


def _article(meta, record, role, lang):
    revision = _id(meta.get(f"{role}RevisionId"))
    title = _title(meta.get(f"{role}Title"))
    original_url = meta.get(f"{role}URL")
    if not revision or not isinstance(record, dict) or _id(record.get("revision_id")) != revision:
        return None, "translation_revision_unverified"
    page = _id(record.get("page_id"))
    canonical_title = _title(record.get("title"))
    if not page or not canonical_title or not title:
        return None, "translation_article_unverified"
    if type(record.get("namespace")) is not int or record["namespace"] != 0:
        return None, "translation_non_article_namespace"
    try:
        url_valid = _keep_url(original_url, lang, title)
    except ValueError:
        url_valid = False
    if record.get("language") != lang or not url_valid:
        return None, "translation_article_url_unverified"
    # Title can have moved since publication. The verified revision anchors page identity.
    blocks = record.get("blocks")
    shadow = record.get("shadow_blocks")
    if (not isinstance(blocks, list) or not blocks or not isinstance(shadow, list)
            or not all(isinstance(block, str) for block in (*blocks, *shadow))):
        return None, "translation_revision_text_unverified"
    if len(blocks) * sum(len(value) + 1 for value in shadow) > _MAX_SHADOW_SEARCH:
        return None, "translation_revision_shadow_budget_exceeded"
    if record.get("license") != LICENSE or not _sha(record.get("evidence_sha256")):
        return None, "translation_attribution_unverified"
    work_keys = [
        fingerprint(("wikipedia_page", lang, page)),
        fingerprint(("wikipedia_title", lang, title)),
        fingerprint(("wikipedia_title", lang, canonical_title)),
    ]
    wikidata = record.get("wikidata_id")
    if isinstance(wikidata, str) and re.fullmatch(r"Q[1-9][0-9]*", wikidata):
        work_keys.append(fingerprint(("wikidata", wikidata)))
    else:
        wikidata = None
    article = {
        "language": lang, "page_id": page, "title": canonical_title, "cx_title": meta[f"{role}Title"],
        "cx_url": original_url, "revision_id": revision, "namespace": 0,
        "revision_url": f"https://{lang}.wikipedia.org/w/index.php?oldid={revision}",
        "article_url": f"https://{lang}.wikipedia.org/wiki/{quote(canonical_title.replace(' ', '_'), safe='')}",
        "history_url": _history(lang, canonical_title), "license": LICENSE, "license_url": LICENSE_URL,
        "wiki_terms": TERMS_URL, "wikidata_id": wikidata, "evidence_sha256": record["evidence_sha256"],
        "credits": record.get("credits"),
    }
    return (article, _positions(blocks, shadow), work_keys), None


def _positions(blocks, shadow):
    positions = {}
    for i, block in enumerate(blocks):
        text = clean(block)
        positions[text] = None if text in positions else i
    shadow_text = "\x00".join(clean(block) for block in shadow)
    # A paragraph embedded in a skipped subtree also makes an occurrence ambiguous.
    for text in positions:
        if text and text in shadow_text:
            positions[text] = _SHADOW_OCCURRENCE
    return positions


def _score_key(text):
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())


def _content(record, key):
    field = record.get(key)
    return clean(field.get("content")) if isinstance(field, dict) else ""


def _corroborations(evidence):
    items = evidence.get("section_corroboration")
    published = evidence["publication"]
    binding = (
        _id(published.get("translationId")),
        _id(published.get("sourceRevisionId")),
        _id(published.get("targetRevisionId")),
    )
    lookup = {}
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("section_id"), str):
                sid = item["section_id"]
                claimed = tuple(_id(item.get(key)) for key in ("translation_id", "source_revision_id", "target_revision_id"))
                lookup[sid] = item if sid not in lookup and claimed == binding else None
    return lookup


def _section_corroboration(proof, texts):
    if not proof or not _sha(proof.get("evidence_sha256")) or proof.get("method") not in CORROBORATION_METHODS:
        return None
    if any(proof.get(key) != sha256(text.encode()).hexdigest()
           for key, text in zip(("source_sha256", "target_sha256"), texts, strict=True)):
        return None
    return {"method": proof["method"], "evidence_sha256": proof["evidence_sha256"]}


def _paired_section(row):
    texts = (_content(row, "source"), _content(row, "target"))
    mt, mt_blob = _content(row, "mt"), row.get("mt")
    if not all(texts):
        reason = "section_unpaired"
    elif not all(any(char.isalpha() for char in text) for text in texts):
        reason = "section_nonlexical"
    elif "mt" not in row or (mt_blob is not None and (not isinstance(mt_blob, dict) or not mt)):
        reason = "section_mt_unverifiable"
    elif mt and _score_key(mt) == _score_key(texts[1]):
        reason = "section_raw_mt_identity"
    elif _score_key(texts[0]) == _score_key(texts[1]):
        reason = "section_source_copy"
    else:
        return texts, mt_blob.get("engine") if mt else None, "recorded_mt_differs" if mt else "raw_mt_not_recorded", None
    return None, None, None, reason


def _sections(group, positions, corroborations, receipts, lane, *, private_discovery=False):
    seen = set()
    duplicates = set()
    paired = []
    for _, sid, filename, location, payload in group:
        if sid in seen:
            duplicates.add(sid)
            receipts.add("section_duplicate_id", lane)
            continue
        seen.add(sid)
        texts, engine, status, reason = _paired_section(json.loads(payload))
        if reason is None:
            indices = tuple(pos.get(text) for pos, text in zip(positions, texts, strict=True))
            if any(index is _SHADOW_OCCURRENCE for index in indices):
                reason = "section_shadow_occurrence_ambiguous"
            elif any(index is None for index in indices):
                reason = "section_not_unique_in_both_revisions"
            else:
                paired.append((indices, sid, filename, location, texts, engine, status))
                continue
        receipts.add(reason, lane)
    usable = [item for item in paired if item[1] not in duplicates]
    duplicated_positions = [Counter(item[0][side] for item in usable) for side in (0, 1)]
    for item in sorted(usable):
        if any(duplicated_positions[side][index] > 1 for side, index in enumerate(item[0])):
            receipts.add("section_ambiguous_position", lane)
        else:
            proof = _section_corroboration(corroborations.get(item[1]), item[4])
            if proof:
                yield (*item, proof)
            else:
                receipts.add("section_independent_human_corroboration_unverified", lane)
                if private_discovery:
                    yield (*item, None)


def _runs(sections, receipts, lane):
    run = []
    previous = None
    for item in sections:
        indices = item[0]
        if previous is not None and any(right != left + 1 for left, right in zip(previous, indices, strict=True)):
            receipts.add("boundary_not_jointly_contiguous", lane)
            yield run
            run = []
        previous = indices
        run.append(item)
    if run:
        yield run


def _windows_private_directory(path):
    import ctypes
    from ctypes import wintypes

    class SecurityAttributes(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("descriptor", wintypes.LPVOID), ("inherit", wintypes.BOOL)]

    advapi = ctypes.WinDLL("Advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("Kernel32", use_last_error=True)
    convert = advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(wintypes.LPVOID), wintypes.LPVOID)
    convert.restype = wintypes.BOOL
    create = kernel.CreateDirectoryW
    create.argtypes = (wintypes.LPCWSTR, ctypes.POINTER(SecurityAttributes))
    create.restype = wintypes.BOOL
    free = kernel.LocalFree
    free.argtypes = (wintypes.HLOCAL,)
    free.restype = wintypes.HLOCAL
    descriptor = wintypes.LPVOID()
    # Protected DACL: only the owner and SYSTEM may access the directory and its children.
    if not convert(_WINDOWS_PRIVATE_DACL, 1, ctypes.byref(descriptor), None):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        attributes = SecurityAttributes(ctypes.sizeof(SecurityAttributes), descriptor, False)
        if not create(str(path.absolute()), ctypes.byref(attributes)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        free(descriptor)


def _windows_acl_check(*paths):
    if not paths:
        return
    import ctypes
    from ctypes import wintypes as w

    advapi = ctypes.WinDLL("Advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("Kernel32", use_last_error=True)
    ptr = ctypes.POINTER(w.LPVOID)
    get_process = kernel.GetCurrentProcess
    get_process.restype = w.HANDLE
    open_token = advapi.OpenProcessToken
    open_token.argtypes = (w.HANDLE, w.DWORD, ctypes.POINTER(w.HANDLE))
    get_token = advapi.GetTokenInformation
    get_token.argtypes = (w.HANDLE, w.DWORD, w.LPVOID, w.DWORD, ctypes.POINTER(w.DWORD))
    close_handle = kernel.CloseHandle
    close_handle.argtypes = (w.HANDLE,)
    get_security = advapi.GetNamedSecurityInfoW
    get_security.argtypes = (w.LPCWSTR, w.DWORD, w.DWORD, ptr, w.LPVOID, w.LPVOID, w.LPVOID, ptr)
    get_security.restype = w.DWORD
    equal_sid = advapi.EqualSid
    equal_sid.argtypes = (w.LPVOID, w.LPVOID)
    to_sddl = advapi.ConvertSecurityDescriptorToStringSecurityDescriptorW
    to_sddl.argtypes = (w.LPVOID, w.DWORD, w.DWORD, ctypes.POINTER(w.LPWSTR), w.LPVOID)
    free = kernel.LocalFree
    free.argtypes = (w.HLOCAL,)
    free.restype = w.HLOCAL

    token = w.HANDLE()
    if not open_token(get_process(), 8, ctypes.byref(token)):  # TOKEN_QUERY
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        size = w.DWORD()
        get_token(token, 1, None, 0, ctypes.byref(size))  # TokenUser
        buf = ctypes.create_string_buffer(size.value)
        if not get_token(token, 1, buf, size, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        user = ctypes.cast(buf, ptr)[0]
    finally:
        close_handle(token)

    for path in paths:
        owner = w.LPVOID()
        descriptor = w.LPVOID()
        dacl = w.LPWSTR()
        # SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION
        error = get_security(str(path.absolute()), 1, 5, ctypes.byref(owner), None, None, None,
                             ctypes.byref(descriptor))
        if error:
            raise ctypes.WinError(error)
        try:
            if not to_sddl(descriptor, 1, 4, ctypes.byref(dacl), None):
                raise ctypes.WinError(ctypes.get_last_error())
            if not equal_sid(owner, user) or dacl.value != _WINDOWS_PRIVATE_DACL:
                raise ValueError(
                    f"Windows Wikimedia CX workspace must be current-user-owned with a protected owner/SYSTEM DACL: {path}"
                )
        finally:
            if dacl:
                free(ctypes.cast(dacl, w.HLOCAL))
            free(descriptor)


def _git(path, *args):
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    return subprocess.run(["git", "-C", str(path), *args], env=env | {"LC_ALL": "C"}, capture_output=True,
                          check=False, timeout=30)


def assert_git_excluded_workspace(path: Path):
    """Reject a private-write root unless outside Git or its entire directory is ignored and untracked."""
    path = path.resolve()
    ancestor = path
    while not ancestor.is_dir():
        ancestor = ancestor.parent
    result = _git(ancestor, "rev-parse", "--show-toplevel")
    if result.returncode == 128 and b"not a git repository" in result.stderr:
        return
    if result.returncode:
        raise ValueError("cannot establish Git exclusions for the private Wikimedia CX workspace")
    root = Path(os.fsdecode(result.stdout.rstrip(b"\r\n"))).resolve()
    relative = path.relative_to(root).as_posix()
    if relative == "." or _git(root, "check-ignore", "--no-index", "--quiet", "--", relative + "/").returncode:
        raise ValueError("private Wikimedia CX workspace directory must be Git-excluded")
    tracked = _git(root, "--literal-pathspecs", "ls-files", "--cached", "-z", "--", relative)
    if tracked.returncode or tracked.stdout:
        raise ValueError("private Wikimedia CX workspace must not contain tracked files")


@cache
def _windows_file_attributes():
    import ctypes
    from ctypes import wintypes

    function = ctypes.WinDLL("Kernel32", use_last_error=True).GetFileAttributesW
    function.argtypes = (wintypes.LPCWSTR,)
    function.restype = wintypes.DWORD
    return function


def _unlinked_info(path):
    if os.name == "nt":
        import ctypes

        flags = _windows_file_attributes()(str(path.absolute()))
        if flags == 0xFFFFFFFF:
            error = ctypes.get_last_error()
            if error in (2, 3):
                return None
            raise ctypes.WinError(error)
        if flags & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Wikimedia CX path component must not be a symbolic link or reparse point: {path}")
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode) or (os.name == "nt" and
                                     info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"Wikimedia CX path component must not be a symbolic link or reparse point: {path}")
    return info


def _create_private_dir(path):
    if os.name == "nt":
        _windows_private_directory(path)
    elif os.name == "posix":
        path.mkdir(mode=0o700)
    else:
        raise ValueError("private Wikimedia CX workspace is not supported on this platform")


def _private_dir_shape(path, info):
    if info is None or not stat.S_ISDIR(info.st_mode):
        raise ValueError("Wikimedia CX workspace must be a private directory")
    if os.name == "posix" and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
        raise ValueError("Wikimedia CX workspace parent must be private and owned by the current user")


def private_workspace(path: Path, *, create: bool = False):
    """Verify a reserved private workspace, creating it securely if requested."""
    if ".." in path.parts:
        raise ValueError("parent traversal is not allowed in a Wikimedia CX workspace path")
    for component in reversed(path.absolute().parents):
        _unlinked_info(component)
    info = _unlinked_info(path)
    assert_git_excluded_workspace(path)
    if create and info is None:
        _create_private_dir(path)
        info = _unlinked_info(path)
    _private_dir_shape(path, info)
    if os.name == "nt":
        _windows_acl_check(path)


@contextmanager
def _scratch(scratch):
    private_workspace(scratch.parent)
    if os.name == "nt":
        _windows_private_directory(scratch)
    elif os.name == "posix":
        scratch.mkdir(mode=0o700)
    else:
        raise ValueError("private Wikimedia CX scratch is not supported on this platform")
    path = scratch / "stage.sqlite"
    try:
        if os.name == "nt":
            _windows_acl_check(scratch)
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            if os.name == "posix":
                os.fchmod(fd, 0o600)
                if stat.S_IMODE(scratch.stat().st_mode) & 0o077:
                    raise ValueError("Wikimedia CX scratch directory permissions are not private")
        finally:
            os.close(fd)
        yield path
    finally:
        path.unlink(missing_ok=True)
        scratch.rmdir()


def iter_candidates(
    inventory: Inventory, dumps: Iterable[tuple[Path, DumpPin]], evidence_path: Path, evidence_sha256: str,
    *, scratch: Path, receipts: Receipts, protected_work_keys: Iterable[str] = (),
) -> Iterator[dict]:
    """Yield eligible Base candidates from pinned files; see the scoped importer guide for evidence JSONL."""
    with _scan_inventory(inventory, dumps, evidence_path, evidence_sha256, scratch, receipts, protected_work_keys) as (
        db, pins
    ):
        digest = sha256()
        for row in _candidates(db, inventory, pins, evidence_sha256, receipts):
            digest.update((encode(row) + "\n").encode("utf-8"))
            receipts.emitted_rows += 1
            yield row
        receipts.emitted_sha256 = digest.hexdigest()
    receipts.complete = True


@contextmanager
def _scan_inventory(inventory, dumps, evidence_path, evidence_sha256, scratch, receipts, protected_work_keys=()):
    if receipts.complete or receipts.counts or receipts.inputs:
        raise ValueError("expected a fresh Wikimedia CX Receipts")
    with _scratch(scratch) as path, closing(sqlite3.connect(path)) as db:
        db.executescript("""
            PRAGMA cache_size=-8192;
            PRAGMA journal_mode=OFF;
            PRAGMA temp_store=MEMORY;
            CREATE TABLE meta(tid TEXT PRIMARY KEY, payload BLOB, conflict INTEGER DEFAULT 0) WITHOUT ROWID;
            CREATE TABLE publication_refs(tid TEXT, ref TEXT, PRIMARY KEY(tid, ref)) WITHOUT ROWID;
            CREATE TABLE seen(id TEXT PRIMARY KEY) WITHOUT ROWID;
            CREATE TABLE works(key TEXT PRIMARY KEY, tid TEXT) WITHOUT ROWID;
            CREATE TABLE protected(key TEXT PRIMARY KEY) WITHOUT ROWID;
        """)
        db.executemany("INSERT OR IGNORE INTO protected VALUES (?)", ((key,) for key in protected_work_keys))
        _stage_evidence(db, evidence_path, evidence_sha256, receipts)
        pins = _stage_dumps(db, inventory, dumps, receipts)
        receipts.inputs["evidence_sha256"] = evidence_sha256
        yield db, pins


def _evidence_parts(row):
    origin = row.get("review_origin")
    if not isinstance(origin, dict):
        return row, ()
    references = origin.get("publication_captures", [])
    if not isinstance(references, list):
        raise ValueError("publication capture references must be an array")
    if "publication_capture" in origin:
        references = [*references, origin["publication_capture"]]
    if not all(isinstance(ref, dict) and _sha(ref.get("sha256")) and isinstance(ref.get("url"), str) and
               isinstance(ref.get("retrieved_utc"), str) for ref in references):
        raise ValueError("invalid Wikimedia publication capture reference")
    details = {key: val for key, val in origin.items() if key not in ("publication_captures", "publication_capture")}
    stable = {key: val for key, val in row.items() if key != "review_origin"}
    if details:
        stable["review_origin"] = details
    return stable, references


def _stage_evidence(db, path, digest, receipts):
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > _MAX_EXPANDED:
            raise ValueError("oversized Wikimedia CX evidence artifact")
        _verified(stream, size, digest)
        for payload in iter(lambda: stream.readline(_MAX_TRANSLATION + 1), b""):
            if len(payload) > _MAX_TRANSLATION:
                raise ValueError("oversized Wikimedia CX evidence row")
            row = _load(payload)
            publication = row.get("publication") if isinstance(row, dict) else None
            tid = _id(publication.get("translationId")) if isinstance(publication, dict) else None
            if tid is None:
                receipts.add("evidence_invalid_translation_id")
                continue
            shape, refs = _evidence_parts(row)
            payload = encode(shape)
            existing = db.execute("SELECT payload FROM meta WHERE tid=?", (tid,)).fetchone()
            if existing is None:
                db.execute("INSERT INTO meta(tid,payload) VALUES (?,?)", (tid, payload))
            elif existing[0] == payload:
                receipts.add("evidence_identical_observation_deduplicated")
            else:
                db.execute("UPDATE meta SET conflict=1 WHERE tid=?", (tid,))
            db.executemany("INSERT OR IGNORE INTO publication_refs VALUES (?,?)", ((tid, encode(ref)) for ref in refs))


def _stage_dumps(db, inventory, dumps, receipts):
    db.execute("""CREATE TABLE sections(tid TEXT, sid TEXT, name TEXT, idx INTEGER, lane TEXT, payload BLOB,
                  PRIMARY KEY(tid, sid, name, idx)) WITHOUT ROWID""")
    pins = {}
    for path, pin in dumps:
        if (pin.release != inventory.release or pin.size != inventory.sizes.get(pin.name) or pin.name in pins
                or not re.fullmatch(_FILE, pin.name) or not 0 < pin.size <= _MAX_COMPRESSED):
            raise ValueError("unexpected or duplicate Wikimedia CX dump pin")
        pins[pin.name] = pin
        with path.open("rb") as raw:
            _verified(raw, pin.size, pin.sha256)
            with GzipFile(fileobj=raw) as gz:
                for i, row in enumerate(_records(gz), 1):
                    lane = (row.get("sourceLanguage"), row.get("targetLanguage"))
                    if lane not in LANES:
                        receipts.add("section_outside_lanes")
                        continue
                    match = _SECTION.fullmatch(row["id"]) if isinstance(row.get("id"), str) else None
                    if not match:
                        receipts.add("section_invalid_id", lane)
                        continue
                    if inventory.lane_files[lane] != pin.name:
                        raise ValueError(f"CX lane {'-'.join(lane)} unexpectedly present in {pin.name}")
                    receipts.add("section_in_scope", lane)
                    db.execute("INSERT INTO sections VALUES (?,?,?,?,?,?)",
                               (*match.groups(), pin.name, i, "-".join(lane), encode(row)))
    if set(pins) != inventory.sizes.keys():
        raise ValueError("Wikimedia CX input does not include all inventoried project shards")
    receipts.inputs.update(
        release=inventory.release, inventory_sha256=inventory.sha256,
        lane_files={"-".join(lane): name for lane, name in inventory.lane_files.items()},
        dumps={name: {"sha256": pin.sha256, "size": pin.size, "url": pin.url}
               for name, pin in sorted(pins.items())},
    )
    return pins


def _translation_groups(db, receipts):
    rows = db.execute("SELECT tid,sid,name,idx,payload,lane FROM sections ORDER BY tid,sid,name,idx")
    for tid, group in groupby(rows, key=lambda row: row[0]):
        receipts.add("translation_in_scope")
        parts = []
        size = 0
        directions = set()
        for *part, lane_label in group:
            directions.add(lane_label)
            size += len(part[-1])
            if size <= _MAX_TRANSLATION:
                parts.append(part)
        if len(directions) != 1:
            receipts.add("translation_conflicting_direction")
            continue
        lane = tuple(next(iter(directions)).split("-"))
        receipts.add("translation_in_lane", lane)
        if size > _MAX_TRANSLATION:
            receipts.add("translation_oversized", lane)
            continue
        yield lane, tid, parts


def _revision_runs(db, inventory, receipts, *, private_discovery=False):
    for lane, tid, parts in _translation_groups(db, receipts):
        found = db.execute("SELECT payload,conflict FROM meta WHERE tid=?", (tid,)).fetchone()
        if not found or found[1]:
            receipts.add("translation_conflicting_publication" if found else "translation_missing_publication", lane)
            continue
        evidence = json.loads(found[0])
        captures = sorted(sha256(ref.encode()).hexdigest() for (ref,) in db.execute(
            "SELECT ref FROM publication_refs WHERE tid=? LIMIT 4097", (tid,)
        ))
        if len(captures) > 4096:
            receipts.add("translation_publication_capture_refs_oversized", lane)
            continue
        meta = evidence["publication"]
        if (meta.get("sourceLanguage"), meta.get("targetLanguage")) != lane:
            receipts.add("translation_publication_direction_mismatch", lane)
            continue
        if not _date(meta.get("publishedDate"), "%Y%m%d%H%M%S") or meta["publishedDate"][:8] > inventory.release:
            receipts.add("translation_publication_date_unverified", lane)
            continue
        articles = [
            _article(meta, evidence.get(role), role, lang)
            for role, lang in zip(("source", "target"), lane, strict=True)
        ]
        failures = {reason for _, reason in articles if reason}
        if failures:
            for reason in failures:
                receipts.add(reason, lane)
            continue
        source, target = (article for article, _ in articles)
        positions = (source[1], target[1])
        keys = sorted(set(source[2] + target[2]))
        if any(db.execute("SELECT 1 FROM protected WHERE key=?", (key,)).fetchone() for key in keys):
            receipts.add("translation_protected_work_overlap", lane)
            continue
        sections = _sections(parts, positions, _corroborations(evidence), receipts, lane,
                             private_discovery=private_discovery)
        for run in _runs(sections, receipts, lane):
            yield lane, tid, run, source[0], target[0], keys, meta, captures


def _candidates(db, inventory, pins, evidence_sha256, receipts):
    for lane, tid, run, source, target, keys, meta, captures in _revision_runs(db, inventory, receipts):
        pin = pins[run[0][2]]
        row, reversed_id = _base_row(lane, tid, run, source, target, keys, meta, pin,
                                     inventory.sha256, evidence_sha256, captures)
        if not row:
            receipts.add("candidate_zero_base_length", lane)
            continue
        if db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (row["id"],)).rowcount == 0:
            receipts.add("candidate_duplicate_directed_content", lane)
            continue
        if db.execute("SELECT 1 FROM seen WHERE id=?", (reversed_id,)).fetchone():
            receipts.add("candidate_reversed_content_retained", lane)
        if any(db.execute("SELECT 1 FROM works WHERE key=? AND tid<>?", (key, tid)).fetchone() for key in keys):
            receipts.add("candidate_same_work_retained", lane)
        db.executemany("INSERT OR IGNORE INTO works VALUES (?,?)", ((key, tid) for key in keys))
        receipts.add(f"candidate_{row['tier']}_{'contiguous' if row['merged'] else 'native'}", lane)
        for section in run:
            receipts.add(f"section_{section[-2]}", lane)
        yield row


def _base_row(lane, tid, run, source, target, keys, meta, pin, inventory_sha256, evidence_sha256, captures):
    texts = tuple(" ".join(section[4][side] for section in run) for side in (0, 1))
    side, unit = counting_side(lane)
    count = count_units(texts[side], unit)
    if not count:
        return None, None
    pair = "-".join(lane)
    directed = tuple(zip(lane, texts, strict=True))
    row = {
        "id": fingerprint((SOURCE, directed)), "source": SOURCE, "pair": pair, "tier": tier_for(count),
        "split": "train", "origin": "excerpt", "merged": len(run) > 1, "alignment_evidence": EVIDENCE,
        "length": {"side": lane[side], "unit": unit, "count": count},
        "sides": [{"language": lang, "role": role, "text": text} for (lang, text), role in
                  zip(directed, ("original_source", "published_target"), strict=True)],
        "provenance": _revision_provenance(tid, run, source, target, keys, meta, pin, inventory_sha256,
                                           evidence_sha256, captures, directed),
    }
    return row, fingerprint((SOURCE, directed[::-1]))


def _revision_provenance(tid, run, source, target, keys, meta, pin, inventory_sha256, evidence_sha256, captures, directed):
    work = fingerprint((SOURCE, sorted((article["language"], article["page_id"]) for article in (source, target))))
    return {
        "repo": DUMP_ROOT, "revision": pin.release, "path": pin.name,
        "raw_location": [section[3] for section in run], "work_fingerprint": work,
        "source_detail": {
            "translation_id": tid, "cx_publication": meta, "original_source": source, "published_target": target,
            "dump_url": pin.url, "dump_sha256": pin.sha256, "dump_size": pin.size,
            "inventory_sha256": inventory_sha256, "evidence_sha256": evidence_sha256, "work_keys": keys,
            "publication_capture_ref_sha256": captures,
            "human_verified": False, "ordered_positions": "zero_based_verified_revision_block_index",
            "human_corroboration_scope": "section_origin_or_post_edit_only_not_translation_quality",
            "undirected_content_fingerprint": fingerprint(sorted(directed)),
        },
        "constituents": [
            {"key": section[1], "spans": [[index, index + 1] for index in section[0]],
             "dump_record": section[3], "mt_engine": section[5], "mt_status": section[6],
             "human_corroboration": section[7]} for section in run
        ],
    }
