"""Stage native CX JSONLs from a pinned official Wikimedia text dump."""

from __future__ import annotations

import gzip
import json
import os
import re
import sqlite3
import time
import zlib
from collections.abc import Iterator
from contextlib import closing
from datetime import datetime
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import requests

from . import cx

_CHUNK = 1 << 20
_MAX_RECORD = 16 << 20
_MAX_DOCUMENT = 64 << 20
_WHITESPACE = re.compile(r"[ \r\n\t]*")
_AGGREGATE = "cx-corpora._2_.text.json.gz"
_TRANSIENT = {408, 429, 500, 502, 503, 504}


def validate_snapshot(value: Any) -> str:
    if isinstance(value, str) and re.fullmatch(r"[0-9]{8}", value):
        try:
            datetime.strptime(value, "%Y%m%d")
            return value
        except ValueError:
            pass
    raise ValueError("acquisition.cx_snapshot must be a pinned Wikimedia dump date (YYYYMMDD)")


def _download(session: requests.Session, url: str, dest: Path) -> bool:
    for attempt in range(4):
        delay = 4 * (attempt + 1)
        try:
            with session.get(url, stream=True, timeout=(15, 120)) as response:
                if response.status_code in {404, 410}:
                    return False
                retry_after = response.headers.get("Retry-After", "")
                if retry_after.isascii() and retry_after.isdecimal():
                    delay = max(delay, min(120, int(retry_after)))
                response.raise_for_status()
                with dest.open("wb") as stream:
                    for chunk in response.iter_content(chunk_size=_CHUNK):
                        stream.write(chunk)
                return True
        except requests.HTTPError as exc:
            if exc.response is None or exc.response.status_code not in _TRANSIENT or attempt == 3:
                raise
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            if attempt == 3:
                raise
        time.sleep(delay)
    raise AssertionError("download retry loop did not return")


def _dump_records(path: Path) -> Iterator[dict[str, Any]]:
    """Read a gzip JSON array incrementally and validate its closing delimiter and gzip trailer."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        buffer = ""
        pos = 0

        def peek() -> str:
            nonlocal buffer, pos
            while True:
                match = _WHITESPACE.match(buffer, pos)
                assert match is not None
                pos = match.end()
                if pos < len(buffer):
                    return buffer[pos]
                buffer, pos = stream.read(_CHUNK), 0
                if not buffer:
                    return ""

        if peek() != "[":
            raise ValueError("expected a CX dump JSON array")
        pos += 1
        decoder = json.JSONDecoder()
        if peek() != "]":
            while True:
                if peek() != "{":
                    raise ValueError("expected a CX dump record object")
                while True:
                    try:
                        record, end = decoder.raw_decode(buffer, pos)
                    except json.JSONDecodeError as exc:
                        buffer, pos = buffer[pos:], 0
                        chunk = stream.read(min(_CHUNK, _MAX_RECORD - len(buffer)))
                        if not chunk:
                            raise ValueError("malformed or oversized CX dump record") from exc
                        buffer += chunk
                    else:
                        pos = end
                        yield record
                        break
                if peek() != ",":
                    break
                pos += 1
        if peek() != "]":
            raise ValueError("expected closing CX dump array delimiter")
        pos += 1
        if peek():
            raise ValueError("unexpected content after CX dump array")


def _write_docs(dump: Path, database: Path, output: Path, lang: str, metadata: list[dict[str, Any]]) -> None:
    by_id = {str(row["translationId"]): row for row in metadata}
    joined = 0
    # Records for one translation need not be adjacent; keep the sort and full dump on disk.
    with closing(sqlite3.connect(database)) as db, output.open("w", encoding="utf-8") as stream:
        db.execute("PRAGMA cache_size = -8192")
        db.execute("CREATE TABLE sections (tid TEXT, seq INTEGER, payload TEXT, PRIMARY KEY (tid, seq)) WITHOUT ROWID")
        for seq, record in enumerate(_dump_records(dump)):
            if record.get("sourceLanguage") != "en" or record.get("targetLanguage") != lang:
                continue
            tid, sep, sid = str(record.get("id", "")).partition("/")
            if not tid or not sep or not sid:
                raise ValueError(f"invalid CX section ID: {record.get('id')!r}")
            db.execute("INSERT INTO sections VALUES (?, ?, ?)", (tid, seq, json.dumps(record, ensure_ascii=False)))
        rows = db.execute("SELECT tid, payload FROM sections ORDER BY tid, seq")
        for tid, group in groupby(rows, key=lambda row: row[0]):
            records = []
            size = 0
            for _, payload in group:
                size += len(payload)
                if size > _MAX_DOCUMENT:
                    raise ValueError(f"oversized CX translation {tid}")
                records.append(json.loads(payload))
            docs = cx.reconstruct_docs(records)
            entry = by_id.get(tid)
            cx.attach_metadata(docs, [entry] if entry is not None else [])
            joined += entry is not None
            stream.write(json.dumps(docs[0], ensure_ascii=False) + "\n")
        if not joined:
            raise ValueError("no dump documents matched published Wikimedia CX metadata")
        stream.flush()
        os.fsync(stream.fileno())


def prepare(lang: str, snapshot: str, dest: Path) -> None:
    """Publish a complete missing JSONL without replacing even a concurrently created input."""
    validate_snapshot(snapshot)
    if not re.fullmatch(r"[a-z][a-z0-9-]*", lang):
        raise ValueError(f"unsafe Wikimedia CX target language: {lang!r}")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".cx-stage-", dir=dest.parent) as stage, cx._session() as session:
            work = Path(stage)
            dump = work / "dump.json.gz"
            base = f"{cx.DUMP_INDEX}{snapshot}/"
            if not _download(session, base + cx.dump_filename("en", lang), dump):
                if not _download(session, base + _AGGREGATE, dump):
                    raise ValueError("Wikimedia provides neither the pair dump nor an aggregate")
            metadata = cx.fetch_published_translations("en", lang)
            output = work / "native.jsonl"
            _write_docs(dump, work / "sections.sqlite", output, lang, metadata)
            os.link(output, dest)
    except (OSError, EOFError, ValueError, RuntimeError, KeyError, TypeError, AttributeError,
            sqlite3.Error, requests.RequestException, zlib.error) as exc:
        raise ValueError(f"cannot stage Wikimedia CX en→{lang} snapshot {snapshot} at {dest}: {exc}") from exc
