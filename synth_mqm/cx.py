"""Read Wikipedia Content Translation (CX) corpora and rebuild long documents.

Data source: https://www.mediawiki.org/wiki/Content_translation/Published_translations
Dumps:       https://dumps.wikimedia.org/other/contenttranslation/<YYYYMMDD>/

Each dump record is one section:
    {"id": "<translationId>/<sectionId>", "sourceLanguage": ..., "targetLanguage": ...,
     "source": {"content": ...}, "mt": {"engine": ..., "content": ...} | None,
     "target": {"content": ...}}
`target` is the published human-edited translation; `mt` is the raw machine translation
(if the translator used one). Grouping records by translationId rebuilds the full document.
"""

from __future__ import annotations

import difflib
import gzip
import json
import re
import time
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

API_URL = "https://en.wikipedia.org/w/api.php"
DUMP_INDEX = "https://dumps.wikimedia.org/other/contenttranslation/"
USER_AGENT = "SynthMQM/0.1 (https://github.com/MohammadKhodadad/synth-mqm)"
SENT_SPLIT = re.compile(r"(?<=[.!?…])[\"'»”’)\]]*\s+")


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def _get_json(session: requests.Session, params: dict[str, Any], retries: int = 8) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            r = session.get(API_URL, params=params, timeout=90)
            if r.status_code == 429:
                wait = float(r.headers.get("Retry-After") or 15) + 2
                last_exc = RuntimeError(f"429 Too Many Requests; sleeping {wait:.0f}s")
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(min(60, 4 * (attempt + 1)))
    raise RuntimeError(f"API request failed: {params}: {last_exc}")


def fetch_published_translations(from_lang: str, to_lang: str, cache_path: Path | None = None) -> list[dict[str, Any]]:
    """All cxpublishedtranslations entries for a language pair (paginated, 500/page)."""
    if cache_path and cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    session = _session()
    out: list[dict[str, Any]] = []
    offset = 0
    seen: set[str] = set()
    while True:
        data = _get_json(
            session,
            {
                "action": "query",
                "list": "cxpublishedtranslations",
                "from": from_lang,
                "to": to_lang,
                "limit": 500,
                "offset": offset,
                "format": "json",
            },
        )
        result = data.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("translations"), list):
            raise ValueError("unexpected cxpublishedtranslations response")
        batch = result["translations"]
        if not batch:
            break
        fresh = 0
        for t in batch:
            if not isinstance(t, dict) or not t.get("translationId"):
                raise ValueError("missing translationId in cxpublishedtranslations response")
            tid = str(t["translationId"])
            if tid not in seen:
                seen.add(tid)
                out.append(t)
                fresh += 1
        if len(batch) < 500 or fresh == 0:
            break
        offset += len(batch)
        # Be polite to the Wikimedia API: one page per ~1.5s avoids 429s on large pairs.
        time.sleep(1.5)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def latest_dump_snapshot() -> str:
    """Return the newest YYYYMMDD folder under the contenttranslation dumps index."""
    session = _session()
    r = session.get(DUMP_INDEX, timeout=60)
    r.raise_for_status()
    dates = sorted(set(re.findall(r'href="(\d{8})/"', r.text)))
    if not dates:
        raise RuntimeError("No dump snapshots found")
    return dates[-1]


def dump_filename(from_lang: str, to_lang: str) -> str:
    return f"cx-corpora.{from_lang}2{to_lang}.text.json.gz"


def download_dump(
    from_lang: str,
    to_lang: str,
    out_dir: Path,
    snapshot: str | None = None,
) -> tuple[Path, str]:
    """Download the text JSON dump for a directed pair. Falls back to the aggregated file."""
    snapshot = snapshot or latest_dump_snapshot()
    out_dir.mkdir(parents=True, exist_ok=True)
    session = _session()

    candidates = [dump_filename(from_lang, to_lang), "cx-corpora._2_.text.json.gz"]
    last_exc: Exception | None = None
    for name in candidates:
        dest = out_dir / name
        if dest.exists() and dest.stat().st_size > 0:
            return dest, snapshot
        url = f"{DUMP_INDEX}{snapshot}/{name}"
        try:
            with session.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            fh.write(chunk)
                tmp.replace(dest)
                return dest, snapshot
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if dest.exists():
                dest.unlink(missing_ok=True)
    raise RuntimeError(f"Could not download dump for {from_lang}->{to_lang}: {last_exc}")


def load_dump_records(path: Path, from_lang: str, to_lang: str) -> list[dict[str, Any]]:
    """Load dump records; keep only records of the requested pair."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"Unexpected dump format in {path}")
    return [d for d in data if d.get("sourceLanguage") == from_lang and d.get("targetLanguage") == to_lang]


def _words(text: str) -> int:
    return len(text.split())


def _sentences(text: str) -> int:
    text = text.strip()
    if not text:
        return 0
    return max(1, len(SENT_SPLIT.split(text)))


def edit_ops(a: list[str], b: list[str]) -> tuple[int, int]:
    """(edits, len(b_words)) using SequenceMatcher opcodes; edits = substituted/inserted/deleted words."""
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    edits = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        edits += max(i2 - i1, j2 - j1)
    return edits, len(a)


def reconstruct_docs(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group section records by translationId and rebuild source / mt / target documents."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        rid = str(rec.get("id", ""))
        if "/" not in rid:
            continue
        tid = rid.split("/", 1)[0]
        grouped[tid].append(rec)

    docs: list[dict[str, Any]] = []
    for tid, recs in grouped.items():
        sections: list[dict[str, Any]] = []
        for i, rec in enumerate(recs):
            src = ((rec.get("source") or {}).get("content") or "").strip()
            tgt = ((rec.get("target") or {}).get("content") or "").strip()
            mt_obj = rec.get("mt")
            mt = None
            engine = None
            if isinstance(mt_obj, dict):
                mt = (mt_obj.get("content") or "").strip()
                engine = mt_obj.get("engine")
            elif isinstance(mt_obj, str):
                mt = mt_obj.strip()
            sections.append(
                {
                    "seq": i,
                    "section_id": str(rec.get("id", "")).split("/", 1)[-1],
                    "source": src,
                    "mt": mt if mt else None,
                    "mt_engine": engine,
                    "target": tgt,
                }
            )

        nonempty = [s for s in sections if s["source"] or s["target"]]
        src_parts = [s["source"] for s in nonempty if s["source"]]
        tgt_parts = [s["target"] for s in nonempty if s["target"]]
        mt_parts = [s["mt"] for s in nonempty if s["mt"]]

        source_text = "\n\n".join(src_parts)
        target_text = "\n\n".join(tgt_parts)
        mt_text = "\n\n".join(mt_parts)

        src_words = _words(source_text)
        tgt_words = _words(target_text)
        mt_words = _words(mt_text)

        # MT coverage over non-empty source sections
        src_sections = [s for s in nonempty if s["source"]]
        mt_sections = [s for s in src_sections if s["mt"]]
        mt_cov_sections = (len(mt_sections) / len(src_sections)) if src_sections else 0.0
        src_words_in_mt = sum(_words(s["source"]) for s in mt_sections)
        mt_cov_words = (src_words_in_mt / src_words) if src_words else 0.0

        # Post-edit effort on MT sections: word-level edit distance / target words
        edits_total = 0
        tgt_words_mt = 0
        mt_engine_counter: dict[str, int] = defaultdict(int)
        for s in mt_sections:
            a = s["mt"].split()
            b = s["target"].split() if s["target"] else []
            edits, _ = edit_ops(a, b)
            edits_total += edits
            tgt_words_mt += len(b) if b else 0
            if s.get("mt_engine"):
                mt_engine_counter[s["mt_engine"]] += 1
        pe_edit_rate = (edits_total / tgt_words_mt) if tgt_words_mt else None

        docs.append(
            {
                "doc_id": tid,
                "source_lang": recs[0].get("sourceLanguage"),
                "target_lang": recs[0].get("targetLanguage"),
                "source_text": source_text,
                "mt_text": mt_text,
                "target_text": target_text,
                "sections": sections,
                "stats": {
                    "n_records": len(sections),
                    "n_nonempty_sections": len(nonempty),
                    "n_source_sections": len(src_sections),
                    "n_target_sections": len(tgt_parts),
                    "n_mt_sections": len(mt_sections),
                    "source_words": src_words,
                    "target_words": tgt_words,
                    "mt_words": mt_words,
                    "source_chars": len(source_text),
                    "target_chars": len(target_text),
                    "mt_coverage_sections": round(mt_cov_sections, 4),
                    "mt_coverage_words": round(mt_cov_words, 4),
                    "target_source_length_ratio": round(tgt_words / src_words, 3) if src_words else None,
                    "pe_edit_rate_mt_to_target": round(pe_edit_rate, 4) if pe_edit_rate is not None else None,
                    "source_sentences_approx": _sentences(source_text),
                    "target_sentences_approx": _sentences(target_text),
                    "mt_engines": dict(mt_engine_counter),
                },
            }
        )
    docs.sort(key=lambda d: d["doc_id"])
    return docs


# Namespace prefixes to drop when checking that titles are main-namespace articles.
NAMESPACE_PREFIXES = {
    "en": ["user:", "user talk:", "wikipedia:", "wikipedia talk:", "talk:", "category:", "template:",
           "template talk:", "file:", "file talk:", "help:", "portal:", "draft:", "draft talk:", "book:"],
    "is": ["notandi:", "notandaspjall:", "wikipedia:", "wikipediaspjall:", "spjall:", "flokkur:",
           "flokkaspjall:", "snið:", "sniðaspjall:", "hjálp:", "hjálparspjall:", "mynd:", "myndaspjall:",
           "gátt:", "fyrirmynd:"],
}


_LISTLIKE_RE = re.compile(
    r"(disambiguation|aðgreining|list of|listi yfir|timeline|tímatal|bibliography|heimildaskrá)",
    re.IGNORECASE,
)


def title_in_main_namespace(title: str | None, lang: str) -> bool:
    if not title:
        return False
    low = title.strip().lower()
    prefixes = NAMESPACE_PREFIXES.get(lang, ["user:", "talk:", "wikipedia:", "category:", "template:", "draft:"])
    if any(low.startswith(p) for p in prefixes):
        return False
    # Sub-pages (e.g. "Article/Archive") are usually drafts / fragments; drop for now.
    if "/" in title:
        return False
    return True


def attach_metadata(docs: list[dict[str, Any]], metadata: Iterable[dict[str, Any]]) -> None:
    """Join cxpublishedtranslations metadata by translationId, add a `meta` dict and `main_namespace`."""
    meta_by_id = {str(m.get("translationId")): m for m in metadata}
    for doc in docs:
        m = meta_by_id.get(str(doc["doc_id"]))
        if not m:
            doc["meta"] = None
            doc["main_namespace"] = False
            continue
        doc["meta"] = {
            "translationId": str(m.get("translationId")),
            "sourceTitle": m.get("sourceTitle"),
            "targetTitle": m.get("targetTitle"),
            "sourceURL": ("https:" + m.get("sourceURL", "")) if m.get("sourceURL") else None,
            "targetURL": ("https:" + m.get("targetURL", "")) if m.get("targetURL") else None,
            "publishedDate": m.get("publishedDate"),
            "sourceRevisionId": m.get("sourceRevisionId"),
            "targetRevisionId": m.get("targetRevisionId"),
            "stats": m.get("stats"),
        }
        doc["main_namespace"] = bool(
            title_in_main_namespace(m.get("sourceTitle"), doc.get("source_lang", "en"))
            and title_in_main_namespace(m.get("targetTitle"), doc.get("target_lang", ""))
        )


def is_pilot_doc(
    doc: dict[str, Any],
    *,
    min_source_words: int = 600,
    min_sections: int = 8,
    min_mt_coverage_words: float = 0.95,
    min_length_ratio: float = 0.5,
    max_length_ratio: float = 2.0,
    min_pe_edit_rate: float = 0.05,
    max_pe_edit_rate: float = 0.9,
    exclude_list_like: bool = True,
) -> bool:
    """Selection rules for a usable long document (with full raw MT coverage)."""
    st = doc["stats"]
    if not doc.get("main_namespace"):
        return False
    if exclude_list_like:
        meta = doc.get("meta") or {}
        titles = f"{meta.get('sourceTitle') or ''}\n{meta.get('targetTitle') or ''}"
        if _LISTLIKE_RE.search(titles):
            return False
    if st["source_words"] < min_source_words or st["target_words"] < min_source_words * min_length_ratio:
        return False
    if st["n_source_sections"] < min_sections:
        return False
    if st["mt_coverage_words"] < min_mt_coverage_words:
        return False
    ratio = st["target_source_length_ratio"]
    if ratio is None or not (min_length_ratio <= ratio <= max_length_ratio):
        return False
    pe = st["pe_edit_rate_mt_to_target"]
    if pe is None or not (min_pe_edit_rate <= pe <= max_pe_edit_rate):
        return False
    return True


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
