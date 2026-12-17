"""Wikipedia page acquisition for the multilingual triplet pipeline (MediaWiki API).

For every configured English anchor title this module:
1. resolves the per-language article titles via English Wikipedia langlinks
   (``action=query&titles=<en title>&prop=langlinks&lllimit=500&redirects=1``);
2. fetches each language's current plain-text extract + revision metadata
   (``action=query&titles=<lang title>&prop=extracts|revisions&explaintext=1&exsectionformat=plain&
   rvprop=ids|timestamp&redirects=1``) from ``https://<lang>.wikipedia.org/w/api.php``.

Politeness / robustness:
* at most one request per ``min_interval_sec`` (default 2.0 s) via a shared rate limiter;
* HTTP 429 is retried with exponential backoff that respects ``Retry-After`` (and never sleeps less
  than the backoff step); 5xx / transport errors are retried with exponential backoff too;
* descriptive User-Agent;
* raw JSON is cached per (lang, title) under ``data/raw/wikipedia_pages/<lang>/<safe-title>.json``
  (langlinks under ``data/raw/wikipedia_pages/_langlinks/``) with ``retrieved_at``, resolved title,
  URL, revision id, revision timestamp and extract text. Cached pages are reused on rerun so no
  duplicate requests are made unless ``refresh=True``.

The human translations used by the triplet pipeline are these current Wikipedia article revisions
(plain-text extracts, CC BY-SA 4.0), not CX raw-MT pairs.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

from .perturb import word_count

USER_AGENT = "synth-mqm-triplets/0.1 (research dataset builder; polite rate-limited client)"
API_TEMPLATE = "https://{lang}.wikipedia.org/w/api.php"
DEFAULT_MIN_INTERVAL = 2.0

# Indirection so tests can disable sleeping without patching the global time module.
_sleep = time.sleep


class WikipediaAcquisitionError(RuntimeError):
    """Raised when required Wikipedia pages cannot be fetched or validated."""


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def page_url(lang: str, title: str) -> str:
    return f"https://{lang}.wikipedia.org/wiki/{quote(str(title).replace(' ', '_'), safe='')}"


def _safe_filename(title: str) -> str:
    """Filesystem-safe, collision-resistant cache filename for an arbitrary (Unicode) title."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(title)).strip("._-")[:70] or "page"
    digest = hashlib.sha1(str(title).encode("utf-8")).hexdigest()[:10]
    return f"{slug}-{digest}.json"


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{time.time_ns()}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class RateLimiter:
    """Minimum-interval limiter shared by every request of one acquisition run."""

    def __init__(self, min_interval: float = DEFAULT_MIN_INTERVAL):
        self.min_interval = max(0.0, float(min_interval))
        self._last: float | None = None

    def wait(self) -> None:
        if self.min_interval > 0 and self._last is not None:
            remaining = self.min_interval - (time.monotonic() - self._last)
            if remaining > 0:
                _sleep(remaining)
        self._last = time.monotonic()


def _first_page(data: dict[str, Any]) -> dict[str, Any]:
    pages = (data.get("query") or {}).get("pages")
    if isinstance(pages, list):
        return pages[0] if pages else {}
    if isinstance(pages, dict):
        return next(iter(pages.values()), {})
    return {}


def _get_json(
    session: Any,
    url: str,
    params: dict[str, Any],
    *,
    limiter: RateLimiter | None = None,
    retries: int = 6,
    timeout: float = 60.0,
    backoff_base: float = 5.0,
    max_wait: float = 120.0,
    stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Polite GET returning parsed JSON, retrying 429/5xx/transport errors with backoff."""
    last_exc: Exception | None = None
    for attempt in range(max(1, int(retries))):
        if limiter is not None:
            limiter.wait()
        if stats is not None:
            stats["http_requests"] = stats.get("http_requests", 0) + 1
        try:
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code == 429:
                if stats is not None:
                    stats["rate_limit_429"] = stats.get("rate_limit_429", 0) + 1
                retry_after: float | None = None
                header = resp.headers.get("Retry-After") if resp.headers else None
                if header is not None:
                    try:
                        retry_after = float(header)
                    except (TypeError, ValueError):
                        retry_after = None
                backoff = backoff_base * (2 ** attempt)
                wait = min(max_wait, max(retry_after if retry_after is not None else 0.0, backoff))
                last_exc = RuntimeError(f"HTTP 429 Too Many Requests; sleeping {wait:.1f}s")
                if attempt + 1 < retries:
                    _sleep(wait)
                continue
            if resp.status_code in (500, 502, 503, 504):
                if stats is not None:
                    stats["http_errors"] = stats.get("http_errors", 0) + 1
                wait = min(max_wait, backoff_base * (2 ** attempt))
                last_exc = RuntimeError(f"HTTP {resp.status_code} from Wikipedia API")
                if attempt + 1 < retries:
                    _sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if stats is not None:
                stats["http_errors"] = stats.get("http_errors", 0) + 1
            if attempt + 1 < retries:
                wait = min(max_wait, backoff_base * (2 ** attempt))
                _sleep(wait)
    raise WikipediaAcquisitionError(
        f"Wikipedia API request failed after {retries} attempt(s): {url} "
        f"(titles={params.get('titles')!r}, prop={params.get('prop')!r}): {last_exc}"
    )


def resolve_langlinks(
    en_title: str,
    *,
    session: Any,
    limiter: RateLimiter | None,
    raw_root: Path,
    refresh: bool = False,
    stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Resolve an English title -> per-language titles (cached under ``_langlinks/``)."""
    path = raw_root / "_langlinks" / _safe_filename(en_title)
    if path.exists() and not refresh:
        if stats is not None:
            stats["langlinks_cache_hits"] = stats.get("langlinks_cache_hits", 0) + 1
        return json.loads(path.read_text(encoding="utf-8"))
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "titles": en_title,
        "prop": "langlinks",
        "lllimit": "500",
        "redirects": "1",
    }
    data = _get_json(session, API_TEMPLATE.format(lang="en"), params, limiter=limiter, stats=stats)
    page = _first_page(data)
    langlinks: dict[str, str] = {}
    for ll in page.get("langlinks") or []:
        if isinstance(ll, dict) and ll.get("lang") and ll.get("title"):
            langlinks[str(ll["lang"])] = str(ll["title"])
    out = {
        "retrieved_at": utc_now_iso(),
        "en_title": en_title,
        "resolved_en_title": page.get("title") or en_title,
        "pageid": page.get("pageid"),
        "missing": bool(page.get("missing")) or not bool(page),
        "langlinks": langlinks,
    }
    _write_json_atomic(path, out)
    if stats is not None:
        stats["langlinks_fetched"] = stats.get("langlinks_fetched", 0) + 1
    return out


def fetch_page(
    lang: str,
    title: str,
    *,
    session: Any,
    limiter: RateLimiter | None,
    raw_root: Path,
    refresh: bool = False,
    fetch_missing: bool = True,
    stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Fetch one plain-text extract + revision metadata (cached under ``<lang>/``)."""
    path = raw_root / lang / _safe_filename(title)
    if path.exists() and not refresh:
        if stats is not None:
            stats["pages_cache_hits"] = stats.get("pages_cache_hits", 0) + 1
        return json.loads(path.read_text(encoding="utf-8"))
    if not fetch_missing:
        raise WikipediaAcquisitionError(
            f"page not in cache for lang={lang!r} title={title!r} ({path}); "
            "enable acquisition.fetch_missing / --fetch-missing or --refresh-pages to fetch it"
        )
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "titles": title,
        "prop": "extracts|revisions",
        "explaintext": "1",
        "exsectionformat": "plain",
        "rvprop": "ids|timestamp",
        "redirects": "1",
    }
    data = _get_json(session, API_TEMPLATE.format(lang=lang), params, limiter=limiter, stats=stats)
    page = _first_page(data)
    revisions = page.get("revisions") or []
    rev = revisions[0] if revisions and isinstance(revisions[0], dict) else {}
    resolved = str(page.get("title") or title)
    missing = bool(page.get("missing")) or not bool(page)
    extract = page.get("extract") if isinstance(page.get("extract"), str) else ""
    out: dict[str, Any] = {
        "retrieved_at": utc_now_iso(),
        "lang": lang,
        "requested_title": title,
        "resolved_title": resolved,
        "pageid": page.get("pageid"),
        "missing": missing,
        "revision_id": rev.get("revid"),
        "revision_timestamp": rev.get("timestamp"),
        "url": page_url(lang, resolved),
        "extract": extract,
        "warnings": data.get("warnings") or None,
        "error": "page missing" if missing else None,
    }
    _write_json_atomic(path, out)
    if stats is not None:
        stats["pages_fetched"] = stats.get("pages_fetched", 0) + 1
    return out


_DISAMBIG_TEXT_MARKERS = (
    "may refer to", "may also refer to", "can refer to", "could refer to", "may stand for",
    "most commonly refers to", "refers to:", "can be:", "may be:",
)
_LIST_TITLE_MARKERS = ("list of", "lists of", "列表", "一覧", "список", "timeline of", "outline of")
_DISAMBIG_TITLE_MARKERS = ("(disambiguation)", "消歧义", "消歧義", "曖昧さ回避", "неоднозначность", "значения")


def validate_page(page: dict[str, Any], *, min_words: int = 200, max_words: int = 8000) -> tuple[bool, str]:
    """Validate one cached/fetched page for anchor use. Returns (ok, reason)."""
    if not isinstance(page, dict):
        return False, "bad_page_object"
    if page.get("missing"):
        return False, "missing_page"
    title = str(page.get("resolved_title") or "")
    low_title = title.lower()
    if any(m in low_title for m in _DISAMBIG_TITLE_MARKERS):
        return False, "disambiguation_title"
    if any(m in low_title for m in _LIST_TITLE_MARKERS):
        return False, "list_title"
    extract = page.get("extract")
    if not isinstance(extract, str) or not extract.strip():
        return False, "empty_extract"
    head = extract[:600].lower()
    if any(m in head for m in _DISAMBIG_TEXT_MARKERS):
        return False, "disambiguation_text"
    wc = word_count(extract)
    if wc < int(min_words):
        return False, f"too_short:{wc}<{int(min_words)}"
    if wc > int(max_words):
        return False, f"too_long:{wc}>{int(max_words)}"
    if not page.get("revision_id"):
        return False, "missing_revision_id"
    if not page.get("revision_timestamp"):
        return False, "missing_revision_timestamp"
    if not page.get("url"):
        return False, "missing_url"
    return True, "ok"


def _slug(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", str(title).lower()).strip("-")
    return s or "anchor"


def _try_acquire_title(
    title: str,
    *,
    langs: list[str],
    topics: dict[str, str],
    session: Any,
    limiter: RateLimiter | None,
    raw_root: Path,
    refresh: bool,
    fetch_missing: bool,
    min_words: int,
    max_words: int,
    stats: dict[str, int],
) -> dict[str, Any]:
    ll = resolve_langlinks(title, session=session, limiter=limiter, raw_root=raw_root, refresh=refresh, stats=stats)
    en_title_resolved = str(ll.get("resolved_en_title") or title)
    if ll.get("missing"):
        return {"ok": False, "title": title, "reasons": {"en": "missing_en_page"}, "langlinks": ll}
    langlinks = ll.get("langlinks") or {}
    titles: dict[str, str | None] = {}
    for lang in langs:
        titles[lang] = en_title_resolved if lang == "en" else langlinks.get(lang)
    missing_links = {lang: "missing_langlink" for lang in langs if not titles.get(lang)}
    if missing_links:
        return {"ok": False, "title": title, "reasons": missing_links, "langlinks": ll}
    pages: dict[str, dict[str, Any]] = {}
    reasons: dict[str, str] = {}
    for lang in langs:
        page = fetch_page(
            lang, str(titles[lang]), session=session, limiter=limiter, raw_root=raw_root,
            refresh=refresh, fetch_missing=fetch_missing, stats=stats,
        )
        pages[lang] = page
        ok, why = validate_page(page, min_words=min_words, max_words=max_words)
        if not ok:
            reasons[lang] = why
    if reasons:
        return {"ok": False, "title": title, "reasons": reasons, "pages": pages, "langlinks": ll}
    return {"ok": True, "title": title, "en_title_resolved": en_title_resolved, "pages": pages, "langlinks": ll,
            "topic": topics.get(title) or topics.get(en_title_resolved) or "General"}


def acquire_wikipedia_pages(
    cfg: dict[str, Any],
    data_dir: Path,
    *,
    refresh: bool = False,
    quiet: bool = False,
    session: Any | None = None,
) -> dict[str, Any]:
    """Acquire all anchor pages (5 titles x all configured languages) via the MediaWiki API.

    If a configured title is missing/invalid/too short/too long/disambiguation-like in any
    language, the next configured ``fallback_titles`` entry fills that slot (recorded in
    ``substitutions``); requested order is preserved.
    """
    acq = cfg.get("acquisition") or {}
    langs = list(cfg["languages"])
    if "en" not in langs:
        raise WikipediaAcquisitionError("config.languages must include 'en' (English anchor source)")
    requested = [str(t).strip() for t in (acq.get("titles") or []) if str(t).strip()]
    if not requested:
        raise WikipediaAcquisitionError("acquisition.titles is empty: list at least one English Wikipedia title")
    fallbacks = [str(t).strip() for t in (acq.get("fallback_titles") or []) if str(t).strip()]
    topics = {str(k): str(v) for k, v in (acq.get("topics") or {}).items()}
    min_words = int(acq.get("min_words", 200) if acq.get("min_words") is not None else 200)
    max_words = int(acq.get("max_words", 8000) if acq.get("max_words") is not None else 8000)
    fetch_missing = bool(acq.get("fetch_missing", True))
    min_interval = acq.get("min_interval_sec")
    limiter = RateLimiter(DEFAULT_MIN_INTERVAL if min_interval is None else float(min_interval))
    raw_root = Path(data_dir) / "raw" / "wikipedia_pages"
    raw_root.mkdir(parents=True, exist_ok=True)
    if session is None:
        session = requests.Session()
        session.headers.update({"User-Agent": str(acq.get("user_agent") or USER_AGENT)})
    stats: dict[str, int] = {
        "http_requests": 0, "rate_limit_429": 0, "http_errors": 0,
        "langlinks_fetched": 0, "langlinks_cache_hits": 0, "pages_fetched": 0, "pages_cache_hits": 0,
    }

    selected: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    substitutions: list[dict[str, Any]] = []
    used: set[str] = set()
    for slot, req_title in enumerate(requested):
        candidates = [req_title, *[t for t in fallbacks if t != req_title]]
        picked: dict[str, Any] | None = None
        for cand in candidates:
            if cand in used:
                continue
            if not quiet:
                print(f"[acquisition] slot {slot + 1}/{len(requested)}: trying {cand!r} ...", flush=True)
            result = _try_acquire_title(
                cand, langs=langs, topics=topics, session=session, limiter=limiter, raw_root=raw_root,
                refresh=refresh, fetch_missing=fetch_missing, min_words=min_words, max_words=max_words, stats=stats,
            )
            if result.get("ok"):
                picked = result
                break
            rejected.append({"slot": slot + 1, "requested_title": req_title, "title": cand, "reasons": result.get("reasons") or {}})
            if not quiet:
                print(f"[acquisition]   rejected {cand!r}: {result.get('reasons')}", flush=True)
        if picked is None:
            raise WikipediaAcquisitionError(
                f"could not acquire a valid anchor for slot {slot + 1} ({req_title!r}); "
                f"fallback titles exhausted. Rejected: {rejected[-len(fallbacks) - 1:]}"
            )
        title = str(picked["title"])
        used.add(title)
        if title != req_title:
            substitutions.append({
                "slot": slot + 1, "requested_title": req_title, "selected_title": title,
                "topic": picked.get("topic") or "General",
            })
            if not quiet:
                print(f"[acquisition]   substituted {req_title!r} -> {title!r}", flush=True)
        selected.append(picked)

    anchors: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for sel in selected:
        source_title = str(sel["title"])
        base_id = f"en:{_slug(source_title)}"
        anchor_id = base_id
        n = 2
        while anchor_id in used_ids:
            anchor_id = f"{base_id}-{n}"
            n += 1
        used_ids.add(anchor_id)
        topic = str(sel.get("topic") or "General")
        docs: dict[str, dict[str, Any]] = {}
        for lang in langs:
            page = sel["pages"][lang]
            text = str(page.get("extract") or "")
            rev_id = page.get("revision_id")
            docs[lang] = {
                "doc_id": f"{anchor_id}:{lang}",
                "anchor_id": anchor_id,
                "lang": lang,
                "source_title": source_title,
                "topic": topic,
                "title": str(page.get("resolved_title") or ""),
                "url": str(page.get("url") or ""),
                "revision_id": int(rev_id) if isinstance(rev_id, int) or (isinstance(rev_id, str) and rev_id.isdigit()) else rev_id,
                "timestamp": page.get("revision_timestamp"),
                "retrieved_at": page.get("retrieved_at"),
                "pageid": page.get("pageid"),
                "text": text,
                "stats": {"words": word_count(text), "chars": len(text)},
                "is_anchor_lang": lang == "en",
            }
        anchors.append({
            "anchor_id": anchor_id,
            "anchor_lang": "en",
            "source_title": source_title,
            "en_title_resolved": sel.get("en_title_resolved") or source_title,
            "topic": topic,
            "languages": list(langs),
            "missing_languages": [],
            "docs": docs,
        })
    return {
        "anchors": anchors,
        "requested_titles": requested,
        "selected_titles": [a["source_title"] for a in anchors],
        "topics": {a["source_title"]: a["topic"] for a in anchors},
        "substitutions": substitutions,
        "rejected": rejected,
        "stats": stats,
        "raw_dir": str(raw_root),
        "fetched_at": utc_now_iso(),
        "min_words": min_words,
        "max_words": max_words,
        "min_interval_sec": limiter.min_interval,
    }
