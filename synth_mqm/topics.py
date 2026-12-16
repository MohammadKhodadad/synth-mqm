"""Wikipedia document topics: metadata fetching, heuristic category classification, diverse selection.

Documents come from the CX pilot (`pilot_docs.jsonl`) and carry `meta.sourceTitle` / `targetTitle`.
For each selected article we fetch its English Wikipedia categories + short description
(MediaWiki API, cached on disk) and assign a coarse topic using deterministic keyword rules loosely
aligned with the ORES/Articletopic taxonomy (Medicine & Health, Business & economics, Geography &
environment, History, Literature & writing, Film & media, Science & technology, Biography, Other).

This is an auditable, dependency-free heuristic (not a learned classifier). Raw categories and topic
scores are stored on every document so downstream users can re-slice by their own taxonomy.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import requests

WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "synth-mqm-pipeline/0.2 (research dataset; local script)"

TOPIC_ORDER: list[str] = [
    "Medicine & Health",
    "Business & economics",
    "Geography & environment",
    "History",
    "Literature & writing",
    "Film & media",
    "Science & technology",
    "Biography",
    "Other",
]

# Default 5-document mix: one document per requested topic (all available in the en→is pilot docs).
DEFAULT_TOPICS: list[str] = [
    "Medicine & Health",
    "Business & economics",
    "Geography & environment",
    "History",
    "Literature & writing",
]

TOPIC_RULES: dict[str, list[str]] = {
    "Medicine & Health": [
        r"audiolog", r"otolog", r"auditory system", r"\bhearing\b", r"medical specialt", r"\bmedicine\b",
        r"\bdiseases?\b", r"\bdisorders?\b", r"\bhealth\b", r"anatomy", r"physiolog", r"surgery",
        r"pharmacolog", r"nursing", r"dentistry", r"epidemiolog", r"otolaryngolog", r"rehabilitation",
    ],
    "Business & economics": [
        r"economic", r"\bcosts?\b", r"marginal concept", r"financ", r"\bbusiness\b", r"\btax",
        r"accounting", r"\btrade\b", r"\bmarket", r"\bbank", r"invest", r"management", r"\blabou?r\b",
        r"\bmoney\b", r"microeconomics", r"macroeconomics", r"\bindustry\b", r"\bcompanies\b",
    ],
    "Geography & environment": [
        r"national park", r"protected area", r"\bprovince", r"\brivers?\b", r"geograph", r"\biucn\b",
        r"mountain", r"\blakes?\b", r"\bregions?\b", r"forest", r"ecolog", r"environment", r"climate",
        r"\bwetland", r"\bislands?\b", r"glacier", r"\bvalleys?\b", r"\bvolcan",
    ],
    "History": [
        r"ming dynasty", r"\bdynasty\b", r"\bdynasties\b", r"eunuch", r"directorate of ceremonial",
        r"\bhistorians?\b", r"\bhistory\b", r"\bmedieval\b", r"\bancient\b", r"\bempire\b", r"world war",
        r"\brevolution\b", r"archaeolog", r"antiquit", r"prehistory", r"\bcentury bc\b",
    ],
    "Literature & writing": [
        r"\bnovels?\b", r"\bnovelists?\b", r"\bwriters?\b", r"\bpoets?\b", r"\bauthors?\b",
        r"\bliterature\b", r"dramatist", r"playwright", r"essayist", r"short story", r"\bbooks?\b",
        r"\bplays?\b", r"poetry",
    ],
    "Film & media": [
        r"\bfilms?\b", r"documentary", r"\btelevision\b", r"netflix", r"screenwriter", r"film director",
        r"\bmedia\b", r"\balbums?\b", r"\bbands?\b", r"\bsingers?\b", r"musicians?", r"\bsongs?\b",
        r"\bactors?\b", r"\bactresses?\b",
    ],
    "Science & technology": [
        r"inventor", r"mathematic", r"cryptograph", r"computer", r"engineer", r"chemist", r"physicist",
        r"biolog", r"technolog", r"software", r"\bscientists?\b",
    ],
    # Fallback topic for people when no specific topic (profession/field) scores higher.
    "Biography": [
        r"\bbirths\b", r"\bdeaths\b", r"living people", r"people from",
    ],
}

_COMPILED: dict[str, list[re.Pattern[str]]] = {
    topic: [re.compile(p, re.IGNORECASE) for p in patterns] for topic, patterns in TOPIC_RULES.items()
}


class WikiAPIError(RuntimeError):
    pass


class WikiPermanentError(WikiAPIError):
    """Non-retryable API failure (page missing, 4xx other than 408/429)."""


def _cache_file(cache_dir: Path, lang: str, title: str) -> Path:
    key = hashlib.sha1(f"{lang}:{title}".encode()).hexdigest()[:16]
    return cache_dir / f"{lang}_{key}.json"


def fetch_wikipedia_metadata(
    title: str,
    *,
    lang: str = "en",
    cache_dir: Path | None = None,
    timeout: float = 30.0,
    max_retries: int = 5,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Fetch categories + short description for an article title (cached JSON under cache_dir)."""
    title = (title or "").replace("_", " ").strip()
    if not title:
        return {"title": "", "description": None, "categories": [], "requested_title": title}
    cache_path = _cache_file(Path(cache_dir), lang, title) if cache_dir else None
    if cache_path and cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    url = WIKI_API if lang == "en" else f"https://{lang}.wikipedia.org/w/api.php"
    s = session or requests.Session()
    s.headers.setdefault("User-Agent", USER_AGENT)
    params = {
        "action": "query", "prop": "categories|description", "titles": title, "redirects": 1,
        "cllimit": 500, "clshow": "!hidden", "format": "json", "formatversion": 2,
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            r = s.get(url, params=params, timeout=timeout)
            if r.status_code == 429:
                retry_after = r.headers.get("Retry-After")
                try:
                    wait = float(retry_after) if retry_after else 10.0
                except Exception:
                    wait = 10.0
                wait = min(60.0, max(5.0, wait))
                last_err = WikiAPIError(f"HTTP 429 rate limited; waiting {wait:.0f}s")
                if attempt < max_retries - 1:
                    time.sleep(wait)
                continue
            if r.status_code >= 500:
                raise WikiAPIError(f"HTTP {r.status_code}")
            if 400 <= r.status_code < 500 and r.status_code != 408:
                # Permanent client error (bad title, blocked, etc.) — do not retry with backoff.
                raise WikiPermanentError(f"HTTP {r.status_code} for {title!r}")
            r.raise_for_status()
            data = r.json()
            pages = data.get("query", {}).get("pages", [])
            if not pages or "missing" in pages[0]:
                raise WikiPermanentError(f"page not found: {title!r}")
            p = pages[0]
            raw_cats = p.get("categories", []) or []
            cats = sorted({
                str(c.get("category") or c.get("title") or "").replace("Category:", "").strip()
                for c in raw_cats
            } - {""})
            meta = {
                "requested_title": title,
                "title": p.get("title", title),
                "description": p.get("description"),
                "categories": cats,
                "lang": lang,
            }
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
            return meta
        except WikiPermanentError:
            raise
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(min(30.0, 2.0 * (2 ** attempt)))
    raise WikiAPIError(f"Wikipedia metadata fetch failed for {title!r}: {last_err}")


def classify_topics(title: str, description: str | None, categories: Iterable[str]) -> dict[str, Any]:
    """Heuristic topic scoring: each matching category +1, title match +2, description match +2."""
    title = title or ""
    desc = description or ""
    cats = list(categories or [])
    scores: dict[str, int] = {}
    for topic in TOPIC_ORDER:
        pats = _COMPILED.get(topic, [])
        score = 0
        for c in cats:
            if any(p.search(c) for p in pats):
                score += 1
        if any(p.search(title) for p in pats):
            score += 2
        if desc and any(p.search(desc) for p in pats):
            score += 2
        scores[topic] = score
    matched = [t for t in TOPIC_ORDER if scores.get(t, 0) > 0]
    matched.sort(key=lambda t: (-scores[t], TOPIC_ORDER.index(t)))
    primary = matched[0] if matched else "Other"
    return {
        "primary_topic": primary,
        "topics": [{"topic": t, "score": scores[t]} for t in matched],
        "scores": scores,
    }


def attach_wiki_topics(docs: list[dict[str, Any]], *, cache_dir: Path | None = None, wiki_lang: str = "en") -> None:
    """Populate doc['wiki'] (metadata + topic scores) and doc['primary_topic'] in place.

    If metadata cannot be fetched for an article (missing page or network/API failure), the document
    is kept with topic `Other` and the error is recorded in `doc['wiki']['error']` instead of
    aborting the whole run.
    """
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    for doc in docs:
        meta = doc.get("meta") or {}
        title = meta.get("sourceTitle") or doc.get("doc_id")
        t_norm = (title or "").replace("_", " ").strip()
        had_cache = bool(cache_dir and _cache_file(Path(cache_dir), wiki_lang, t_norm).exists())
        fetch_error: str | None = None
        try:
            wm = fetch_wikipedia_metadata(title, lang=wiki_lang, cache_dir=cache_dir, session=session)
        except WikiAPIError as exc:
            wm = {"title": title, "description": None, "categories": []}
            fetch_error = str(exc)[:300]
        cls = classify_topics(wm.get("title") or title, wm.get("description"), wm.get("categories", []))
        doc["wiki"] = {
            "title": wm.get("title"),
            "description": wm.get("description"),
            "categories": wm.get("categories", []),
            "primary_topic": cls["primary_topic"],
            "topics": cls["topics"],
            "scores": cls["scores"],
            "error": fetch_error,
        }
        doc["primary_topic"] = cls["primary_topic"]
        if not had_cache and fetch_error is None:
            time.sleep(1.2)  # be polite to the Wikipedia API on cold cache (avoids 429s)


def _canonical_topic(name: str) -> str:
    n = name.strip().lower()
    for t in TOPIC_ORDER:
        if t.lower() == n:
            return t
    raise ValueError(f"Unknown topic {name!r}. Valid topics: {TOPIC_ORDER}")


def select_diverse_docs(
    docs: list[dict[str, Any]],
    *,
    topics: list[str] | None = None,
    n_docs: int = 5,
    cache_dir: Path | None = None,
    wiki_lang: str = "en",
    doc_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Attach topics and select documents (one per requested topic by default).

    `topics`: explicit requested topics (canonical order respected). If None, auto-pick up to
    `n_docs` documents with distinct primary topics (shortest documents first, deterministic).
    `doc_ids`: if given, bypass topic selection and return exactly those docs (topics still attached).
    """
    pool = [dict(d) for d in docs]  # shallow copies; nested objects are not mutated
    by_id = {str(d["doc_id"]): d for d in pool}

    if doc_ids:
        # Bypass topic selection: validate ids first and only fetch metadata for the chosen docs,
        # so an unselected article with missing metadata/network issues cannot abort the build.
        wanted = list(dict.fromkeys(str(x).strip() for x in doc_ids if str(x).strip()))
        missing = [x for x in wanted if x not in by_id]
        if missing:
            raise ValueError(f"Unknown doc_ids: {missing}")
        selected = [dict(by_id[did]) for did in wanted]
        attach_wiki_topics(selected, cache_dir=cache_dir, wiki_lang=wiki_lang)
        for d in selected:
            d["topic"] = d.get("primary_topic") or "Other"
        info = {
            "mode": "doc_ids",
            "requested_topics": [d["topic"] for d in selected],
            "selected": [{"doc_id": d["doc_id"], "topic": d["topic"], "primary_topic": d["primary_topic"],
                          "target_title": (d.get("meta") or {}).get("targetTitle"),
                          "source_title": (d.get("meta") or {}).get("sourceTitle")} for d in selected],
            "unfilled_topics": [],
        }
        return selected, info

    attach_wiki_topics(pool, cache_dir=cache_dir, wiki_lang=wiki_lang)
    selected = []
    used_ids: set[str] = set()
    unfilled: list[str] = []

    def matched_topics(d: dict[str, Any]) -> list[str]:
        return [x["topic"] for x in (d.get("wiki") or {}).get("topics", [])]

    if topics:
        requested = list(dict.fromkeys(_canonical_topic(t) for t in topics))[:max(0, n_docs)]
        for topic in requested:
            cands = [d for d in pool if str(d["doc_id"]) not in used_ids and topic in matched_topics(d)]
            cands.sort(key=lambda d: (0 if (d.get("primary_topic") == topic) else 1,
                                      int(d.get("stats", {}).get("source_words", 0)), str(d["doc_id"])))
            if not cands:
                unfilled.append(topic)
                continue
            d = dict(cands[0])
            d["topic"] = topic
            selected.append(d)
            used_ids.add(str(d["doc_id"]))
        info_mode = "topics"
    else:
        requested = []
        for d in sorted(pool, key=lambda x: (int(x.get("stats", {}).get("source_words", 0)), str(x["doc_id"]))):
            pt = d.get("primary_topic") or "Other"
            if pt == "Other" or pt in requested:
                continue
            d = dict(d)
            d["topic"] = pt
            selected.append(d)
            used_ids.add(str(d["doc_id"]))
            requested.append(pt)
            if len(selected) >= n_docs:
                break
        info_mode = "auto"

    # If requested topics could not be filled, top up with unused docs (distinct topics first).
    if len(selected) < n_docs:
        remaining = [d for d in pool if str(d["doc_id"]) not in used_ids]
        remaining.sort(key=lambda d: (0 if (d.get("primary_topic") not in {x["topic"] for x in selected}) else 1,
                                      int(d.get("stats", {}).get("source_words", 0)), str(d["doc_id"])))
        for d in remaining:
            if len(selected) >= n_docs:
                break
            d2 = dict(d)
            d2["topic"] = d2.get("primary_topic") or "Other"
            d2["_fallback_fill"] = True
            selected.append(d2)
            used_ids.add(str(d["doc_id"]))

    info = {
        "mode": info_mode,
        "requested_topics": requested,
        "selected": [{"doc_id": d["doc_id"], "topic": d["topic"], "primary_topic": d["primary_topic"],
                      "target_title": (d.get("meta") or {}).get("targetTitle"),
                      "source_title": (d.get("meta") or {}).get("sourceTitle")} for d in selected],
        "unfilled_topics": unfilled,
    }
    return selected, info
