"""Anchor-based multi-language dataset builder (English as the anchor language).

Concept
-------
One *anchor* = one English Wikipedia source article (``anchor_id = "en:<slug>"``). For every
anchor we build rows with respect to the English source:

* Anchor language (``anchor_lang = "en"``):
  - ``anchor_clean``: the clean English source article (label_status ``anchor_reference``);
  - ``anchor_perturbed``: deterministic MQM perturbations of the English article;
  - ``anchor_doc_stress``: document-level stress variants of the English article.
  - **No improvement (BETTER) tier for the anchor language** — improving the English source does
    not make sense; this is enforced in code and rejected in config validation.

* Each target language ``L`` that has a Content Translation document of the same source article:
  - ``cx_pe`` (human post-edited DEFAULT), ``cx_mt`` (raw MT, unlabeled);
  - ``agent_improved`` (BETTER): LLM minimal-edit improvement of the translation against the
    English source (improve-v2 edit-only contract);
  - ``perturbed``: deterministic perturbations. For ops in ``anchored_ops`` an *anchor plan* is
    derived from the English anchor (a source sentence + a literal anchor token such as a number
    or proper noun, or the same untranslated English fragment) and instantiated in every target
    language at the aligned sentence/token (``anchor_scope: "anchored"``, shared ``plan_id``);
    when a plan cannot be instantiated for a language/op the language-local deterministic op is
    used instead (``anchor_scope: "language_local"``, no ``plan_id``);
  - ``llm_perturbed``: LLM language-dependent perturbations (pending audit; sentence selection is
    language-local);
  - ``doc_stress``: document-level stress variants.

The pipeline starts from Wikipedia Content Translation documents: for every target language it
uses cached/pilot/processed documents when available and (if ``acquisition.fetch_missing`` is
true) downloads the published-translation metadata + CX dump from Wikimedia and reconstructs the
documents automatically before selecting anchors.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from . import __version__, cx, topics
from .doc_stress import make_doc_stress_rows
from .improve import (
    IMPROVE_SCHEMA,
    NO_OP_BETTER_REASON,
    build_improve_system_prompt,
    build_improve_user_prompt,
    build_improved_row,
    validate_improve_payload,
)
from .llm import (
    JSONRequest,
    LLMError,
    LLMValidationError,
    load_env,
    run_json_requests,
)
from .llm_perturb import (
    LLM_OPS,
    PERTURB_SCHEMA,
    build_llm_perturb_row,
    build_perturb_system_prompt,
    build_perturb_user_prompt,
    select_sentence_context,
    validate_llm_perturb_payload,
)
from .perturb import (
    _CLAUSE_STARTERS,
    _ENTITY_STOPWORDS,
    PERTURBATIONS,
    apply_perturbation,
    extract_entities,
    legacy_is_junk_sentence,
    prose_sentences,
    sentence_start_ok,
    split_sentences,
)
from .pipeline import (
    IMPROVE_PROMPT_VERSION,
    PERTURB_PROMPT_VERSION,
    PRICE_TABLE_DATE,
    SCHEMA_VERSION,
    _finalize_staging,
    _log_call,
    _log_rejected_error,
    build_pools,
    clean_doc_url,
    clean_doc_urls,
    compute_selected_stats,
    make_backend,
    sha256_file,
    utc_now_iso,
    write_audit_sheet,
)
from .scoring import make_error, score_errors

REPO_ROOT = Path(__file__).resolve().parents[1]

ANCHOR_KIND_ORDER = {
    "anchor_clean": 0,
    "anchor_perturbed": 1,
    "anchor_doc_stress": 2,
    "cx_pe": 3,
    "cx_mt": 4,
    "agent_improved": 5,
    "perturbed": 6,
    "llm_perturbed": 7,
    "doc_stress": 8,
}
KNOWN_ANCHORED_KINDS = set(ANCHOR_KIND_ORDER)
DEFAULT_ANCHORED_OPS = ["num_swap", "ne_swap", "sentence_delete", "sentence_duplicate", "sentence_truncate", "untranslated_insert"]

DEFAULT_CONFIG: dict[str, Any] = {
    "name": "anchored-en-dataset",
    "anchor_lang": "en",
    "languages": [],
    "seed": 13,
    "acquisition": {
        "source": "wikipedia_cx",
        "snapshot": None,
        "use_pilot_docs": True,
        "use_processed_docs": True,
        "fetch_missing": False,
    },
    "anchors": {
        "mode": "topics",  # "topics" | "auto" | "titles"
        "count": 3,
        "topics": [],
        "titles": [],
        "min_target_languages": 2,
        "min_source_words": 200,
        "min_target_words": 150,
        "min_target_sections": 3,
        "max_metadata_lookups": 40,
    },
    "perturbation": {
        "deterministic_ops": "all",
        "anchored_ops": list(DEFAULT_ANCHORED_OPS),
        "llm_ops": list(LLM_OPS.keys()),
        "doc_stress_ops": "all",
    },
    "llm": {
        "backend": "openai-batch",
        "model": "gpt-6-luna",
        "reasoning_effort": "low",
        "improve_target_langs": True,
        # Improving the anchor language does not make sense and is not supported.
        "improve_anchor_lang": False,
        "replay_file": None,
        "replay_provider": "replay",
        "replay_model": "replay",
        "improve_max_output_tokens": 8000,
        "perturb_max_output_tokens": 1024,
        "max_semantic_retries": 2,
        "batch_poll_interval": 10.0,
        "batch_timeout": 86400.0,
        "batch_resume": [],
    },
    "output": {"out_dir": None},
}


# ------------------------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------------------------


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_anchored_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise ValueError(f"anchored config not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    cfg = _merge(DEFAULT_CONFIG, raw)
    cfg["_config_path"] = str(p)
    anchor_lang = str(cfg.get("anchor_lang") or "en").strip().lower()
    cfg["anchor_lang"] = anchor_lang
    if anchor_lang != "en":
        raise ValueError("only anchor_lang='en' is supported (anchored plans and the anchor document assume English source text)")
    langs = [str(x).strip().lower() for x in (cfg.get("languages") or []) if str(x).strip()]
    langs = list(dict.fromkeys(langs))
    if not langs:
        raise ValueError("config.languages must list at least one target language (e.g. ['cs', 'de'])")
    if anchor_lang in langs:
        raise ValueError(f"config.languages must not include the anchor language {anchor_lang!r}")
    cfg["languages"] = langs
    if not cfg.get("name"):
        raise ValueError("config.name is required")
    acfg = cfg["anchors"]
    acfg.setdefault("count", len(langs) and 3)
    if int(cfg["anchors"].get("min_target_languages", len(langs))) > len(langs):
        cfg["anchors"]["min_target_languages"] = len(langs)
    llm_cfg = cfg["llm"]
    if llm_cfg.get("improve_anchor_lang"):
        raise ValueError("llm.improve_anchor_lang=true is not supported: English anchor text is not improved (no BETTER tier for the anchor language)")
    llm_cfg["improve_anchor_lang"] = False
    if llm_cfg.get("backend") not in (None, "openai", "openai-batch", "replay"):
        raise ValueError(f"unknown llm.backend: {llm_cfg.get('backend')!r}")
    pcfg = cfg["perturbation"]
    det = pcfg.get("deterministic_ops", "all")
    if det != "all":
        bad = [op for op in det if op not in PERTURBATIONS]
        if bad:
            raise ValueError(f"unknown deterministic_ops: {bad}")
    anchored_ops = pcfg.get("anchored_ops") or []
    bad = [op for op in anchored_ops if op not in PERTURBATIONS]
    if bad:
        raise ValueError(f"unknown anchored_ops: {bad}")
    if pcfg.get("llm_ops") != "all":
        bad = [op for op in (pcfg.get("llm_ops") or []) if op not in LLM_OPS]
        if bad:
            raise ValueError(f"unknown llm_ops: {bad}")
    if cfg["acquisition"].get("source") not in ("wikipedia_cx", None):
        raise ValueError("acquisition.source must be 'wikipedia_cx'")
    return cfg


# ------------------------------------------------------------------------------------------------
# Acquisition from Wikipedia / Wikimedia CX
# ------------------------------------------------------------------------------------------------


def fetch_language_docs(lang: str, data_dir: Path, *, src: str = "en", snapshot: str | None = None,
                        quiet: bool = False) -> Path:
    """Fetch published-translation metadata + CX dump from Wikimedia and rebuild docs for src->lang."""
    lp = f"{src}2{lang}"
    raw_dir = data_dir / "raw" / "cx" / lp
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not quiet:
        print(f"[acquisition] metadata: cxpublishedtranslations {src}->{lang} ...", flush=True)
    meta = cx.fetch_published_translations(src, lang, cache_path=raw_dir / "metadata.json")
    if not quiet:
        print(f"[acquisition] dump: cx-corpora.{lp}.text.json.gz ...", flush=True)
    dump_path, _snap = cx.download_dump(src, lang, raw_dir, snapshot=snapshot)
    if not quiet:
        print(f"[acquisition] reconstructing documents from {dump_path.name} ...", flush=True)
    records = cx.load_dump_records(dump_path, src, lang)
    docs = cx.reconstruct_docs(records)
    cx.attach_metadata(docs, meta)
    processed = data_dir / "processed" / f"cx_{lp}_docs.jsonl"
    processed.parent.mkdir(parents=True, exist_ok=True)
    with processed.open("w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    try:
        (raw_dir / "snapshot.txt").write_text(str(_snap), encoding="utf-8")
    except Exception:  # pragma: no cover
        pass
    if not quiet:
        print(f"[acquisition] {len(docs)} documents -> {processed} (snapshot {_snap})", flush=True)
    return processed


def find_language_docs(data_dir: Path, lang: str, acq: dict[str, Any], *, src: str = "en") -> Path:
    """Locate documents for src->lang (pilot, then processed, then Wikimedia fetch if allowed)."""
    lp = f"{src}2{lang}"
    candidates: list[Path] = []
    # processed docs are the full reconstructed set; pilot docs are the filtered subset.
    if acq.get("use_processed_docs", True):
        candidates.append(data_dir / "processed" / f"cx_{lp}_docs.jsonl")
    if acq.get("use_pilot_docs", True):
        candidates.append(data_dir / "pilot" / lp / "pilot_docs.jsonl")
    for p in candidates:
        if p.exists() and p.stat().st_size > 0:
            return p
    if acq.get("fetch_missing", False):
        return fetch_language_docs(lang, data_dir, src=src, snapshot=acq.get("snapshot"))
    raise FileNotFoundError(
        f"no documents found for language {lang!r} (looked at {[str(c) for c in candidates]}); "
        f"set acquisition.fetch_missing=true or run scripts/run_pilot.py --src {src} --tgt {lang}"
    )


# ------------------------------------------------------------------------------------------------
# Anchor selection and loading
# ------------------------------------------------------------------------------------------------


def _norm_title(title: Any) -> str:
    return re.sub(r"\s+", " ", str(title or "").replace("_", " ").strip()).lower()


def _slug(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", str(title).lower()).strip("-")
    return s or "anchor"


def _unique_anchor_id(title: str, anchor_lang: str, used: set[str]) -> str:
    """Deterministic anchor id; adds a short hash suffix on slug collisions / generic slugs."""
    base = f"{anchor_lang}:{_slug(title)}"
    if base not in used and _slug(title) != "anchor":
        used.add(base)
        return base
    h = hashlib.sha1(_norm_title(title).encode("utf-8")).hexdigest()[:6]
    cand = f"{base}-{h}"
    i = 2
    while cand in used:
        cand = f"{base}-{h}-{i}"
        i += 1
    used.add(cand)
    return cand


def _classify_anchor(data_dir: Path, title: str) -> dict[str, Any]:
    cache_dir = data_dir / "cache" / "wiki_meta"
    try:
        wm = topics.fetch_wikipedia_metadata(title, cache_dir=cache_dir)
    except topics.WikiAPIError as exc:
        wm = {"title": title, "description": None, "categories": [], "error": str(exc)[:300]}
    cls = topics.classify_topics(wm.get("title") or title, wm.get("description"), wm.get("categories", []))
    out = dict(wm)
    out.update(cls)
    return out


def select_anchors(data_dir: Path, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Path]]:
    """Stream language docs, index by English source title, select anchors (one config-driven pass)."""
    acq = cfg["acquisition"]
    acfg = cfg["anchors"]
    langs = cfg["languages"]
    src = cfg["anchor_lang"]
    paths = {lang: find_language_docs(data_dir, lang, acq, src=src) for lang in langs}
    index: dict[str, dict[str, dict[str, Any]]] = {}
    totals: dict[str, int] = {}
    for lang in langs:
        n = 0
        for line in paths[lang].open(encoding="utf-8"):
            if not line.strip():
                continue
            n += 1
            d = json.loads(line)
            title = (d.get("meta") or {}).get("sourceTitle")
            if not title:
                continue
            nt = _norm_title(title)
            st = d.get("stats") or {}
            index.setdefault(nt, {})[lang] = {
                "doc_id": d["doc_id"], "title": title,
                "source_words": st.get("source_words", 0), "target_words": st.get("target_words", 0),
                "sections": st.get("n_source_sections", 0), "pe_edit_rate": st.get("pe_edit_rate_mt_to_target"),
            }
        totals[lang] = n
        print(f"[docs] {lang}: {n} docs indexed ({paths[lang].name})", flush=True)

    min_langs = int(acfg.get("min_target_languages", len(langs)))
    min_sw = int(acfg.get("min_source_words", 200))
    min_tw = int(acfg.get("min_target_words", 150))
    min_sec = int(acfg.get("min_target_sections", 3))
    cands = []
    passing_docs = 0
    for nt, by in index.items():
        ok = {lg: e for lg, e in by.items() if e["source_words"] >= min_sw and e["target_words"] >= min_tw and e["sections"] >= min_sec}
        passing_docs += len(ok)
        if len(ok) >= min_langs:
            title = next(iter(ok.values()))["title"]
            cands.append({"norm_title": nt, "title": title, "langs": ok,
                          "source_words": max(e["source_words"] for e in ok.values())})
    cands.sort(key=lambda c: (-c["source_words"], c["title"]))
    snapshots: set[str] = set()
    for lg in paths:
        side = data_dir / "raw" / "cx" / f"{src}2{lg}" / "snapshot.txt"
        if side.exists():
            try:
                snapshots.add(side.read_text(encoding="utf-8").strip())
            except Exception:
                pass
    detected_snapshot = next(iter(snapshots)) if len(snapshots) == 1 else None
    mode = str(acfg.get("mode", "topics")).lower()
    count = int(acfg.get("count") or 3)
    selected: list[dict[str, Any]] = []
    unfilled: list[str] = []
    metadata_error: str | None = None
    cls_cache: dict[str, dict[str, Any]] = {}
    lookups = 0
    max_lookups = int(acfg.get("max_metadata_lookups", 40))

    def get_cls(c: dict[str, Any]) -> dict[str, Any]:
        nonlocal lookups, metadata_error
        nt = c["norm_title"]
        if nt in cls_cache:
            return cls_cache[nt]
        if lookups >= max_lookups:
            cls = {"title": c["title"], "description": None, "categories": [], "primary_topic": "Other", "topics": [], "scores": {},
                   "error": "max_metadata_lookups reached"}
        else:
            lookups += 1
            try:
                cls = _classify_anchor(data_dir, c["title"])
            except Exception as exc:  # noqa: BLE001 - metadata is best effort
                metadata_error = f"{type(exc).__name__}: {exc}"[:300]
                cls = {"title": c["title"], "description": None, "categories": [], "primary_topic": "Other", "topics": [], "scores": {}, "error": metadata_error}
        cls_cache[nt] = cls
        if cls.get("error") and metadata_error is None:
            metadata_error = str(cls["error"])[:300]
        return cls

    topic_overrides = {_norm_title(k): v for k, v in (acfg.get("topic_overrides") or {}).items()}

    def topic_for(c: dict[str, Any]) -> str:
        ov = topic_overrides.get(c["norm_title"])
        if ov:
            return ov
        return get_cls(c).get("primary_topic") or "Other"

    def matched_topics_for(c: dict[str, Any]) -> list[str]:
        ov = topic_overrides.get(c["norm_title"])
        if ov:
            return [ov]
        cls = get_cls(c)
        out = [x["topic"] for x in (cls.get("topics") or [])]
        pt = cls.get("primary_topic")
        if pt and pt not in out:
            out.append(pt)
        return out

    def add(c: dict[str, Any], topic: str) -> None:
        nt = c["norm_title"]
        if nt in topic_overrides:
            override = topic_overrides[nt]
            c2 = dict(c)
            c2["topic"] = override or "Other"
            c2["wiki"] = {"title": c["title"], "description": None, "categories": [],
                          "primary_topic": override, "topics": [{"topic": override, "score": 1}], "scores": {override: 1},
                          "note": "topic from config anchors.topic_overrides"}
            selected.append(c2)
            return
        cls = get_cls(c)
        c2 = dict(c)
        c2["topic"] = topic or "Other"
        c2["wiki"] = cls
        selected.append(c2)

    if mode == "titles":
        by_norm = {c["norm_title"]: c for c in cands}
        want = acfg.get("titles") or []
        for t in want:
            c = by_norm.get(_norm_title(t))
            if c is None:
                unfilled.append(str(t))
                continue
            if any(s["norm_title"] == c["norm_title"] for s in selected):
                continue
            add(c, topic_for(c))
        # extra count beyond explicit titles: fill with remaining auto candidates
        if len(selected) < count:
            used_topics = {s["topic"] for s in selected}
            for c in cands:
                if len(selected) >= count:
                    break
                if any(s["norm_title"] == c["norm_title"] for s in selected):
                    continue
                pt = topic_for(c)
                if pt in (None, "Other") or pt in used_topics:
                    continue
                used_topics.add(pt)
                add(c, pt)
    elif mode == "auto":
        used_topics: set[str] = set()
        for c in cands:
            if len(selected) >= count:
                break
            pt = topic_for(c)
            if pt == "Other" or pt in used_topics:
                continue
            used_topics.add(pt)
            add(c, pt)
        for c in cands:
            if len(selected) >= count:
                break
            if any(s["norm_title"] == c["norm_title"] for s in selected):
                continue
            add(c, topic_for(c))
    else:  # topics
        requested = [t for t in (acfg.get("topics") or topics.DEFAULT_TOPICS)]
        if count < len(requested):
            requested = requested[:count]
        for topic in requested:
            found = None
            for c in cands:
                if any(s["norm_title"] == c["norm_title"] for s in selected):
                    continue
                if topic in matched_topics_for(c):
                    found = (c, topic)
                    break
            if found is None:
                unfilled.append(topic)
            else:
                add(*found)
        # top-up to count with distinct primary topics, then any remaining
        used_topics = {s["topic"] for s in selected}
        for c in cands:
            if len(selected) >= count:
                break
            if any(s["norm_title"] == c["norm_title"] for s in selected):
                continue
            pt = topic_for(c)
            if pt != "Other" and pt not in used_topics:
                used_topics.add(pt)
                add(c, pt)
        for c in cands:
            if len(selected) >= count:
                break
            if any(s["norm_title"] == c["norm_title"] for s in selected):
                continue
            add(c, topic_for(c))

    if not selected and cands:
        fc = cands[0]
        add(fc, topic_for(fc))

    # Load full docs for selected anchors and build anchor records
    want = {c["norm_title"]: c for c in selected}
    collected: dict[str, dict[str, dict[str, Any]]] = {nt: {} for nt in want}
    for lang in langs:
        for line in paths[lang].open(encoding="utf-8"):
            if not line.strip():
                continue
            d = json.loads(line)
            nt = _norm_title((d.get("meta") or {}).get("sourceTitle"))
            if nt not in want:
                continue
            cur = collected[nt].get(lang)
            if cur is None or (d.get("stats") or {}).get("target_words", 0) > (cur.get("stats") or {}).get("target_words", 0):
                collected[nt][lang] = d

    anchors: list[dict[str, Any]] = []
    dropped: dict[str, str] = {}
    used_anchor_ids: set[str] = set()
    for c in selected:
        nt = c["norm_title"]
        raw = collected.get(nt) or {}
        tdocs_raw = {lang: raw[lang] for lang in langs if lang in raw and lang in c["langs"]}
        if len(tdocs_raw) < min_langs:
            dropped[c["title"]] = f"only {len(tdocs_raw)} language document(s) available after loading"
            continue
        aid = _unique_anchor_id(c["title"], cfg["anchor_lang"], used_anchor_ids)
        rec = build_anchor_record(c, tdocs_raw, cfg, anchor_id=aid)
        if rec is None:
            dropped[c["title"]] = "empty English source text"
            continue
        anchors.append(rec)
    info = {
        "mode": mode,
        "languages_indexed": totals,
        "docs_passing_filters": passing_docs,
        "candidates_considered": len(cands),
        "snapshot": detected_snapshot,
        "requested_topics": acfg.get("topics") if mode == "topics" else [],
        "unfilled_topics": unfilled,
        "dropped": dropped,
        "metadata_error": metadata_error,
        "selected": [{"anchor_id": a["anchor_id"], "source_title": a["source_title"], "topic": a["topic"],
                      "languages": a["languages"], "missing_languages": a["missing_languages"]} for a in anchors],
    }
    return anchors, info, paths


def _anchor_english_doc(anchor_id: str, source_title: str, source_url: str, source_text: str, meta: dict[str, Any], topic: str) -> dict[str, Any]:
    wc = len(source_text.split())
    sections = [{"seq": 0, "section_id": "anchor", "source": source_text, "mt": None, "target": source_text, "mt_engine": None}]
    return {
        "doc_id": f"{anchor_id}:en",
        "source_lang": "en", "target_lang": "en",
        "source_text": source_text, "target_text": source_text, "mt_text": source_text,
        "meta": {
            "translationId": f"{anchor_id}:en",
            "sourceTitle": source_title, "targetTitle": source_title,
            "sourceURL": source_url, "targetURL": source_url,
            "publishedDate": meta.get("publishedDate"),
            "sourceRevisionId": meta.get("sourceRevisionId"),
            "targetRevisionId": None,
        },
        "sections": sections,
        "stats": {
            "n_records": 1, "n_nonempty_sections": 1, "n_source_sections": 1, "n_target_sections": 1, "n_mt_sections": 0,
            "source_words": wc, "target_words": wc, "mt_words": 0,
            "source_chars": len(source_text), "target_chars": len(source_text),
            "mt_coverage_sections": 0.0, "mt_coverage_words": 0.0, "target_source_length_ratio": 1.0,
            "pe_edit_rate_mt_to_target": None,
            "source_sentences_approx": len([s for s in split_sentences(source_text) if s.text.strip()]),
            "target_sentences_approx": len([s for s in split_sentences(source_text) if s.text.strip()]),
            "mt_engines": {},
        },
        "lang": "en", "anchor_id": anchor_id, "anchor_lang": "en", "topic": topic, "is_anchor": True,
    }


def build_anchor_record(c: dict[str, Any], tdocs_raw: dict[str, dict[str, Any]], cfg: dict[str, Any],
                        *, anchor_id: str | None = None) -> dict[str, Any] | None:
    anchor_lang = cfg["anchor_lang"]
    topic = c.get("topic") or "Other"
    ref = max(tdocs_raw.values(), key=lambda d: len((d.get("source_text") or "").split()))
    en_text = (ref.get("source_text") or "").strip()
    if not en_text:
        return None
    ref_meta = ref.get("meta") or {}
    source_title = c["title"]
    anchor_id = anchor_id or f"{anchor_lang}:{_slug(source_title)}"
    source_url = clean_doc_url(ref_meta.get("sourceURL")) or f"https://en.wikipedia.org/wiki/{source_title.replace(' ', '_')}"
    en_doc = _anchor_english_doc(anchor_id, source_title, source_url, en_text, ref_meta, topic)
    target_docs: dict[str, dict[str, Any]] = {}
    for lang in cfg["languages"]:
        raw = tdocs_raw.get(lang)
        if raw is None:
            continue
        d = json.loads(json.dumps(raw))  # deep copy
        d = clean_doc_urls(d)
        orig_id = d["doc_id"]
        meta = d.get("meta") or {}
        if not (isinstance(meta.get("sourceURL"), str) and meta["sourceURL"].startswith(("http://", "https://"))):
            meta["sourceURL"] = source_url
        if not (isinstance(meta.get("targetURL"), str) and meta["targetURL"].startswith(("http://", "https://"))):
            meta["targetURL"] = source_url
        # canonical English source for the anchor (used by improve / untranslated_insert);
        # keep the original CX source-word stats alongside the canonical numbers
        d["source_text"] = en_text
        st = d.setdefault("stats", {})
        if "cx_source_words" not in st:
            st["cx_source_words"] = st.get("source_words")
            st["cx_source_chars"] = st.get("source_chars")
        st["source_words"] = len(en_text.split())
        st["source_chars"] = len(en_text)
        d["doc_id"] = f"{anchor_id}:{lang}"
        d["source_doc_id"] = orig_id
        d["anchor_id"] = anchor_id
        d["anchor_lang"] = anchor_lang
        d["lang"] = lang
        d["topic"] = topic
        d["is_anchor"] = False
        d["lang_pair"] = f"{anchor_lang}2{lang}"
        target_docs[lang] = d
    missing = [lang for lang in cfg["languages"] if lang not in target_docs]
    return {
        "anchor_id": anchor_id,
        "anchor_lang": anchor_lang,
        "topic": topic,
        "primary_topic": topic,
        "wiki": c.get("wiki") or {},
        "source_title": source_title,
        "source_url": source_url,
        "source_revision_ids": {"en": ref_meta.get("sourceRevisionId"),
                                **{lg: ((d.get("meta") or {}).get("sourceRevisionId")) for lg, d in target_docs.items()}},
        "published_date": ref_meta.get("publishedDate"),
        "languages": [lang for lang in cfg["languages"] if lang in target_docs],
        "missing_languages": missing,
        "target_doc_ids": {lang: d["doc_id"] for lang, d in target_docs.items()},
        "en_doc_id": en_doc["doc_id"],
        "en_doc": en_doc,
        "target_docs": target_docs,
    }


# ------------------------------------------------------------------------------------------------
# Anchor plans (English-derived perturbations mirrored across languages)
# ------------------------------------------------------------------------------------------------

_NUM_RE = re.compile(r"\d[\d.,]*\d|\d")
_TOKEN_RE = re.compile(r"\d[\d.,]*\d|\d|[A-ZÀ-ÖØ-Þ][\w'’-]{2,}")
_FRAG_STRIP = "\"'“”„«»,;:()[]"
_SINGLE_ENTITY_RE = re.compile(r"^[A-ZÀ-ÖØ-Þ][\w'’-]{2,}$")
_TEMPLATE_RE = re.compile(
    r"\|\s*[\w-]+\s*=|↑|\b(?:Vorlage|Cite\s+\w+|Fehler bei Vorlage|Abgerufen|Webarchive|Internetquelle|"
    r"ISBN|doi|JSTOR|PMID|PMC|archived from|Retrieved|Externí odkazy|Reference[s]?|Originally|"
    r"News Network|Baltimore Sun|Press Release|Associated Press|Parameter|link is dead|dead link)\b",
    re.IGNORECASE,
)
# Capitalised non-entities that should not be used as ne_swap replacements.
_NON_ENTITY_WORDS = {
    "january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
    "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "the", "this", "that", "these", "those", "he", "she", "it", "they", "we", "you", "his", "her", "its",
    "their", "there", "here", "when", "while", "also", "only", "even", "many", "most", "some", "all", "one",
    "two", "three", "four", "five", "however", "meanwhile", "later", "earlier", "today", "yesterday",
    "tomorrow", "north", "south", "east", "west", "new", "old", "first", "second", "third", "after", "before",
    "during", "following", "in", "on", "at", "by", "for", "from", "with", "as", "but", "and", "or", "if",
    "english", "french", "german", "indian", "american", "russian", "soviet", "czech", "chinese", "israeli",
    "african", "european", "asian", "british", "japanese", "italian", "spanish", "polish", "ukrainian",
    "government", "police", "army", "navy", "war", "world", "state", "university", "institute", "committee",
    "company", "ministry", "court", "party", "union", "council", "bureau", "department", "society",
    "association", "organization", "organisation",
}


def _token_pattern(token: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(token)}(?!\w)")


def _token_count(text: str, token: str) -> int:
    return len(_token_pattern(token).findall(text)) if token else 0


def _token_span(text: str, token: str) -> tuple[int, int] | None:
    """Position of a whole-token (word-boundary) match, or None if not exactly one match."""
    matches = list(_token_pattern(token).finditer(text)) if token else []
    if len(matches) != 1:
        return None
    return matches[0].start(), matches[0].end()


# Sentence pieces that end in an abbreviation are likely fragments from a naive sentence splitter
# (e.g. German "…in der St." + "Petersburger Baukommission…"); never use them as anchored loci.
_ABBREV_END_RE = re.compile(
    r"(?:\b(?:St|Dr|Mr|Mrs|Ms|Prof|Gen|Col|Lt|Sgt|Capt|No|Nos|vs|etc|bzw|ca|Nr|Vol|ed|al|Jr|Sr|Inc|Ltd|Co|p|pp|"
    r"z\.B|d\.h|u\.a|Abs|Art|Hrsg|vgl|ggf|inkl|zzgl|evtl|dt|engl|frz|lat)\.|(?<![A-Za-z])[A-Z]\.)\s*$"
)


def _ends_with_abbreviation(sent_text: str) -> bool:
    return bool(_ABBREV_END_RE.search((sent_text or "").strip()))


def _is_prose_like(sent_text: str) -> bool:
    """Reject citation/template lines and other non-prose units (used for anchored alignment)."""
    t = (sent_text or "").strip()
    if not t or "\n" in t:
        return False
    if legacy_is_junk_sentence(t):
        return False
    if _TEMPLATE_RE.search(t):
        return False
    if not sentence_start_ok(t[0]):
        return False
    # list/template-ish: too many pipes/equals or no sentence-final punctuation
    if t.count("|") >= 1 or t.count("=") >= 2:
        return False
    return True


def _plan_sentences(text: str, *, min_words: int = 10, max_words: int = 45) -> list[Any]:
    out = []
    for s in split_sentences(text):
        t = s.text.strip()
        w = len(t.split())
        if not (min_words <= w <= max_words):
            continue
        if text.count(t) != 1:
            continue
        if not _is_prose_like(t) or _ends_with_abbreviation(t):
            continue
        out.append(s)
    return out


def _candidate_tokens(sentence_text: str) -> list[str]:
    toks: list[str] = []
    for m in _TOKEN_RE.finditer(sentence_text):
        tok = m.group().strip(".,;:()")
        if not tok or len(tok) < 3:
            continue
        if tok.isdigit() and len(tok) < 3:
            continue
        if tok in _ENTITY_STOPWORDS:
            continue
        if tok not in toks:
            toks.append(tok)
    return toks


def _find_aligned_sentence(text: str, token: str) -> Any | None:
    """Find the unique prose-like sentence containing `token` as a whole token."""
    if not token or _token_count(text, token) != 1:
        return None
    cands = []
    for s in split_sentences(text):
        st = s.text.strip()
        if len(st.split()) < 4 or text.count(st) != 1:
            continue
        if not _is_prose_like(st) or _ends_with_abbreviation(st):
            continue
        if _token_count(st, token) != 1:
            continue
        cands.append(s)
    return cands[0] if len(cands) == 1 else None


def _truncate_sentence(sent_text: str) -> tuple[str, str, int, int] | None:
    """Drop the final clause of a sentence at a clause-starter boundary."""
    st = sent_text
    total = len(st.split())
    depth = 0
    cands: list[tuple[int, str, int]] = []
    for idx, ch in enumerate(st):
        if ch == "(":
            depth += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            continue
        if depth > 0:
            continue
        is_boundary = ch in ",;:"
        is_spaced_dash = ch in "—–" and 0 < idx < len(st) - 1 and st[idx - 1] == " " and st[idx + 1] == " "
        if not (is_boundary or is_spaced_dash):
            continue
        if ch == "," and 0 < idx < len(st) - 1 and st[idx - 1].isdigit() and st[idx + 1].isdigit():
            continue
        before = st[:idx].rstrip()
        k = len(before.split())
        if k < 4 or (total - k) < 3:
            continue
        if not (0.45 <= k / total <= 0.9):
            continue
        after = st[idx + 1:].lstrip(" ,;:—–-")
        m = re.match(r"[^\W\d_]+", after, re.UNICODE)
        if not m or m.group().lower() not in _CLAUSE_STARTERS:
            continue
        cands.append((idx, before, k))
    if not cands:
        return None
    i, before, k = cands[-1]
    new_sent = before.rstrip(",;:—–- ") + "."
    removed = st[i:].strip(" ,;:—–-")
    if new_sent == st or not removed:
        return None
    return new_sent, removed, k, total


def _mutate_number_token(tok: str, rng: random.Random) -> str | None:
    digits = [i for i, ch in enumerate(tok) if ch.isdigit()]
    if not digits:
        return None
    for _ in range(12):
        pos = rng.choice(digits)
        old = tok[pos]
        choices = [str((int(old) + d) % 10) for d in (1, 2, 3, 7, 8, 9)]
        new = rng.choice(choices)
        if new == old:
            continue
        if pos == digits[0] and new == "0":
            continue
        return tok[:pos] + new + tok[pos + 1:]
    return None


def _pick_fragment(sent_text: str, rng: random.Random) -> str | None:
    """Pick a contiguous 3-7 word English phrase from the sentence (keeps internal function words)."""
    tokens = sent_text.split()
    if len(tokens) < 4:
        return None
    for _ in range(12):
        start = rng.randint(0, max(0, len(tokens) - 3))
        max_k = min(7, len(tokens) - start)
        k = rng.randint(3, max_k)
        piece = " ".join(tokens[start:start + k]).strip(_FRAG_STRIP)
        if len(piece.split()) >= 3 and any(ch.isalpha() for ch in piece) and piece[0].isalpha():
            return piece
    return None


def _select_llm_sentences(target_text: str, ops: list[str], seed: int, doc_id: str, *, min_words: int = 10, max_words: int = 40) -> dict[str, str | None]:
    """Like llm_perturb.select_op_sentences but restricted to prose-like (non-template) sentences."""
    rng = random.Random(f"{seed}:{doc_id}:llm_perturb")
    sents = [s for s in prose_sentences(target_text, min_words=8) if _is_prose_like(s.text)]
    seen = Counter(s.text for s in sents)
    uniq = [s for s in sents if seen[s.text] == 1 and target_text.count(s.text) == 1
            and min_words <= len(s.text.split()) <= max_words]
    order = uniq[:]
    rng.shuffle(order)
    if not order:
        return {op: None for op in ops}
    return {op: order[i % len(order)].text for i, op in enumerate(ops)}


def build_anchor_plans(anchor: dict[str, Any], ops: list[str], seed: int) -> list[dict[str, Any]]:
    """Derive deterministic anchored loci from the English source text for each anchored op."""
    en_text = anchor["en_doc"]["source_text"]
    tdocs = anchor["target_docs"]
    langs = list(tdocs.keys())
    sents = _plan_sentences(en_text)
    rng = random.Random(f"{seed}:{anchor['anchor_id']}:anchor_plan")
    rng.shuffle(sents)
    plans: list[dict[str, Any]] = []
    for op in ops:
        op_rng = random.Random(f"{seed}:{anchor['anchor_id']}:anchor_plan:{op}")
        plan: dict[str, Any] | None = None
        if op in ("sentence_delete", "sentence_duplicate", "sentence_truncate", "untranslated_insert"):
            for sent in sents:
                toks = [t for t in _candidate_tokens(sent.text)
                        if _token_count(sent.text, t) == 1 and _token_count(en_text, t) == 1
                        and all(_find_aligned_sentence(tdocs[lg]["target_text"], t) is not None for lg in langs)]
                if not toks:
                    continue
                tok = toks[0]
                aligned = {lg: _find_aligned_sentence(tdocs[lg]["target_text"], tok) for lg in langs}
                if any(v is None for v in aligned.values()):
                    continue
                if op == "sentence_truncate":
                    if _truncate_sentence(sent.text) is None:
                        continue
                    if any(_truncate_sentence(aligned[lg].text) is None for lg in langs):
                        continue
                plan = {"op": op, "source_sentence": sent.text, "token": tok,
                        "aligned_sentences": {lg: aligned[lg].text for lg in langs}}
                if op == "untranslated_insert":
                    frag = _pick_fragment(sent.text, op_rng)
                    if not frag:
                        plan = None
                        continue
                    plan["fragment"] = frag
                break
        elif op == "num_swap":
            for sent in sents:
                for tok in _candidate_tokens(sent.text):
                    if not re.fullmatch(r"\d[\d.,]*\d|\d", tok):
                        continue
                    if en_text.count(tok) != 1 or _token_count(en_text, tok) != 1:
                        continue
                    if not all(_token_count(tdocs[lg]["target_text"], tok) == 1 for lg in langs):
                        continue
                    new_tok = _mutate_number_token(tok, op_rng)
                    if not new_tok:
                        continue
                    plan = {"op": op, "source_sentence": sent.text, "token": tok, "new_token": new_tok}
                    break
                if plan:
                    break
        elif op == "ne_swap":
            en_ents = extract_entities(en_text)
            # only standalone, single-token, capitalised names as source token and replacement
            repl_pool = [e.strip() for e in en_ents
                         if _SINGLE_ENTITY_RE.match(e.strip()) and e.strip() not in _ENTITY_STOPWORDS
                         and e.strip().lower() not in _NON_ENTITY_WORDS]
            for sent in sents:
                for tok in _candidate_tokens(sent.text):
                    if (not _SINGLE_ENTITY_RE.match(tok) or tok in _ENTITY_STOPWORDS or len(tok) < 4
                            or tok.lower() in _NON_ENTITY_WORDS):
                        continue
                    if _token_count(en_text, tok) != 1:
                        continue
                    if not all(_token_count(tdocs[lg]["target_text"], tok) == 1 for lg in langs):
                        continue
                    pool = [e for e in repl_pool if e != tok and e.lower() != tok.lower()]
                    if not pool:
                        continue
                    repl = op_rng.choice(pool)
                    plan = {"op": op, "source_sentence": sent.text, "token": tok, "new_token": repl}
                    break
                if plan:
                    break
        if plan is None:
            continue
        plan["plan_id"] = f"{anchor['anchor_id']}:{op}"
        plan["anchor_id"] = anchor["anchor_id"]
        plan["anchor_lang"] = anchor["anchor_lang"]
        plan["languages"] = {lg: {"token_aligned": True} for lg in langs}
        plans.append(plan)
    return plans


def _row_base(anchor: dict[str, Any], lang: str, doc: dict[str, Any]) -> dict[str, Any]:
    meta = doc.get("meta") or {}
    return {
        "anchor_id": anchor["anchor_id"], "anchor_lang": anchor["anchor_lang"], "lang": lang,
        "topic": anchor["topic"], "doc_id": doc["doc_id"], "source_doc_id": doc.get("source_doc_id"),
        "lang_pair": f"{anchor['anchor_lang']}2{lang}", "source_lang": anchor["anchor_lang"], "target_lang": lang,
        "source_title": meta.get("sourceTitle") or anchor["source_title"],
        "target_title": meta.get("targetTitle") or anchor["source_title"],
        "source_url": meta.get("sourceURL") or anchor["source_url"],
        "target_url": meta.get("targetURL") or anchor["source_url"],
        "published_date": meta.get("publishedDate"), "doc_stats": doc.get("stats") or {},
    }


def _make_row(anchor: dict[str, Any], lang: str, doc: dict[str, Any], record_suffix: str, candidate_kind: str,
              perturbation: str | None, candidate_text: str, annotations: dict[str, Any], *,
              plan_id: str | None = None, anchor_scope: str | None = None, **extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        **_row_base(anchor, lang, doc),
        "record_id": f"{anchor['anchor_id']}:{lang}:{record_suffix}",
        "candidate_kind": candidate_kind,
        "perturbation": perturbation,
        "candidate_text": candidate_text,
        "annotations": annotations,
    }
    if plan_id is not None:
        row["plan_id"] = plan_id
    if anchor_scope is not None:
        row["anchor_scope"] = anchor_scope
    row.update(extra)
    return row


def _instantiate_plan_perturbation(plan: dict[str, Any], anchor: dict[str, Any], lang: str,
                                    doc: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Instantiate an anchor plan on one language document. Returns (row_or_None, status_reason)."""
    is_anchor = lang == anchor["anchor_lang"]
    text = doc["target_text"]
    op = plan["op"]
    pid = plan["plan_id"]
    spec = PERTURBATIONS[op]
    kind = "anchor_perturbed" if is_anchor else "perturbed"
    scope = "anchored"
    suffix = f"p_{op}"
    src_note = f"anchored plan {pid}"

    if op == "untranslated_insert":
        if is_anchor:
            return None, "skipped_anchor_lang"
        frag = plan.get("fragment") or ""
        if not frag:
            return None, "missing_fragment"
        sent = _find_aligned_sentence(text, plan["token"]) if plan.get("token") else None
        if sent is not None:
            pos = sent.end
            aligned = True
        else:
            sents = prose_sentences(text, min_words=6) or split_sentences(text)
            if not sents:
                return None, "no_target_sentence"
            pos = random.Random(f"{pid}:{lang}:fallback").choice(sents).end
            aligned = False
        prefix = "" if pos == 0 else " "
        new_text = text[:pos] + prefix + frag + text[pos:]
        start = pos + len(prefix)
        err = make_error("accuracy", "untranslated", "major", start, start + len(frag), frag,
                         perturbation=op,
                         note=f"source-language fragment left untranslated and inserted ({src_note}; aligned={aligned})",
                         source_inspiration=f"anchored untranslated insert · {spec['research']}")
        words = max(1, len(new_text.split()))
        row = _make_row(anchor, lang, doc, suffix, kind, op, new_text,
                        {"label_status": "gold_by_construction", "errors": [err], "scores": score_errors([err], words)},
                        plan_id=pid, anchor_scope=scope)
        return row, ("applied" if aligned else "applied_fallback")

    if op in ("sentence_delete", "sentence_duplicate", "sentence_truncate"):
        if is_anchor:
            sent_text = plan["source_sentence"]
            if text.count(sent_text) != 1:
                return None, "anchor_sentence_not_unique"
            pos = text.find(sent_text)
            end = pos + len(sent_text)
        else:
            sent = _find_aligned_sentence(text, plan["token"]) if plan.get("token") else None
            if sent is None:
                return None, "not_aligned"
            sent_text, pos, end = sent.text, sent.start, sent.end
        if op == "sentence_delete":
            left = text[:pos].rstrip()
            right = text[end:]
            new_text = left + right
            err = make_error("accuracy", "omission", "major", len(left), len(left), "", perturbation=op,
                             removed_text=sent_text, note=f"whole sentence omitted ({src_note})",
                             source_inspiration=f"anchored sentence delete · {spec['research']}")
        elif op == "sentence_duplicate":
            ins = " " + sent_text
            new_text = text[:end] + ins + text[end:]
            ns = end + 1
            err = make_error("accuracy", "addition", "major", ns, ns + len(sent_text), sent_text, perturbation=op,
                             note=f"sentence duplicated ({src_note})",
                             source_inspiration=f"anchored sentence duplicate · {spec['research']}")
        else:
            tr = _truncate_sentence(sent_text)
            if tr is None:
                return None, "not_truncatable"
            new_sent, removed, k, total = tr
            new_text = text[:pos] + new_sent + text[end:]
            npos = pos + len(new_sent)
            err = make_error("accuracy", "omission", "major", npos, npos, "", perturbation=op,
                             removed_text=removed, original_span_text=sent_text,
                             note=f"final clause removed at a punctuation boundary ({round((1 - k / total) * 100)}% of words dropped; {src_note})",
                             source_inspiration=f"anchored sentence truncate · {spec['research']}")
        words = max(1, len(new_text.split()))
        row = _make_row(anchor, lang, doc, suffix, kind, op, new_text,
                        {"label_status": "gold_by_construction", "errors": [err], "scores": score_errors([err], words)},
                        plan_id=pid, anchor_scope=scope)
        return row, "applied"

    if op in ("num_swap", "ne_swap"):
        tok = plan.get("token") or ""
        repl = plan.get("new_token") or ""
        span = _token_span(text, tok) if tok and repl else None
        if span is None:
            return None, "anchor_token_not_unique"
        pos, end = span
        new_text = text[:pos] + repl + text[end:]
        if op == "num_swap":
            err = make_error("accuracy", "mistranslation", "major", pos, pos + len(repl), repl, perturbation=op,
                             original_span_text=tok, note=f"one digit of a number changed ({src_note})",
                             source_inspiration=f"anchored number swap · {spec['research']}")
        else:
            err = make_error("accuracy", "mistranslation", "major", pos, pos + len(repl), repl, perturbation=op,
                             original_span_text=tok, note=f"named entity replaced by another entity ({src_note})",
                             source_inspiration=f"anchored entity swap · {spec['research']}")
        words = max(1, len(new_text.split()))
        row = _make_row(anchor, lang, doc, suffix, kind, op, new_text,
                        {"label_status": "gold_by_construction", "errors": [err], "scores": score_errors([err], words)},
                        plan_id=pid, anchor_scope=scope)
        return row, "applied"

    return None, "unsupported_op"


# ------------------------------------------------------------------------------------------------
# Deterministic rows (anchor + target languages)
# ------------------------------------------------------------------------------------------------


def _deterministic_ops(cfg: dict[str, Any]) -> list[str]:
    det = cfg["perturbation"].get("deterministic_ops", "all")
    if det == "all":
        return list(PERTURBATIONS.keys())
    return [op for op in det if op in PERTURBATIONS]


def _doc_stress_ops(cfg: dict[str, Any]) -> list[str]:
    ds = cfg["perturbation"].get("doc_stress_ops", "all")
    if ds == "all":
        from .doc_stress import DOC_STRESS_OPS
        return list(DOC_STRESS_OPS)
    from .doc_stress import DOC_STRESS_OPS
    return [op for op in ds if op in DOC_STRESS_OPS]


def _error_sentence_ok(target_text: str, op: str, err: dict[str, Any]) -> bool:
    """Check that the sentence affected by a language-local deterministic op is prose-like."""
    if op == "sentence_delete":
        return _is_prose_like(str(err.get("removed_text") or ""))
    if op == "sentence_duplicate":
        return _is_prose_like(str(err.get("span_text") or ""))
    if op == "sentence_truncate":
        return _is_prose_like(str(err.get("original_span_text") or ""))
    if op == "unrelated_insert":
        return _is_prose_like(str(err.get("span_text") or ""))
    if op == "untranslated_insert":
        return True
    pos = int(err.get("span_start") or 0)
    for s in split_sentences(target_text):
        if s.start <= pos <= s.end:
            return _is_prose_like(s.text)
    return True


def _apply_local_prose_op(target_text: str, op: str, seed_key: str, ctx: dict[str, Any], *, attempts: int = 8) -> dict[str, Any] | None:
    """Apply a language-local deterministic op, retrying with derived rng seeds if it lands on a
    citation/template/non-prose sentence (first attempt uses the original seed for determinism)."""
    for attempt in range(attempts):
        rng = random.Random(seed_key if attempt == 0 else f"{seed_key}:retry{attempt}")
        res = apply_perturbation(target_text, op, rng, dict(ctx))
        if res is None:
            return None
        if _error_sentence_ok(target_text, op, res["error"]):
            return res
    return None


def build_anchored_deterministic_rows(anchors: list[dict[str, Any]], cfg: dict[str, Any], seed: int,
                                      plans_by_anchor: dict[str, dict[str, dict[str, Any]]],
                                      ) -> tuple[list[dict[str, Any]], dict[str, dict[str, dict[str, str]]]]:
    """Build anchor_clean / anchor_perturbed / perturbed / cx_pe / cx_mt / doc_stress rows."""
    anchor_lang = cfg["anchor_lang"]
    langs = cfg["languages"]
    det_ops = _deterministic_ops(cfg)
    anchored_ops = [op for op in (cfg["perturbation"].get("anchored_ops") or []) if op in set(det_ops)]
    rows: list[dict[str, Any]] = []
    plan_status: dict[str, dict[str, dict[str, str]]] = {}

    # Pools per language across anchors (English anchor docs + target docs)
    docs_by_lang: dict[str, list[dict[str, Any]]] = {anchor_lang: [a["en_doc"] for a in anchors]}
    for lang in langs:
        docs_by_lang[lang] = [a["target_docs"][lang] for a in anchors if lang in a["target_docs"]]
    pools_by_lang: dict[str, list[dict[str, Any]]] = {}
    for lang, docs_l in docs_by_lang.items():
        if docs_l:
            pools_by_lang[lang] = build_pools(docs_l, seed)

    for a in anchors:
        aid = a["anchor_id"]
        plans_by_anchor.setdefault(aid, {})
        plan_status[aid] = {}
        # ---- anchor language (English) rows -------------------------------------------------
        en_doc = a["en_doc"]
        en_text = en_doc["source_text"]
        en_words = max(1, len(en_text.split()))
        rows.append(_make_row(
            a, anchor_lang, en_doc, "anchor_clean", "anchor_clean", None, en_text,
            {"label_status": "anchor_reference", "errors": [], "scores": score_errors([], en_words),
             "note": "Clean English source article used as the anchor/reference text. No improvement tier is produced for the anchor language."},
            anchor_scope="anchor_source",
        ))
        # local deterministic perturbations (anchor language)
        en_ctx_base = {"source_text": en_text}
        if pools_by_lang.get(anchor_lang):
            idx = docs_by_lang[anchor_lang].index(en_doc)
            en_ctx_base.update(pools_by_lang[anchor_lang][idx])
        rng_seed = random.Random(f"{seed}:{aid}:{anchor_lang}:anchor_local")
        kind_seeds = {k: rng_seed.getrandbits(64) for k in PERTURBATIONS}
        for op in det_ops:
            plan = plans_by_anchor[aid].get(op)
            if op in anchored_ops and plan is not None:
                row, status = _instantiate_plan_perturbation(plan, a, anchor_lang, en_doc)
                plan_status[aid].setdefault(plan["plan_id"], {})[anchor_lang] = status
                if row is not None:
                    rows.append(row)
                    continue
                if op == "untranslated_insert":
                    continue  # never insert English into the English anchor as an error
                # fall through to local English op if plan instantiation failed
                plan_status[aid][plan["plan_id"]][anchor_lang] = f"fallback_local:{status}"
            elif op == "untranslated_insert":
                continue  # does not make sense for the anchor language
            res = _apply_local_prose_op(en_text, op, str(kind_seeds[op]), en_ctx_base)
            if res is None:
                continue
            err = res["error"]
            new_text = res["text"]
            rows.append(_make_row(
                a, anchor_lang, en_doc, f"p_{op}", "anchor_perturbed", op, new_text,
                {"label_status": "gold_by_construction", "errors": [err],
                 "scores": score_errors([err], max(1, len(new_text.split())))},
                anchor_scope="anchor_local",
            ))

        # ---- target language rows ------------------------------------------------------------
        for lang in langs:
            doc = a["target_docs"].get(lang)
            if doc is None:
                continue
            target_text = doc["target_text"]
            mt_text = doc.get("mt_text") or ""
            lp = f"{anchor_lang}2{lang}"
            pe_words = max(1, len(target_text.split()))
            rows.append(_make_row(
                a, lang, doc, "cx_pe", "cx_pe", None, target_text,
                {"label_status": "clean_seed_assumed", "errors": [], "scores": score_errors([], pe_words),
                 "note": "Published human post-edited CX translation; treated as error-free seed. Not guaranteed MQM-clean in reality."},
                anchor_scope="language_local",
            ))
            if mt_text:
                st = doc.get("stats") or {}
                rows.append(_make_row(
                    a, lang, doc, "cx_mt", "cx_mt", None, mt_text,
                    {"label_status": "unlabeled_proxy_only", "errors": [], "scores": None,
                     "proxy": {"mt_words": st.get("mt_words"), "mt_coverage_words": st.get("mt_coverage_words"),
                               "pe_edit_rate_mt_to_target": st.get("pe_edit_rate_mt_to_target"),
                               "mt_engines": st.get("mt_engines")},
                     "note": "Raw CX machine translation; no MQM label this iteration (judge pass out of scope)."},
                    anchor_scope="language_local",
                ))
            ctx_base: dict[str, Any] = {"source_text": en_text}
            if pools_by_lang.get(lang):
                idx = docs_by_lang[lang].index(doc)
                ctx_base.update(pools_by_lang[lang][idx])
            rng_seed = random.Random(f"{seed}:{aid}:{lang}:anchor_local")
            kind_seeds = {k: rng_seed.getrandbits(64) for k in PERTURBATIONS}
            for op in det_ops:
                plan = plans_by_anchor[aid].get(op)
                if op in anchored_ops and plan is not None:
                    row, status = _instantiate_plan_perturbation(plan, a, lang, doc)
                    plan_status[aid].setdefault(plan["plan_id"], {})[lang] = status
                    if row is not None:
                        rows.append(row)
                        continue
                    plan_status[aid][plan["plan_id"]][lang] = f"fallback_local:{status}"
                res = _apply_local_prose_op(target_text, op, str(kind_seeds[op]), ctx_base)
                if res is None:
                    continue
                err = res["error"]
                new_text = res["text"]
                rows.append(_make_row(
                    a, lang, doc, f"p_{op}", "perturbed", op, new_text,
                    {"label_status": "gold_by_construction", "errors": [err],
                     "scores": score_errors([err], max(1, len(new_text.split())))},
                    anchor_scope="language_local",
                ))

    # ---- doc-level stress (anchor language + targets), generated once per language -----------
    stress_ops = _doc_stress_ops(cfg)
    for lang in [anchor_lang, *langs]:
        docs_l = docs_by_lang.get(lang) or []
        if not docs_l:
            continue
        lp = f"{anchor_lang}2{lang}"
        stress_rows = make_doc_stress_rows(lp, docs_l, seed)
        anchor_by_doc: dict[str, dict[str, Any]] = {}
        for aa in anchors:
            if lang == anchor_lang:
                anchor_by_doc[aa["en_doc"]["doc_id"]] = aa
            elif lang in aa["target_docs"]:
                anchor_by_doc[aa["target_docs"][lang]["doc_id"]] = aa
        for r in stress_rows:
            if stress_ops and r.get("perturbation") not in stress_ops:
                continue
            a2 = anchor_by_doc.get(r["doc_id"])
            if a2 is None:
                continue
            doc2 = a2["en_doc"] if lang == anchor_lang else a2["target_docs"][lang]
            kind = "anchor_doc_stress" if lang == anchor_lang else "doc_stress"
            ann = r["annotations"]
            ann.setdefault("label_status", "gold_by_construction")
            rows.append(_make_row(
                a2, lang, doc2, f"stress_{r['perturbation']}", kind, r["perturbation"], r["candidate_text"], ann,
                anchor_scope="anchor_source" if lang == anchor_lang else "language_local",
            ))
    return rows, plan_status


# ------------------------------------------------------------------------------------------------
# LLM stages for anchored build (target languages only)
# ------------------------------------------------------------------------------------------------


def run_anchored_llm_improvements(backend, anchors: list[dict[str, Any]], cfg: dict[str, Any], *,
                                  max_output_tokens: int, calls: list[dict[str, Any]],
                                  failures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """BETTER tier for target languages only (never for the anchor language)."""
    rows: list[dict[str, Any]] = []
    if not cfg["llm"].get("improve_target_langs", True):
        return rows
    anchor_lang = cfg["anchor_lang"]
    docs_by_rid: dict[str, dict[str, Any]] = {}
    requests: list[JSONRequest] = []
    for a in anchors:
        for lang, doc in a["target_docs"].items():
            if lang == anchor_lang:
                continue  # never improve the anchor language
            lp = f"{anchor_lang}2{lang}"
            rid = f"improve:{lp}:{doc['doc_id']}:{IMPROVE_PROMPT_VERSION}"
            user = build_improve_user_prompt(doc)
            target_for_validation = doc["target_text"]

            def validator(payload: dict[str, Any], _t: str = target_for_validation, _d: str = str(doc["doc_id"])) -> tuple[bool, Any]:
                ok, problems, _ = validate_improve_payload(payload, _t, _d)
                return ok, problems

            requests.append(JSONRequest(request_id=rid, system=build_improve_system_prompt(anchor_lang, lang), user=user,
                                        schema_name="translation_improvement", schema=IMPROVE_SCHEMA,
                                        validator=validator, max_output_tokens=max_output_tokens))
            docs_by_rid[rid] = {"anchor": a, "lang": lang, "doc": doc, "lp": lp}
    results = run_json_requests(backend, requests)
    for req in requests:
        rid = req.request_id
        meta = docs_by_rid[rid]
        a, lang, doc, lp = meta["anchor"], meta["lang"], meta["doc"], meta["lp"]
        res = results.get(rid)
        if isinstance(res, LLMValidationError):
            _log_rejected_error(calls, failures, backend=backend, kind="improve", request_id=rid,
                                doc_id=doc["doc_id"], op=None, exc=res)
            continue
        if res is None:
            raise LLMError(f"no response produced for improve request {rid!r}")
        resp = res
        ok, problems, info = validate_improve_payload(resp.parsed, doc["target_text"], doc["doc_id"])
        if not ok:
            _log_call(calls, request_id=rid, kind="improve", doc_id=doc["doc_id"], op=None, status="rejected", resp=resp, problems=problems)
            failure = {"request_id": rid, "kind": "improve", "doc_id": doc["doc_id"], "status": "rejected", "problems": problems}
            if info.get("rejection_reason") == NO_OP_BETTER_REASON or info.get("no_op_better"):
                failure["reason"] = NO_OP_BETTER_REASON
                failure["no_op_better"] = True
            failures.append(failure)
            continue
        payload = {"doc_id": doc["doc_id"], "improved_text": info["improved_text"], "edits": info["edits"]}
        row = build_improved_row(lp, doc, payload, info, provenance={
            "provider": resp.provider, "model": resp.model, "request_id": resp.request_id, "cached": resp.cached,
        })
        row["record_id"] = f"{a['anchor_id']}:{lang}:better"
        row.update({"anchor_id": a["anchor_id"], "anchor_lang": anchor_lang, "lang": lang, "topic": a["topic"],
                    "anchor_scope": "anchored"})
        rows.append(row)
        _log_call(calls, request_id=rid, kind="improve", doc_id=doc["doc_id"], op=None, status="accepted", resp=resp)
    return rows


def run_anchored_llm_perturbations(backend, anchors: list[dict[str, Any]], cfg: dict[str, Any], *, ops: list[str],
                                   seed: int, max_output_tokens: int, calls: list[dict[str, Any]],
                                   failures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not ops:
        return rows
    anchor_lang = cfg["anchor_lang"]
    requests: list[JSONRequest] = []
    meta_by_rid: dict[str, dict[str, Any]] = {}
    for a in anchors:
        for lang, doc in a["target_docs"].items():
            if lang == anchor_lang:
                continue
            lp = f"{anchor_lang}2{lang}"
            sentence_map = _select_llm_sentences(doc["target_text"], ops, seed, doc["doc_id"])
            system = build_perturb_system_prompt(anchor_lang, lang)
            for op in ops:
                sentence = sentence_map.get(op)
                if not sentence:
                    failures.append({"request_id": None, "kind": "llm_perturb", "doc_id": doc["doc_id"], "op": op,
                                     "status": "skipped_no_sentence",
                                     "reason": "no unique prose sentence of eligible length in this document"})
                    continue
                rid = f"perturb:{lp}:{doc['doc_id']}:{op}:{PERTURB_PROMPT_VERSION}"
                user = build_perturb_user_prompt(
                    op, sentence, lang, context=select_sentence_context(doc["target_text"], sentence),
                )

                def validator(payload: dict[str, Any], _op: str = op, _sent: str = sentence) -> tuple[bool, Any]:
                    # Anchored builds keep legacy replay-fixture compatibility; MetaDocEval QC/verifier is
                    # enforced in the triplet LLM tier.
                    ok, problems, _ = validate_llm_perturb_payload(_op, _sent, payload, enforce_qc=False)
                    return ok, problems

                requests.append(JSONRequest(request_id=rid, system=system, user=user,
                                            schema_name="single_error_perturbation", schema=PERTURB_SCHEMA,
                                            validator=validator, max_output_tokens=max_output_tokens))
                meta_by_rid[rid] = {"anchor": a, "lang": lang, "doc": doc, "lp": lp, "op": op, "sentence": sentence}
    results = run_json_requests(backend, requests)
    for req in requests:
        rid = req.request_id
        m = meta_by_rid[rid]
        a, lang, doc, lp, op, sentence = m["anchor"], m["lang"], m["doc"], m["lp"], m["op"], m["sentence"]
        res = results.get(rid)
        if isinstance(res, LLMValidationError):
            _log_rejected_error(calls, failures, backend=backend, kind="llm_perturb", request_id=rid,
                                doc_id=doc["doc_id"], op=op, exc=res)
            continue
        if res is None:
            raise LLMError(f"no response produced for llm_perturb request {rid!r}")
        resp = res
        payload = resp.parsed
        if payload.get("skip") is True:
            _log_call(calls, request_id=rid, kind="llm_perturb", doc_id=doc["doc_id"], op=op, status="skipped", resp=resp)
            failures.append({"request_id": rid, "kind": "llm_perturb", "doc_id": doc["doc_id"], "op": op, "status": "skipped",
                             "reason": str(payload.get("reason") or "")[:300], "target_sentence": sentence})
            continue
        ok, problems, info = validate_llm_perturb_payload(op, sentence, payload, enforce_qc=False)
        if not ok:
            _log_call(calls, request_id=rid, kind="llm_perturb", doc_id=doc["doc_id"], op=op, status="rejected", resp=resp, problems=problems)
            failures.append({"request_id": rid, "kind": "llm_perturb", "doc_id": doc["doc_id"], "op": op, "status": "rejected", "problems": problems})
            continue
        row, err = build_llm_perturb_row(lp, doc, op, sentence, payload, provenance={
            "provider": resp.provider, "model": resp.model, "request_id": resp.request_id, "cached": resp.cached,
        })
        if row is None:
            _log_call(calls, request_id=rid, kind="llm_perturb", doc_id=doc["doc_id"], op=op, status="rejected", resp=resp, error=err)
            failures.append({"request_id": rid, "kind": "llm_perturb", "doc_id": doc["doc_id"], "op": op, "status": "rejected", "error": err})
            continue
        row["record_id"] = f"{a['anchor_id']}:{lang}:llm_{op}"
        row.update({"anchor_id": a["anchor_id"], "anchor_lang": anchor_lang, "lang": lang, "topic": a["topic"],
                    "anchor_scope": "language_local"})
        rows.append(row)
        _log_call(calls, request_id=rid, kind="llm_perturb", doc_id=doc["doc_id"], op=op, status="accepted", resp=resp)
    return rows


# ------------------------------------------------------------------------------------------------
# Orchestration: build + outputs
# ------------------------------------------------------------------------------------------------


def _make_backend_from_config(cfg: dict[str, Any], data_dir: Path, repo_root: Path, overrides: dict[str, Any] | None = None):
    llm_cfg = cfg["llm"]
    ov = overrides or {}

    def pick(key: str, default: Any = None) -> Any:
        if key in ov and ov[key] is not None:
            return ov[key]
        return llm_cfg.get(key, default)

    backend_kind = str(ov.get("backend") or llm_cfg.get("backend") or "openai-batch")
    import argparse as _argparse
    ns = _argparse.Namespace(
        backend=backend_kind,
        model=ov.get("model") or llm_cfg.get("model") or "gpt-6-luna",
        reasoning_effort=ov.get("reasoning_effort") or llm_cfg.get("reasoning_effort") or "low",
        replay_file=ov.get("replay_file") or llm_cfg.get("replay_file"),
        replay_provider=ov.get("replay_provider") or llm_cfg.get("replay_provider") or "replay",
        replay_model=ov.get("replay_model") or llm_cfg.get("replay_model") or "replay",
        perturb_max_output_tokens=int(pick("perturb_max_output_tokens", 1024)),
        max_semantic_retries=int(pick("max_semantic_retries", 2)),
        batch_poll_interval=float(pick("batch_poll_interval", 10.0)),
        batch_timeout=float(pick("batch_timeout", 86400.0)),
        batch_resume=pick("batch_resume", None) if not isinstance(pick("batch_resume", None), list) else ",".join(pick("batch_resume", []) or []) or None,
    )
    return make_backend(ns, data_dir / "cache" / "llm", repo_root)


def _plan_public(plan: dict[str, Any]) -> dict[str, Any]:
    out = dict(plan)
    out.pop("aligned_sentences", None)
    return out


def build_anchored_dataset(config_path: str | Path, *, overrides: dict[str, Any] | None = None) -> Path:
    t_start = time.time()
    overrides = overrides or {}
    repo_root = REPO_ROOT
    load_env(repo_root)
    cfg = load_anchored_config(config_path)
    if overrides.get("fetch_missing"):
        cfg["acquisition"]["fetch_missing"] = True
    if overrides.get("num_anchors") is not None:
        cfg["anchors"]["count"] = int(overrides["num_anchors"])
    if overrides.get("titles"):
        cfg["anchors"]["mode"] = "titles"
        cfg["anchors"]["titles"] = [t.strip() for t in str(overrides["titles"]).split(",") if t.strip()]
    data_dir = Path(overrides.get("data_dir") or (REPO_ROOT / "data"))
    seed = int(overrides.get("seed") if overrides.get("seed") is not None else cfg.get("seed", 13))
    cfg["seed"] = seed
    anchor_lang = cfg["anchor_lang"]
    langs = cfg["languages"]
    name = cfg["name"]
    out_dir = (Path(overrides["out_dir"]) if overrides.get("out_dir") else
               (Path(cfg["output"]["out_dir"]) if (cfg.get("output") or {}).get("out_dir") else
                data_dir / "datasets" / name))

    print(f"[anchored] {name}: anchor_lang={anchor_lang} languages={langs} config={config_path}", flush=True)
    # -- 1. acquisition + anchor selection ----------------------------------------------------
    anchors, sel_info, paths = select_anchors(data_dir, cfg)
    if not anchors:
        raise SystemExit("No anchors selected. Check acquisition/languages/anchors settings in the config.")
    print(f"[anchors] {len(anchors)} selected: " + ", ".join(f"{a['anchor_id']} ({a['topic']}; langs={','.join(a['languages'])})" for a in anchors), flush=True)
    if sel_info.get("unfilled_topics"):
        print(f"[warn] unfilled topics/titles: {sel_info['unfilled_topics']}", flush=True)

    # -- 2. anchor plans + deterministic rows ------------------------------------------------
    anchored_ops = list(cfg["perturbation"].get("anchored_ops") or [])
    # only build plans for anchored ops that are actually enabled in deterministic_ops
    det_ops_enabled = set(_deterministic_ops(cfg))
    active_anchored_ops = [op for op in anchored_ops if op in det_ops_enabled]
    plans_by_anchor: dict[str, dict[str, dict[str, Any]]] = {}
    all_plans: list[dict[str, Any]] = []
    for a in anchors:
        plans = build_anchor_plans(a, active_anchored_ops, seed)
        plans_by_anchor[a["anchor_id"]] = {p["op"]: p for p in plans}
        all_plans.extend(plans)
    det_rows, plan_status = build_anchored_deterministic_rows(anchors, cfg, seed, plans_by_anchor)
    for p in all_plans:
        st = plan_status.get(p["anchor_id"], {}).get(p["plan_id"], {})
        for lang, s in st.items():
            p.setdefault("languages", {}).setdefault(lang, {})["status"] = s
    print(f"[plans] {len(all_plans)} anchored plans; deterministic rows={len(det_rows)}", flush=True)

    calls: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = list(det_rows)

    # -- 3. LLM stages (target languages only; never the anchor language) --------------------
    no_llm = bool(overrides.get("no_llm")) or bool(cfg["llm"].get("no_llm"))
    backend = None
    if no_llm:
        from .pipeline import _NoLLMBackend
        backend = _NoLLMBackend()
    else:
        backend = _make_backend_from_config(cfg, data_dir, repo_root, overrides)
    llm_cfg = cfg["llm"]
    ops_raw = overrides.get("llm_ops") if overrides.get("llm_ops") is not None else cfg["perturbation"].get("llm_ops")
    if isinstance(ops_raw, str):
        if ops_raw.strip().lower() in ("", "none", "off"):
            llm_ops: list[str] = []
        elif ops_raw.strip().lower() == "all":
            llm_ops = list(LLM_OPS.keys())
        else:
            llm_ops = [x.strip() for x in ops_raw.split(",") if x.strip()]
    else:
        llm_ops = list(ops_raw or [])
    bad = [o for o in llm_ops if o not in LLM_OPS]
    if bad:
        raise SystemExit(f"Unknown llm ops: {bad}")
    deterministic_ops = _deterministic_ops(cfg)
    print(f"[llm] backend={backend.name} model={backend.model}" + (f" source={getattr(backend, 'source', None)}" if backend.name == "replay" else ""), flush=True)
    if not no_llm:
        try:
            imp_rows = run_anchored_llm_improvements(
                backend, anchors, cfg,
                max_output_tokens=int(overrides.get("improve_max_output_tokens") or llm_cfg.get("improve_max_output_tokens") or 8000),
                calls=calls, failures=failures,
            )
            target_docs = sum(len(a["target_docs"]) for a in anchors)
            rows.extend(imp_rows)
            print(f"[llm] BETTER accepted {len(imp_rows)}/{target_docs} target-language docs (anchor language {anchor_lang!r} is never improved)", flush=True)
            pert_rows = run_anchored_llm_perturbations(
                backend, anchors, cfg, ops=llm_ops, seed=seed,
                max_output_tokens=int(overrides.get("perturb_max_output_tokens") or llm_cfg.get("perturb_max_output_tokens") or 1024),
                calls=calls, failures=failures,
            )
            rows.extend(pert_rows)
            print(f"[llm] WORSE LLM-perturbed accepted {len(pert_rows)} rows across {target_docs} target-language docs", flush=True)
        except LLMError as exc:
            print(f"\n[LLM ERROR] {type(exc).__name__}: {exc}", flush=True)
            if backend.name.startswith("openai"):
                print("Hint: check OPENAI_API_KEY in .env (an invalid key gives 401), use --backend replay for offline runs, or --batch-resume after a timeout.", flush=True)
            raise
    else:
        print("[llm] --no-llm set: skipping BETTER and LLM-perturbed tiers", flush=True)

    # -- 4. decorate + sort rows -------------------------------------------------------------
    for r in rows:
        r.setdefault("schema_version", SCHEMA_VERSION)
    doc_order: dict[str, int] = {}
    idx = 0
    for a in anchors:
        doc_order[a["en_doc"]["doc_id"]] = idx
        idx += 1
        for lang in langs:
            d = a["target_docs"].get(lang)
            if d is not None:
                doc_order[d["doc_id"]] = idx
                idx += 1

    def sort_key(r: dict[str, Any]) -> tuple[Any, ...]:
        return (doc_order.get(r.get("doc_id"), 9999), ANCHOR_KIND_ORDER.get(r.get("candidate_kind"), 99),
                str(r.get("perturbation") or r.get("op") or ""), str(r.get("record_id") or ""))

    rows.sort(key=sort_key)

    # -- 5. write outputs (staged, atomic) ---------------------------------------------------
    final_out_dir = out_dir
    final_out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{final_out_dir.name}.staging-", dir=str(final_out_dir.parent)))
    try:
        usage, manifest = _write_anchored_outputs(
            stage, final_out_dir, cfg=cfg, cfg_path=str(config_path), anchors=anchors, sel_info=sel_info,
            plans=all_plans, rows=rows, calls=calls, failures=failures, backend=backend, seed=seed,
            data_dir=data_dir, llm_ops=llm_ops, deterministic_ops=deterministic_ops, anchored_ops=anchored_ops,
            no_llm=no_llm, overrides=overrides, paths=paths, t_start=t_start,
        )
        from .reader import render_reader
        lp_label = f"{anchor_lang}2{'+'.join(langs)}"
        render_reader(lp_label, stage)
        _finalize_staging(stage, final_out_dir)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
    print(f"[done] {final_out_dir} | anchors={len(anchors)} rows={len(rows)} | backend={backend.name} | cost_usd={usage['summary']['cost_usd']} | elapsed={time.time() - t_start:.1f}s", flush=True)
    return final_out_dir


def _write_anchored_outputs(out_dir: Path, final_out_dir: Path, *, cfg: dict[str, Any], cfg_path: str,
                            anchors: list[dict[str, Any]], sel_info: dict[str, Any], plans: list[dict[str, Any]],
                            rows: list[dict[str, Any]], calls: list[dict[str, Any]], failures: list[dict[str, Any]],
                            backend: Any, seed: int, data_dir: Path, llm_ops: list[str], deterministic_ops: list[str],
                            anchored_ops: list[str], no_llm: bool, overrides: dict[str, Any], paths: dict[str, Path],
                            t_start: float) -> tuple[dict[str, Any], dict[str, Any]]:
    anchor_lang = cfg["anchor_lang"]
    langs = cfg["languages"]
    # documents.jsonl: anchor docs (English) + all target docs
    docs_out_list: list[dict[str, Any]] = []
    for a in anchors:
        d_en = dict(a["en_doc"])
        d_en["schema_version"] = SCHEMA_VERSION
        docs_out_list.append(d_en)
        for lang in langs:
            d = a["target_docs"].get(lang)
            if d is None:
                continue
            dd = dict(d)
            dd["schema_version"] = SCHEMA_VERSION
            docs_out_list.append(dd)
    with (out_dir / "documents.jsonl").open("w", encoding="utf-8") as fh:
        for d in docs_out_list:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    with (out_dir / "candidates.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    plans_public = [_plan_public(p) for p in plans]
    with (out_dir / "plans.jsonl").open("w", encoding="utf-8") as fh:
        for p in plans_public:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    anchors_public = [{
        "anchor_id": a["anchor_id"], "anchor_lang": a["anchor_lang"], "topic": a["topic"], "primary_topic": a["primary_topic"],
        "source_title": a["source_title"], "source_url": a["source_url"], "published_date": a["published_date"],
        "source_revision_ids": a["source_revision_ids"], "languages": a["languages"], "missing_languages": a["missing_languages"],
        "wiki": a.get("wiki"),
        "docs": {anchor_lang: {"doc_id": a["en_doc"]["doc_id"], "target_title": a["source_title"], "target_url": a["source_url"],
                               "source_words": a["en_doc"]["stats"]["source_words"], "target_words": a["en_doc"]["stats"]["target_words"],
                               "sections": a["en_doc"]["stats"]["n_source_sections"], "mt_engines": {}, "pe_edit_rate_mt_to_target": None},
                 **{lang: {"doc_id": d["doc_id"], "source_doc_id": d.get("source_doc_id"), "target_title": (d.get("meta") or {}).get("targetTitle"),
                           "target_url": (d.get("meta") or {}).get("targetURL"), "source_words": d["stats"].get("source_words"),
                           "target_words": d["stats"].get("target_words"), "sections": d["stats"].get("n_source_sections"),
                           "mt_engines": d["stats"].get("mt_engines"), "pe_edit_rate_mt_to_target": d["stats"].get("pe_edit_rate_mt_to_target")}
                    for lang, d in a["target_docs"].items()}},
    } for a in anchors]
    with (out_dir / "anchors.jsonl").open("w", encoding="utf-8") as fh:
        for a in anchors_public:
            fh.write(json.dumps(a, ensure_ascii=False) + "\n")

    # usage summary (same shape as pipeline)
    by_kind_u: dict[str, dict[str, Any]] = {}

    def _kd(kind: str) -> dict[str, Any]:
        return by_kind_u.setdefault(kind, {"requests": 0, "accepted": 0, "skipped": 0, "rejected": 0, "input_tokens": 0,
                                           "cached_input_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0,
                                           "reasoning_tokens": 0, "total_tokens": 0, "cost_usd": 0.0})

    unpriced_calls = 0
    for c in calls:
        kd = _kd(c.get("kind") or "?")
        kd["requests"] += 1
        st = c.get("status")
        if st == "accepted":
            kd["accepted"] += 1
        elif st == "skipped":
            kd["skipped"] += 1
        elif st == "rejected":
            kd["rejected"] += 1
        u = c.get("usage") or {}
        for key in ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens", "reasoning_tokens", "total_tokens"):
            kd[key] += int(u.get(key, 0) or 0)
        if c.get("cost_usd") is None and any(int(u.get(k, 0) or 0) for k in ("input_tokens", "output_tokens", "total_tokens")):
            unpriced_calls += 1
        kd["cost_usd"] = round(kd["cost_usd"] + float(c.get("cost_usd") or 0.0), 8)
    for f in failures:
        if f.get("request_id") is None:
            kd = _kd(f.get("kind") or "?")
            kd["requests"] += 1
            kd["skipped"] += 1
    summary_usage = {
        "requests": sum(v["requests"] for v in by_kind_u.values()),
        "accepted": sum(v["accepted"] for v in by_kind_u.values()),
        "skipped": sum(v["skipped"] for v in by_kind_u.values()),
        "rejected": sum(v["rejected"] for v in by_kind_u.values()),
        "cached_hits": sum(1 for c in calls if c.get("cached")),
        "input_tokens": sum(int((c.get("usage") or {}).get("input_tokens", 0) or 0) for c in calls),
        "cached_input_tokens": sum(int((c.get("usage") or {}).get("cached_input_tokens", 0) or 0) for c in calls),
        "cache_write_tokens": sum(int((c.get("usage") or {}).get("cache_write_tokens", 0) or 0) for c in calls),
        "output_tokens": sum(int((c.get("usage") or {}).get("output_tokens", 0) or 0) for c in calls),
        "reasoning_tokens": sum(int((c.get("usage") or {}).get("reasoning_tokens", 0) or 0) for c in calls),
        "total_tokens": sum(int((c.get("usage") or {}).get("total_tokens", 0) or 0) for c in calls),
        "cost_usd": round(sum(float(c.get("cost_usd") or 0.0) for c in calls), 8),
        "cost_complete": unpriced_calls == 0,
        "unpriced_calls": unpriced_calls,
        "batch_requests": sum(1 for c in calls if c.get("batch")),
        "by_kind": by_kind_u,
    }
    usage = {"summary": summary_usage, "calls": calls, "failures": failures}
    (out_dir / "usage.json").write_text(json.dumps(usage, ensure_ascii=False, indent=1), encoding="utf-8")
    with (out_dir / "failures.jsonl").open("w", encoding="utf-8") as fh:
        for f in failures:
            fh.write(json.dumps(f, ensure_ascii=False) + "\n")
    write_audit_sheet(out_dir, rows)

    # manifest
    batch_history = list(getattr(backend, "batch_history", None) or [])
    batch_ids = sorted({str(b.get("batch_id")) for b in batch_history if b.get("batch_id")})
    provider_labels = sorted({str(c.get("provider") or "") for c in calls if c.get("provider")})
    model_labels = sorted({str(c.get("model") or "") for c in calls if c.get("model")})
    replay_source = getattr(backend, "source", None) if backend.name == "replay" else None
    target_docs_for_stats = [d for a in anchors for d in a["target_docs"].values()]
    all_docs_seen = sum(sel_info.get("languages_indexed", {}).values()) or len(docs_out_list)
    funnel = {"docs_in_pilot": all_docs_seen,
              "docs_passing_filters": int(sel_info.get("docs_passing_filters", all_docs_seen)),
              "docs_reconstructed": all_docs_seen,
              "docs_selected": len(docs_out_list)}
    by_kind = dict(Counter(r.get("candidate_kind") for r in rows))
    by_status = dict(Counter((r.get("annotations") or {}).get("label_status", "?") for r in rows))
    by_topic = dict(Counter(r.get("topic") for r in rows))
    by_lang = dict(Counter(r.get("lang") for r in rows))
    by_anchor = dict(Counter(r.get("anchor_id") for r in rows))
    snapshot = sel_info.get("snapshot") or cfg["acquisition"].get("snapshot")
    llm_cfg = cfg["llm"]
    ov = overrides
    manifest: dict[str, Any] = {
        "name": cfg["name"], "dataset_type": "anchored",
        "pipeline_version": __version__, "schema_version": SCHEMA_VERSION,
        "created_utc": utc_now_iso(), "elapsed_sec": round(time.time() - t_start, 2),
        "lang_pair": f"{anchor_lang}2{'+'.join(langs)}", "anchor_lang": anchor_lang, "languages": langs,
        "seed": seed, "snapshot": snapshot,
        "config_path": cfg_path,
        "anchors_config": cfg["anchors"], "perturbation_config": cfg["perturbation"],
        "anchors": anchors_public,
        "anchor_plans": plans_public,
        "selection": sel_info,
        "topics_requested": (cfg["anchors"].get("topics") if cfg["anchors"].get("mode") == "topics" else cfg["anchors"].get("titles")) or [],
        "funnel": funnel,
        "selected_stats": compute_selected_stats(target_docs_for_stats) if target_docs_for_stats else {},
        "license": "CC BY-SA 4.0 (Wikipedia articles + Wikimedia Content Translation corpora; attribution via source/target URLs, titles and publishedDate)",
        "docs": [
            {"doc_id": d["doc_id"], "anchor_id": d.get("anchor_id"), "lang": d.get("lang"), "topic": d.get("topic"),
             "is_anchor": d.get("is_anchor"), "source_title": (d.get("meta") or {}).get("sourceTitle"),
             "target_title": (d.get("meta") or {}).get("targetTitle"), "source_url": (d.get("meta") or {}).get("sourceURL"),
             "target_url": (d.get("meta") or {}).get("targetURL"), "source_words": (d.get("stats") or {}).get("source_words"),
             "target_words": (d.get("stats") or {}).get("target_words"), "sections": (d.get("stats") or {}).get("n_source_sections"),
             "mt_engines": (d.get("stats") or {}).get("mt_engines")} for d in docs_out_list
        ],
        "config": {
            "backend": backend.name, "model": backend.model,
            "reasoning_effort": (ov.get("reasoning_effort") or llm_cfg.get("reasoning_effort")) if backend.name.startswith("openai") else None,
            "llm_ops": llm_ops, "no_llm": bool(no_llm),
            "deterministic_ops": deterministic_ops, "anchored_ops": anchored_ops,
            "doc_stress_ops": _doc_stress_ops(cfg),
            "improve_target_langs": bool(llm_cfg.get("improve_target_langs", True)), "improve_anchor_lang": False,
            "anchor_lang": anchor_lang, "languages": langs, "anchors_mode": cfg["anchors"].get("mode"),
            "num_anchors": len(anchors), "seed": seed, "data_dir": str(data_dir), "out_dir": str(final_out_dir),
            "docs_sources": {lang: str(p) for lang, p in paths.items()},
            "replay_file": str(ov.get("replay_file") or llm_cfg.get("replay_file")) if (ov.get("replay_file") or llm_cfg.get("replay_file")) else None,
            "replay_provider": ov.get("replay_provider") or llm_cfg.get("replay_provider"),
            "replay_model": ov.get("replay_model") or llm_cfg.get("replay_model"),
            "improve_max_output_tokens": int(ov.get("improve_max_output_tokens") or llm_cfg.get("improve_max_output_tokens") or 8000),
            "perturb_max_output_tokens": int(ov.get("perturb_max_output_tokens") or llm_cfg.get("perturb_max_output_tokens") or 1024),
            "max_semantic_retries": int(ov.get("max_semantic_retries") if ov.get("max_semantic_retries") is not None else llm_cfg.get("max_semantic_retries") or 2),
            "batch_poll_interval": (ov.get("batch_poll_interval") if ov.get("batch_poll_interval") is not None else llm_cfg.get("batch_poll_interval")) if backend.name == "openai-batch" else None,
            "batch_timeout": (ov.get("batch_timeout") if ov.get("batch_timeout") is not None else llm_cfg.get("batch_timeout")) if backend.name == "openai-batch" else None,
        },
        "prompt_versions": {"improve": IMPROVE_PROMPT_VERSION, "perturb": PERTURB_PROMPT_VERSION},
        "llm": {
            "backend": backend.name, "model": backend.model,
            "provider": provider_labels[0] if len(provider_labels) == 1 else (provider_labels or None),
            "models_in_rows": model_labels, "replay_source": replay_source, "price_table_date": PRICE_TABLE_DATE,
            "requests": summary_usage["requests"], "accepted": summary_usage["accepted"], "skipped": summary_usage["skipped"],
            "rejected": summary_usage["rejected"], "cached_hits": summary_usage["cached_hits"],
            "input_tokens": summary_usage["input_tokens"], "cached_input_tokens": summary_usage["cached_input_tokens"],
            "cache_write_tokens": summary_usage["cache_write_tokens"], "output_tokens": summary_usage["output_tokens"],
            "reasoning_tokens": summary_usage["reasoning_tokens"], "cost_usd": summary_usage["cost_usd"],
            "cost_complete": summary_usage["cost_complete"], "unpriced_calls": summary_usage["unpriced_calls"],
            "batch": backend.name == "openai-batch" or bool(batch_ids), "batch_ids": batch_ids, "batches": batch_history,
            "batch_requests": summary_usage["batch_requests"],
            "resumed_batch_ids": sorted({str(b) for b in (getattr(backend, "_resumed_ids", None) or [])}),
            "cost_basis": "batch (50% off standard rates; cache writes 1.25x input)" if backend.name == "openai-batch" else "standard (cache writes 1.25x input)",
        },
        "counts": {"total_candidates": len(rows), "by_kind": by_kind, "by_label_status": by_status, "by_topic": by_topic,
                   "by_lang": by_lang, "by_anchor": by_anchor},
    }
    manifest["reproduce_args"] = _anchored_reproduce_args(cfg, cfg_path, overrides, backend_kind=manifest["config"]["backend"], replay=False)
    manifest["reproduce_args_replay"] = _anchored_reproduce_args(cfg, cfg_path, overrides, backend_kind="replay", replay=True)
    files_info = {}
    for fname in ("documents.jsonl", "candidates.jsonl", "plans.jsonl"):
        p = out_dir / fname
        files_info[fname] = {"rows": sum(1 for _ in p.open(encoding="utf-8")), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
    manifest["files"] = files_info
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "LICENSE-DATA.md").write_text(
        "# Data license and attribution\n\n"
        "The documents and derived candidates in this anchored dataset are derived from Wikipedia articles and the Wikimedia "
        "Content Translation (CX) corpora, licensed under **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)** "
        "(https://creativecommons.org/licenses/by-sa/4.0/).\n\n"
        "Attribution: Wikipedia contributors; source/target article URLs, titles and revision IDs are recorded in `anchors.jsonl`, "
        "`documents.jsonl` and `manifest.json` for every anchor and translation. Changes: translations were machine-translated/post-edited "
        "via Wikipedia Content Translation, then synthetically perturbed (anchored plans mirrored from the English anchor / language-local "
        "ops), improved (LLM) and/or stress-tested by this pipeline. The English anchor text is the clean Wikipedia source article.\n\n"
        "Any redistribution of the text (including `reader.html`) must preserve attribution and the CC BY-SA 4.0 license.\n",
        encoding="utf-8",
    )
    _write_anchored_report(out_dir, manifest, anchors, anchors_public, plans_public, rows, usage, failures)
    return usage, manifest


def _anchored_reproduce_args(cfg: dict[str, Any], cfg_path: str, overrides: dict[str, Any], *, backend_kind: str,
                             replay: bool) -> str:
    parts = [f'--config "{cfg_path}"']
    if overrides.get("out_dir"):
        parts.append(f'--out-dir "{overrides["out_dir"]}"')
    if overrides.get("data_dir"):
        parts.append(f'--data-dir "{overrides["data_dir"]}"')
    if overrides.get("no_llm"):
        parts.append("--no-llm")
    if overrides.get("seed") is not None and int(overrides["seed"]) != int(cfg.get("seed", 13)):
        parts.append(f"--seed {overrides['seed']}")
    if overrides.get("num_anchors") is not None:
        parts.append(f"--num-anchors {overrides['num_anchors']}")
    if overrides.get("titles"):
        parts.append(f'--titles "{overrides["titles"]}"')
    if overrides.get("fetch_missing"):
        parts.append("--fetch-missing")
    if replay:
        rf = overrides.get("replay_file") or cfg["llm"].get("replay_file")
        if rf:
            parts.append(f'--backend replay --replay-file "{rf}" --replay-provider {overrides.get("replay_provider") or cfg["llm"].get("replay_provider") or "replay"} '
                         f'--replay-model {overrides.get("replay_model") or cfg["llm"].get("replay_model") or "replay"}')
        else:
            parts.append("--backend replay --replay-file <fixture.jsonl>")
    else:
        b = backend_kind or "openai-batch"
        model = overrides.get("model") or cfg["llm"].get("model") or "gpt-6-luna"
        effort = overrides.get("reasoning_effort") or cfg["llm"].get("reasoning_effort") or "low"
        parts.append(f"--backend {b} --model {model} --reasoning-effort {effort}")
    if overrides.get("llm_ops") is not None:
        v = overrides["llm_ops"]
        parts.append(f'--llm-ops "{v if isinstance(v, str) else ",".join(v)}"')
    return " ".join(parts)


def _write_anchored_report(out_dir: Path, manifest: dict[str, Any], anchors: list[dict[str, Any]],
                           anchors_public: list[dict[str, Any]], plans: list[dict[str, Any]],
                           rows: list[dict[str, Any]], usage: dict[str, Any], failures: list[dict[str, Any]]) -> None:
    from .pipeline import _md_table

    llm = manifest["llm"]
    lines: list[str] = []
    lines.append(f"# Anchored dataset report — {manifest['name']} ({manifest['lang_pair']})")
    lines.append("")
    lines.append(f"- Created: {manifest['created_utc']} · pipeline v{manifest['pipeline_version']} · schema v{manifest['schema_version']} · seed {manifest['seed']}")
    lines.append(f"- **Anchor language:** `{manifest['anchor_lang']}` (clean English source article + perturbed English + English doc stress; **no improvement tier for the anchor language**)")
    lines.append(f"- **Target languages:** {', '.join(f'`{lg}`' for lg in manifest['languages'])} (per target-language document: DEFAULT human PE, raw MT when the CX document includes it, BETTER improve against the English source, deterministic anchored/local perturbations, LLM perturbations, doc stress)")
    lines.append(f"- **Anchors:** {len(anchors)} · **documents (incl. English anchors):** {manifest['funnel']['docs_selected']} · **candidate rows:** {len(rows)}")
    lines.append("- Labels: deterministic/anchor perturbations + doc-level stress = gold by construction; BETTER = claimed minimal-edit improvement (pending audit); LLM-perturbed = pending audit; raw MT = unlabeled; English anchor = clean reference (`anchor_reference`). **No MQM judge/annotation pass was run.**")
    lines.append(f"- License: {manifest['license']} — see `LICENSE-DATA.md` and per-record URLs.")
    lines.append("")
    provider_label = llm.get("provider")
    if isinstance(provider_label, list):
        provider_label = ", ".join(str(x) for x in provider_label) or "n/a (no LLM calls)"
    lines.append("## LLM backend (read this first)")
    lines.append("")
    lines.append(f"- Backend: **{manifest['config']['backend']}** · model label: **{llm.get('model')}** · provider label: **{provider_label}**")
    if manifest["config"]["backend"] in ("openai", "openai-batch"):
        pl = (f"- Model price table: {llm.get('price_table_date')} (`gpt-6-luna`: $0.10 in / $0.50 out / $1M, cached input $0.01; cache writes 1.25x input; reasoning tokens billed as output).")
        if manifest["config"]["backend"] == "openai-batch" or llm.get("batch"):
            pl += " **Batch API: 50% off — $0.05 in / $0.25 out / $1M, cached input $0.005; `cost_usd` is computed at batch rates.**"
        lines.append(pl)
    elif llm.get("replay_source"):
        lines.append(f"- Replay source: `{llm.get('replay_source')}` — recorded/offline responses, not live API calls (cost $0).")
    else:
        lines.append("- No LLM backend used (`--no-llm`): deterministic + anchor rows only.")
    lines.append(f"- Prompt/schema versions: improve `{manifest['prompt_versions']['improve']}`, perturb `{manifest['prompt_versions']['perturb']}`")
    lines.append(f"- Requests logged: {usage['summary'].get('requests', 0)} · cached hits: {usage['summary'].get('cached_hits', 0)} · input tokens: {usage['summary'].get('input_tokens', 0)} (cached {usage['summary'].get('cached_input_tokens', 0)}, cache-write {usage['summary'].get('cache_write_tokens', 0)}) · output tokens: {usage['summary'].get('output_tokens', 0)} (reasoning {usage['summary'].get('reasoning_tokens', 0)}) · cost USD: {usage['summary'].get('cost_usd', 0.0)}")
    if llm.get("batch") or llm.get("batch_ids"):
        bids = llm.get("batch_ids") or []
        lines.append(f"- Batch API jobs: {len(bids)} ({', '.join(f'`{b}`' for b in bids[:10])}) · {llm.get('batch_requests', 0)} requests at batch rates.")
    lines.append("")
    lines.append("## Anchors")
    lines.append("")
    arows = []
    for a in anchors_public:
        arows.append([a["anchor_id"], a.get("topic"), a["source_title"], ", ".join(a.get("languages") or []),
                      ", ".join(a.get("missing_languages") or []) or "—", len(a.get("languages") or [])])
    lines.append(_md_table(["anchor_id", "topic", "source title", "target languages", "missing", "n_langs"], arows))
    lines.append("")
    lines.append("## Documents per anchor / language")
    lines.append("")
    drows = []
    for a in anchors_public:
        for lang, d in a["docs"].items():
            drows.append([a["anchor_id"], lang, d["doc_id"], d.get("target_title"), d.get("source_words"), d.get("target_words"), d.get("sections"), d.get("mt_engines")])
    lines.append(_md_table(["anchor_id", "lang", "doc_id", "target title", "src words", "tgt words", "sections", "MT engines"], drows))
    lines.append("")
    lines.append("## Candidate counts")
    lines.append("")
    by_kind = Counter(r.get("candidate_kind") for r in rows)
    by_status = Counter((r.get("annotations") or {}).get("label_status", "?") for r in rows)
    by_lang = Counter(r.get("lang") for r in rows)
    lines.append(_md_table(["candidate_kind", "rows"], [[k, v] for k, v in sorted(by_kind.items(), key=lambda kv: ANCHOR_KIND_ORDER.get(kv[0], 99))]))
    lines.append("")
    lines.append(_md_table(["label_status", "rows"], [[k, v] for k, v in sorted(by_status.items())]))
    lines.append("")
    lines.append(_md_table(["lang", "rows"], [[k, v] for k, v in sorted(by_lang.items())]))
    lines.append("")
    lines.append("## Anchor plans (English-derived loci mirrored across languages)")
    lines.append("")
    if plans:
        prow = []
        for p in plans:
            langs_st = p.get("languages") or {}
            if isinstance(langs_st, dict):
                st = ", ".join(f"{lg}:{v.get('status', 'planned') if isinstance(v, dict) else v}" for lg, v in langs_st.items())
            else:
                st = str(langs_st)
            prow.append([p.get("plan_id"), p.get("op"), (p.get("token") or "")[:40], (p.get("new_token") or p.get("fragment") or "")[:40], st])
        lines.append(_md_table(["plan_id", "op", "anchor token", "replacement / fragment", "per-language status"], prow))
    else:
        lines.append("_No anchored plans were produced (no locuses alignable across languages). Language-local deterministic ops were used._")
    lines.append("")
    lines.append("## Perturbation yield")
    lines.append("")
    det_rows = [r for r in rows if r.get("candidate_kind") in ("perturbed", "anchor_perturbed")]
    llm_rows = [r for r in rows if r.get("candidate_kind") == "llm_perturbed"]
    det_counts = Counter(r.get("perturbation") for r in det_rows)
    anchored_counts = Counter(r.get("perturbation") for r in det_rows if r.get("anchor_scope") == "anchored")
    llm_counts = Counter(r.get("op") for r in llm_rows)
    op_rows = []
    target_docs_n = sum(len(a["target_docs"]) for a in anchors)
    all_docs_n = len(anchors) + target_docs_n
    for k, spec in PERTURBATIONS.items():
        n_all = det_counts.get(k, 0)
        n_anc = anchored_counts.get(k, 0)
        op_rows.append([f"`{k}`", "deterministic / anchored", spec.get("mqm"), spec.get("severity"), n_all,
                        f"{n_anc} anchored-plan rows; {n_all - n_anc} language-local (of {all_docs_n} docs)"])
    for k, spec in LLM_OPS.items():
        if k not in manifest["config"].get("llm_ops", []):
            continue
        acc = llm_counts.get(k, 0)
        skipped = sum(1 for f in failures if f.get("kind") == "llm_perturb" and f.get("op") == k and f.get("status") in ("skipped", "skipped_no_sentence"))
        rej = sum(1 for f in failures if f.get("kind") == "llm_perturb" and f.get("op") == k and f.get("status") == "rejected")
        op_rows.append([f"`llm_{k}`", "LLM perturber (pending audit)", f"{spec['category']}/{spec['subcategory']}", spec["severity"], acc,
                        f"{acc}/{target_docs_n} target docs; skipped {skipped}, rejected {rej}"])
    from .doc_stress import DOC_STRESS_OPS
    for k in DOC_STRESS_OPS:
        n = sum(1 for r in rows if r.get("candidate_kind") in ("doc_stress", "anchor_doc_stress") and r.get("perturbation") == k)
        op_rows.append([f"`{k}`", "doc-level stress", "varies", "varies", n, f"{n}/{all_docs_n} docs"])
    lines.append(_md_table(["op", "kind", "MQM type", "severity", "rows", "notes"], op_rows))
    lines.append("")
    lines.append("## Usage (per kind)")
    lines.append("")
    lines.append(_md_table(["kind", "requests", "accepted", "skipped", "rejected", "input tokens", "output tokens", "cost USD"], [
        [k, v.get("requests", 0), v.get("accepted", 0), v.get("skipped", 0), v.get("rejected", 0), v.get("input_tokens", 0), v.get("output_tokens", 0), v.get("cost_usd", 0.0)]
        for k, v in usage["summary"].get("by_kind", {}).items()
    ]))
    lines.append("")
    if failures:
        lines.append("## Failures / skips (first 20)")
        lines.append("")
        lines.append(_md_table(["kind", "doc_id", "op", "status", "detail"], [
            [f.get("kind"), f.get("doc_id"), f.get("op"), f.get("status"), str(f.get("error") or f.get("reason") or f.get("problems") or "")[:140]]
            for f in failures[:20]
        ]))
        lines.append("")
    lines.append("## Label trust levels")
    lines.append("")
    lines.append(_md_table(["label_status", "meaning"], [
        ["anchor_reference", "clean English anchor article (source-language reference, not a translation; no BETTER tier)"],
        ["gold_by_construction", "deterministic / anchored perturbations + doc-level stress: error type/severity/span/score fixed by construction"],
        ["clean_seed_assumed", "DEFAULT human post-edited CX translation; treated as clean seed (not guaranteed MQM-clean in reality)"],
        ["agent_claimed_improvement", "BETTER minimal edits with rationales (target languages only); pending independent audit"],
        ["llm_generated_pending_audit", "LLM perturber edits: span exact by diff, requested error type pending audit"],
        ["unlabeled_proxy_only", "raw CX machine translation; no MQM label this iteration"],
    ]))
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```powershell")
    lines.append("uv sync --locked")
    lines.append("uv run pytest -q")
    lines.append(f"uv run synth-mqm build-anchored {manifest.get('reproduce_args', '')}")
    lines.append(f"uv run synth-mqm build-anchored {manifest.get('reproduce_args_replay', '')}")
    lines.append(f"uv run python scripts\\validate_dataset.py \"{manifest['config']['out_dir']}\"")
    lines.append("```")
    lines.append("")
    lines.append("See `plans.jsonl`/`manifest.json` for anchor plans, `audit_sheet.csv` for pending-audit items (BETTER + LLM-perturbed rows), `anchors.jsonl` for anchor metadata and `manifest.json` for hashes/config/usage.")
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
