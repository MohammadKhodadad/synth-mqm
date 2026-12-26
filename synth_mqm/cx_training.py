"""Offline selection of revision- and section-aligned published Wikimedia CX records."""

from __future__ import annotations

import hashlib
import heapq
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from . import base_corpus as base
from . import cx
from .perturb import word_count

SOURCE = "wikimedia_cx"
ALIGNMENT = "en_revision_ordered_sections_nfc_whitespace_v1"
MIN_LONG_WORDS = 100
_POSITIVE_ID = re.compile(r"[1-9][0-9]{0,19}")
_CONTROL_TEXT = re.compile(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff]")


def _normalized(text: str) -> str:
    clean = " ".join(unicodedata.normalize("NFC", text).split())
    if _CONTROL_TEXT.search(clean):
        raise ValueError("invalid control or surrogate character in CX text")
    return clean


def _title_key(title: str) -> str:
    return _normalized(title.replace("_", " "))


def _id(value: Any) -> int:
    if type(value) not in (int, str) or not _POSITIVE_ID.fullmatch(str(value)):
        raise ValueError("invalid Wikimedia ID")
    return int(value)


def _article(title: Any, url: Any, lang: str) -> tuple[str, str]:
    if not isinstance(title, str) or not cx.title_in_main_namespace(_title_key(title), lang):
        raise ValueError("invalid Wikimedia article title")
    if not isinstance(url, str) or _CONTROL_TEXT.search(url + title):
        raise ValueError("invalid Wikimedia article URL")
    u = urlsplit(url)
    if (u.scheme != "https" or u.netloc != f"{lang}.wikipedia.org" or u.query or u.fragment
            or not u.path.startswith("/wiki/") or _title_key(unquote(u.path[6:], errors="strict")) != _title_key(title)):
        raise ValueError("Wikimedia article URL does not match language/title")
    return _title_key(title), url


def _publication(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("missing CX publication date")
    fmt = "%Y%m%d%H%M%S" if re.fullmatch(r"[0-9]{14}", value) else "%Y-%m-%dT%H:%M:%SZ"
    parsed = datetime.strptime(value, fmt)
    if parsed.strftime(fmt) != value:
        raise ValueError("invalid CX publication date")
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")


def _metadata(meta: Any, lang: str) -> dict[str, Any]:
    if not isinstance(meta, dict):
        raise ValueError("missing CX publication metadata")
    en_title, en_url = _article(meta.get("sourceTitle"), meta.get("sourceURL"), "en")
    title, url = _article(meta.get("targetTitle"), meta.get("targetURL"), lang)
    return {
        "translationId": str(_id(meta.get("translationId"))),
        "sourceTitle": en_title, "sourceRevisionId": _id(meta.get("sourceRevisionId")), "sourceURL": en_url,
        "targetTitle": title, "targetRevisionId": _id(meta.get("targetRevisionId")), "targetURL": url,
        "publishedDate": _publication(meta.get("publishedDate")),
    }


def _parse_record(doc: dict[str, Any], lang: str) -> tuple[dict[str, Any], tuple[str, ...], tuple[str, ...], list[str]]:
    if doc.get("main_namespace") is not True or doc.get("source_lang") != "en" or doc.get("target_lang") != lang:
        raise ValueError("wrong CX language pair or namespace")
    meta = _metadata(doc.get("meta"), lang)
    if str(_id(doc.get("doc_id"))) != meta["translationId"]:
        raise ValueError("CX doc_id does not match translationId")
    sections = doc.get("sections")
    if not isinstance(sections, list) or not sections:
        raise ValueError("missing CX section pairs")
    by_seq: dict[int, tuple[str, str, str]] = {}
    ids: set[str] = set()
    for section in sections:
        if not isinstance(section, dict):
            raise ValueError("invalid CX section")
        seq, sid = section.get("seq"), section.get("section_id")
        src, tgt = section.get("source"), section.get("target")
        if (type(seq) is not int or seq in by_seq or not isinstance(sid, str) or not sid.strip()
                or sid in ids or not isinstance(src, str) or not isinstance(tgt, str)):
            raise ValueError("invalid or duplicate CX section identifiers or text")
        by_seq[seq] = (sid, _normalized(src), _normalized(tgt))
        ids.add(sid)
    if sorted(by_seq) != list(range(len(sections))):
        raise ValueError("invalid CX section sequence")
    pairs = []
    for i in range(len(sections)):
        sid, src, tgt = by_seq[i]
        src_meaningful, tgt_meaningful = any(c.isalnum() for c in src), any(c.isalnum() for c in tgt)
        if src_meaningful != tgt_meaningful:
            raise ValueError("one-sided meaningful CX section")
        if src_meaningful:
            pairs.append((sid, src, tgt))
    if not pairs:
        raise ValueError("no meaningful CX section pairs")
    return meta, tuple(p[1] for p in pairs), tuple(p[2] for p in pairs), [p[0] for p in pairs]


def _sha(data: Any) -> str:
    return hashlib.sha256(base._canonical_json(data).encode("utf-8")).hexdigest()


def valid_input_hashes(inputs: Any, languages: list[str]) -> bool:
    if not isinstance(inputs, dict) or inputs.keys() != set(languages) - {"en"}:
        return False
    allowed = {"records", "usable", "invalid", "too_few_sections", "copied_source", "length_filtered"}
    for info in inputs.values():
        if info == {"status": "absent"}:
            continue
        if (not isinstance(info, dict) or info.get("status") != "staged" or not isinstance(info.get("sha256"), str)
                or not re.fullmatch(r"[a-f0-9]{64}", info["sha256"])):
            return False
        counts = {k: v for k, v in info.items() if k not in {"status", "sha256"}}
        if (not {"records", "usable"} <= counts.keys() <= allowed
                or any(type(n) is not int or n < 0 for n in counts.values())
                or counts["records"] != sum(v for k, v in counts.items() if k != "records")):
            return False
    return True


def _copied_source(source: list[str] | tuple[str, ...], target: list[str] | tuple[str, ...]) -> bool:
    def fingerprint(parts: list[str] | tuple[str, ...]) -> Counter[str]:
        return Counter("".join(c for c in part.casefold() if c.isalnum()) for part in parts)

    return fingerprint(source) == fingerprint(target)


def coverage_stats(docs: list[dict[str, Any]], languages: list[str]) -> dict[str, Any]:
    by_anchor = Counter(d["anchor_id"] for d in docs if d["lang"] != "en")
    histogram = Counter(by_anchor.values())
    return {
        "target_languages_per_anchor": {str(n): histogram[n] for n in sorted(histogram)},
        "by_language": base.compute_language_stats(docs, languages),
    }


def page_claims(anchors: list[dict[str, Any]], docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pages = {
        a["anchor_id"]: {k: a[k] for k in ("anchor_id", "source_title", "topic", "missing_languages")}
        | {"languages": {}} for a in anchors
    }
    for d in docs:
        pages[d["anchor_id"]]["languages"][d["lang"]] = {
            k: d[k] for k in ("doc_id", "title", "url", "revision_id", "timestamp", "retrieved_at", "pageid")
        } | {k: d["stats"][k] for k in ("words", "chars")}
    return list(pages.values())


def select(cfg: dict[str, Any], paths: dict[str, Path]) -> dict[str, Any]:
    """Build the expected base rows directly from hashed input bytes, never from a cached extract."""
    acq = cfg["acquisition"]
    inventory = acq["selection_mode"] == "inventory"
    plan, _ = base.build_candidate_plan(cfg)
    title_keys = {_title_key(candidate["title"]) for candidate in plan}
    langs = cfg["languages"]
    targets = [lg for lg in langs if lg != "en"]
    # Index hashes/offsets, not the whole inventory text. Re-read and compare selected sections exactly.
    by_key: dict[tuple[int, str], dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    inputs = {}
    for lang in targets:
        if acq["cx_jsonl"][lang] is None:
            inputs[lang] = {"status": "absent"}
            continue
        path = paths[lang]
        sha = hashlib.sha256()
        seen: set[str] = set()
        duplicated: set[str] = set()
        counts: Counter[str] = Counter()
        try:
            if not path.is_file():
                raise ValueError(f"cannot read local CX JSONL for {lang}: {path} is not a file")
            with path.open("rb") as stream:
                offset = 0
                for line in stream:
                    start = offset
                    offset += len(line)
                    sha.update(line)
                    if not line.strip():
                        continue
                    counts["records"] += 1
                    try:
                        doc = json.loads(line.decode("utf-8"), object_pairs_hook=base._no_duplicate_json_keys)
                        if not isinstance(doc, dict):
                            raise ValueError("expected a CX document object")
                        tid = str(_id(doc.get("doc_id")))
                        if tid in seen:
                            duplicated.add(tid)
                        seen.add(tid)
                        meta, source, target, _ = _parse_record(doc, lang)
                    except ValueError:
                        counts["invalid"] += 1
                        continue
                    if len(source) < acq["min_sections"]:
                        counts["too_few_sections"] += 1
                        continue
                    texts = ["\n\n".join(parts) for parts in (source, target)]
                    if not all(acq["min_words"] <= word_count(text) <= acq["max_words"] for text in texts):
                        counts["length_filtered"] += 1
                        continue
                    if _copied_source(source, target):
                        counts["copied_source"] += 1
                        continue
                    key = (meta["sourceRevisionId"], _sha(source))
                    counts["usable"] += 1
                    by_key[key].setdefault(lang, []).append({
                        **meta, "offset": start, "line_sha256": hashlib.sha256(line).digest(),
                    })
        except OSError as exc:
            raise ValueError(f"cannot read local CX JSONL for {lang}: {path}: {exc}") from exc
        if duplicated:
            raise ValueError(f"duplicate CX doc_id in {lang} input ({len(duplicated)} distinct duplicates): {path}")
        inputs[lang] = {"status": "staged", "sha256": sha.hexdigest(), "records": 0, "usable": 0,
                        **dict(sorted(counts.items()))}

    eligible: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for key, pairs in by_key.items():
        for title in {p["sourceTitle"] for options in pairs.values() for p in options}:
            if not inventory and title not in title_keys:
                continue
            eligible[title].append(key)

    anchors: list[dict[str, Any]] = []
    docs: list[dict[str, Any]] = []
    quotas = base.topic_quotas(cfg)
    if inventory:
        topic = next(iter(quotas))
        plan = [{"title": title, "topic": topic} for title in sorted(eligible)]
    accepted: Counter[str] = Counter()
    used_titles: dict[str, set[str]] = {lg: set() for lg in langs}
    used_revisions: dict[str, set[int]] = {lg: set() for lg in langs}
    used_ids: set[str] = set()
    used_source_texts: set[str] = set()
    selected_titles: set[str] = set()
    minimum = acq["min_target_languages"]
    capacity = Counter(max(len(by_key[key]) for key in keys) for keys in eligible.values())
    heap = [
        (-len(by_key[(revision, source_hash)]), i, -revision, source_hash)
        for i, candidate in enumerate(plan)
        for revision, source_hash in eligible.get(_title_key(candidate["title"]), ())
        if len(by_key[(revision, source_hash)]) >= minimum
    ]
    heapq.heapify(heap)
    # A candidate's available language count only decreases; refresh its upper bound on pop.
    while heap and len(anchors) < cfg["target_anchors"]:
        priority, i, neg_revision, source_hash = heapq.heappop(heap)
        revision = -neg_revision
        candidate = plan[i]
        topic, title = candidate["topic"], candidate["title"]
        if accepted[topic] >= quotas[topic]:
            continue
        title_key = _title_key(title)
        if revision in used_revisions["en"] or title_key in used_titles["en"] or source_hash in used_source_texts:
            continue
        selected = {}
        for lang, options in by_key[(revision, source_hash)].items():
            selectable = [
                p for p in options if p["targetTitle"] not in used_titles[lang]
                and p["targetRevisionId"] not in used_revisions[lang]
            ]
            if selectable:
                selected[lang] = min(selectable, key=lambda p: (
                    p["sourceTitle"] != title_key, int(p["translationId"]),
                ))
        if len(selected) < minimum:
            continue
        representative_lang = next((lg for lg in targets if lg in selected
                                    and selected[lg]["sourceTitle"] == title_key), None)
        if representative_lang is None:
            continue
        if len(selected) < -priority:
            heapq.heappush(heap, (-len(selected), i, neg_revision, source_hash))
            continue

        verified = {}
        reference = None
        for lang, info in selected.items():
            try:
                with paths[lang].open("rb") as stream:
                    stream.seek(info["offset"])
                    line = stream.readline()
            except OSError as exc:
                raise ValueError(f"cannot reread selected local CX input for {lang}: {paths[lang]}: {exc}") from exc
            if hashlib.sha256(line).digest() != info["line_sha256"]:
                raise ValueError(f"local CX input for {lang} changed during selection: {paths[lang]}")
            meta, source, target, section_ids = _parse_record(json.loads(line), lang)
            if reference is not None and source != reference:
                raise ValueError("CX source digest collision: selected English sections differ")
            reference = source
            verified[lang] = {
                **meta, "section_ids": section_ids, "source_sections_sha256": source_hash,
                "target_sections_sha256": _sha(target), "text": "\n\n".join(target),
            }
        accepted[topic] += 1
        selected_titles.add(title_key)
        used_source_texts.add(source_hash)
        aid = base._assign_anchor_id(title, used_ids)
        index = len(anchors) + 1
        representative = verified[representative_lang]
        present = [lg for lg in langs if lg == "en" or lg in verified]
        words, chars, ids = {}, {}, []
        assert reference is not None
        en_text = "\n\n".join(reference)
        for lang_index, lang in enumerate(langs, start=1):
            if lang not in present:
                continue
            en = lang == "en"
            evidence = representative if en else verified[lang]
            prefix = "source" if en else "target"
            text = en_text if en else evidence["text"]
            doc_title = evidence[f"{prefix}Title"]
            used_titles[lang].add(doc_title)
            used_revisions[lang].add(evidence[f"{prefix}RevisionId"])
            words[lang], chars[lang] = word_count(text), len(text)
            did = f"{aid}:{lang}"
            ids.append(did)
            docs.append({
                "doc_id": did, "anchor_id": aid, "anchor_index": index, "doc_index": len(docs) + 1,
                "lang": lang, "lang_index": lang_index, "source_title": title, "en_title_resolved": title_key,
                "topic": topic, "title": doc_title, "url": evidence[f"{prefix}URL"],
                "revision_id": evidence[f"{prefix}RevisionId"], "timestamp": evidence["publishedDate"],
                "retrieved_at": None, "pageid": None, "text": text,
                "stats": {"words": words[lang], "chars": chars[lang]},
                "is_anchor_lang": en, "license": base.LICENSE_NAME,
                "cx": {"target_lang": representative_lang if en else lang,
                       **{k: v for k, v in evidence.items() if k != "text"}},
            })
        anchors.append({
            "anchor_id": aid, "anchor_index": index, "anchor_lang": "en", "source_title": title,
            "en_title_resolved": title_key, "topic": topic, "languages": present,
            "missing_languages": [lg for lg in langs if lg not in present],
            "doc_ids": ids, "en_url": representative["sourceURL"], "en_revision_id": revision,
            "en_timestamp": representative["publishedDate"], "total_words": sum(words.values()),
            "total_chars": sum(chars.values()), "words_by_lang": words, "chars_by_lang": chars,
            "license": base.LICENSE_NAME,
        })

    remaining = {topic: q - accepted[topic] for topic, q in quotas.items()}
    rejected = []
    if not inventory:
        for candidate in plan:
            topic, title = candidate["topic"], candidate["title"]
            title_key = _title_key(title)
            if not remaining[topic] or title_key in selected_titles:
                continue
            best = max((len(by_key[key]) for key in eligible.get(title_key, ())), default=0)
            reason = "insufficient_verified_target_languages" if best < minimum else "conflicting_cx_identity"
            rejected.append({"title": title, "topic": topic, "reasons": {"en": reason}})
    selection = {
        "pool_hash": _sha({"alignment": ALIGNMENT, "policy": base.compute_pool_hash(cfg, plan),
                           "acquisition": acq, "inputs": inputs}),
        "topic_quotas": quotas, "accepted_by_topic": {topic: accepted[topic] for topic in quotas},
        "remaining_needed_by_topic": remaining,
        "unfilled_topics": [topic for topic, n in remaining.items() if n],
        "selected_anchors": [a["anchor_id"] for a in anchors], "candidates_attempted": len(anchors) + len(rejected),
        "candidate_titles_by_best_target_count": {str(n): capacity[n] for n in sorted(capacity)},
    }
    return {"anchors": anchors, "docs": docs, "selection": selection, "inputs": inputs, "rejected": rejected}


def coverage_errors(
    anchors: list[dict[str, Any]], docs: list[dict[str, Any]], languages: list[str], minimum: Any, inputs: Any,
) -> list[str]:
    if type(minimum) is not int or not 1 <= minimum < len(languages):
        return ["invalid CX min_target_languages"]
    if not valid_input_hashes(inputs, languages):
        return ["invalid CX staged/absent inputs"]
    errors = []
    by_anchor: dict[str, list[dict[str, Any]]] = defaultdict(list)
    anchor_ids = {a.get("anchor_id") for a in anchors}
    identities: set[tuple[str, str]] = set()
    doc_counts: Counter[str] = Counter()
    for d in docs:
        lang = d.get("lang")
        aid = d.get("anchor_id")
        if not isinstance(lang, str) or not isinstance(aid, str) or not isinstance(d.get("title"), str):
            errors.append(f"{d.get('doc_id')}: invalid CX document identity")
            continue
        doc_counts[lang] += 1
        by_anchor[aid].append(d)
        if aid not in anchor_ids or lang not in languages or (lang != "en" and inputs[lang]["status"] != "staged"):
            errors.append(f"{d.get('doc_id')}: CX document outside declared coverage")
        identity = (lang, d.get("title"))
        if identity in identities:
            errors.append(f"{d.get('doc_id')}: duplicate CX title in language")
        identities.add(identity)
    for a in anchors:
        aid = a.get("anchor_id")
        actual = {d.get("lang"): d for d in by_anchor[aid]}
        present = [lg for lg in languages if lg in actual]
        missing = [lg for lg in languages if lg not in actual]
        if ("en" not in actual or len(present) - 1 < minimum or len(actual) != len(present)
                or len(actual) != len(by_anchor[aid]) or a.get("anchor_lang") != "en"
                or a.get("languages") != present or a.get("missing_languages") != missing):
            errors.append(f"{aid}: CX anchor language coverage mismatch")
        if "en" in actual and _title_key(str(a.get("source_title"))) != actual["en"].get("title"):
            errors.append(f"{aid}: CX English title mismatch")
    for lang, info in inputs.items():
        if doc_counts[lang] > info.get("usable", 0):
            errors.append(f"{lang}: selected CX document count exceeds usable staged pairs")
    return errors


def evidence_errors(docs: list[dict[str, Any]], languages: list[str], min_sections: Any) -> list[str]:
    """Verify exported evidence against the English reference and each document's attribution."""
    by_id = {(d.get("anchor_id"), d.get("lang")): d for d in docs}
    if type(min_sections) is not int or min_sections < 2:
        return ["invalid CX min_sections"]
    errors = []
    seen: set[tuple[str, str]] = set()
    seen_revisions: set[tuple[str, int]] = set()
    seen_source_texts: set[str] = set()
    for doc in docs:
        aid, lang = doc.get("anchor_id"), doc.get("lang")
        tag = doc.get("doc_id")
        try:
            cx_info = doc.get("cx")
            target_lang = cx_info.get("target_lang") if lang == "en" and isinstance(cx_info, dict) else lang
            if (target_lang == "en" or target_lang not in languages or not isinstance(cx_info, dict)
                    or cx_info.get("target_lang") != target_lang):
                raise ValueError("missing or mismatched CX evidence")
            meta = _metadata(cx_info, target_lang)
            en = by_id[(aid, "en")]
            source = en["text"].split("\n\n")
            parts = doc["text"].split("\n\n")
            section_ids = cx_info.get("section_ids")
            if (len(source) < min_sections or not isinstance(section_ids, list)
                    or not all(isinstance(s, str) and s.strip() for s in section_ids)
                    or len(set(section_ids)) != len(source) or len(section_ids) != len(source)
                    or len(parts) != len(source) or not all(p == _normalized(p) and any(c.isalnum() for c in p) for p in parts)
                    or cx_info.get("source_sections_sha256") != _sha(source)
                    or (lang != "en" and cx_info.get("target_sections_sha256") != _sha(parts))):
                raise ValueError("CX section evidence mismatch")
            if lang != "en" and _copied_source(source, parts):
                raise ValueError("CX target copies the English source")
            if en["revision_id"] != meta["sourceRevisionId"]:
                raise ValueError("CX English source revision mismatch")
            prefix = "source" if lang == "en" else "target"
            if (doc["title"], doc["url"], doc["revision_id"], doc["timestamp"]) != (
                meta[f"{prefix}Title"], meta[f"{prefix}URL"], meta[f"{prefix}RevisionId"], meta["publishedDate"],
            ):
                raise ValueError("CX attribution mismatch")
            doc_revision = (lang, doc["revision_id"])
            if doc_revision in seen_revisions:
                raise ValueError("duplicate CX document revision in language")
            seen_revisions.add(doc_revision)
            identity = (target_lang, meta["translationId"])
            if lang == "en":
                representative = next((lg for lg in languages if lg != "en"
                                       and (by_id.get((aid, lg), {}).get("cx") or {}).get("sourceTitle") == doc["title"]), None)
                if target_lang != representative or cx_info != by_id[(aid, target_lang)].get("cx"):
                    raise ValueError("CX representative evidence mismatch")
                if doc["text"] in seen_source_texts:
                    raise ValueError("duplicate CX English source text")
                seen_source_texts.add(doc["text"])
            elif identity in seen:
                raise ValueError("duplicate CX translation")
            else:
                seen.add(identity)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            errors.append(f"{tag}: invalid CX provenance: {exc}")
    return errors


def write_or_reuse(
    out: Path, cfg: dict[str, Any], selected: dict[str, Any], *,
    overwrite: bool = False, rebuild: bool = False, allow_shortfall: bool = False,
) -> tuple[dict[str, Any], str, bool]:
    """Check complete artifacts against both their manifest and the current native inputs."""
    anchors, docs = selected["anchors"], selected["docs"]
    selection, rejected = selected["selection"], selected["rejected"]
    langs, target = cfg["languages"], cfg["target_anchors"]
    complete = len(anchors) == target
    minimum = cfg["acquisition"]["min_target_languages"]
    if not complete and not allow_shortfall:
        raise ValueError(
            f"CX base shortfall: {len(anchors)}/{target} distinct anchors with at least {minimum} verified target languages; "
            f"remaining per topic: {selection['remaining_needed_by_topic']}; "
            f"local input checks: {selected['inputs']}"
        )
    summary = (
        f"Published Wikimedia CX: {len(anchors)}/{target} revision/section-aligned anchors and {len(docs)} documents. "
        "Published CX target text is used; it is not independently audited for human editing or translation quality.\n"
    )
    coverage = coverage_stats(docs, langs)
    report = [
        summary,
        f"- Status: **{'complete' if complete else 'incomplete'}**",
        f"- Target languages per selected anchor: `{json.dumps(coverage['target_languages_per_anchor'])}`",
        f"- Candidate titles by best pre-conflict target count: `{json.dumps(selection['candidate_titles_by_best_target_count'])}`",
        f"- Remaining per topic: `{json.dumps(selection['remaining_needed_by_topic'])}`",
        f"- Minimum verified targets: {minimum}; minimum paired sections: {cfg['acquisition']['min_sections']}.",
        f"- Document length bounds (word-count units): {cfg['acquisition']['min_words']}–{cfg['acquisition']['max_words']}.",
        "- Cost: $0; no network or paid API calls.",
        "",
        "| Language | Input | Records | Usable pairs | Selected docs | Min words | Median words | Max words |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lang, stats in coverage["by_language"].items():
        info = selected["inputs"].get(lang, {})
        report.append(f"| {lang} | {info.get('status', 'reference')} | {info.get('records', '—')} | "
                      f"{info.get('usable', '—')} | {stats['docs']} | {stats['words_min']} | "
                      f"{stats['words_median']} | {stats['words_max']} |")
    license_text = (
        "# Data license\n\nCC BY-SA 4.0. Attribute Wikipedia contributors via the article URLs and revision IDs "
        "in documents.jsonl. Source and published target sections are normalized for whitespace and NFC.\n"
    )
    contents = {
        "anchors.jsonl": "".join(base._canonical_json(row) + "\n" for row in anchors),
        "documents.jsonl": "".join(base._canonical_json(row) + "\n" for row in docs),
        "README.md": "# Wikimedia CX training base\n\n" + summary,
        "REPORT.md": "# Local CX selection\n\n" + "\n".join(report) + "\n",
        "LICENSE-DATA.md": license_text,
    }
    files = {
        name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        for name, text in contents.items() for raw in (text.encode("utf-8"),)
    }
    files["anchors.jsonl"]["rows"] = len(anchors)
    files["documents.jsonl"]["rows"] = len(docs)
    now = base.utc_now_iso()
    manifest = {
        "schema_version": base.SCHEMA_VERSION, "name": cfg["name"],
        "status": "complete" if complete else "incomplete", "complete": complete,
        "created_utc": now, "finished_utc": now, "elapsed_sec": 0.0,
        "target_anchors": target, "target": {"anchors": target, "documents": len(docs)}, "config": cfg,
        "counts": {
            "anchors": len(anchors), "documents": len(docs), "languages": len(langs), "topics": len(cfg["topics"]),
            "by_language": coverage["by_language"],
            "by_topic": base.compute_topic_stats(docs, list(cfg["topics"]), selection["topic_quotas"]),
            "totals": {k: sum(d["stats"][k] for d in docs) for k in ("words", "chars")},
        },
        "selection": selection,
        "acquisition": {"source": SOURCE, "alignment": ALIGNMENT, "inputs": selected["inputs"], "coverage": coverage,
                        "pool_hash": selection["pool_hash"]},
        "attrition": {"accepted": len(anchors), "attempted": len(anchors) + len(rejected),
                      "rejected": len(rejected), "errors": 0, **base.summarize_rejections(rejected)},
        "run": {}, "files": files, "rejected": rejected, "failures": [], "llm_calls": 0,
        "paid_api_calls": 0, "cost_usd": 0.0, "validation": {"mode": "exact_native_cx_reconstruction"},
    }
    existing = None
    manifest_path = out / "manifest.json"
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        try:
            is_plain_file = manifest_path.is_file() and not manifest_path.is_symlink()
            existing = json.loads(manifest_path.read_text(encoding="utf-8"),
                                  object_pairs_hook=base._no_duplicate_json_keys) if is_plain_file else None
            is_cx = isinstance(existing, dict) and existing.get("acquisition", {}).get("source") == SOURCE
        except (OSError, ValueError, AttributeError):
            is_cx = False
        if not is_cx:
            raise ValueError(f"existing base corpus at {out} is not a recognized CX training base; choose a new --base-out-dir")
        comparable = {**manifest, **{k: existing.get(k) for k in ("created_utc", "finished_utc")}}
        compatible = existing == comparable and all(
            (p := out / name).is_file() and not p.is_symlink() and base._sha256_file(p) == entry["sha256"]
            for name, entry in files.items()
        ) and {p.name for p in out.iterdir()} == {*files, "manifest.json"}
        if compatible:
            result = base.validate_base_corpus(out, require_complete=complete)
            compatible = result["ok"]
            if compatible and not rebuild:
                return existing, result["summary"]["manifest_sha256"], True
        if not compatible and not overwrite:
            raise ValueError(
                f"existing CX base corpus at {out} failed reconstruction/integrity checks; "
                "choose another --base-out-dir or explicitly pass --overwrite"
            )
        if any(p.name not in {*files, "manifest.json"} or not p.is_file() or p.is_symlink() for p in out.iterdir()):
            raise ValueError(f"existing CX base corpus at {out} contains unexpected entries; choose a new --base-out-dir")
    out.mkdir(parents=True, exist_ok=True)
    for name, text in contents.items():
        base._atomic_write_text(out / name, text)
    base._atomic_write_text(manifest_path, base._canonical_json(manifest) + "\n")
    result = base.validate_base_corpus(out, require_complete=complete)
    if not result["ok"]:
        raise ValueError(f"new CX base corpus did not validate: {result['errors'][:8]}")
    return manifest, result["summary"]["manifest_sha256"], False
