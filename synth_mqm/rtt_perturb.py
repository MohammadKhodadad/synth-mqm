"""Round-trip-translation (RTT) negative tier backed by local Argos Translate.

The RTT tier selects an eligible base row per document (``base_tier`` selection mirrors the
LLM tier: ``better`` = better when available else human so English uses its human/anchor row;
``human`` = human only; ``both`` = human + better allocated round-robin across the per-document
budget), picks a deterministic unique prose-like target sentence and a deterministic pivot
language, translates ``target sentence -> pivot -> target`` with the local Argos model, applies
deterministic filters/rejections, and emits a pending-audit negative row whose edit is exactly
replayable from ``base_text`` via ``segment_start``/``segment_end`` and
``back_translated_sentence``.

Argos Translate is an optional runtime dependency: it is imported lazily only when the tier is
enabled with a positive count and no translator is injected (tests use a fake translator). No
network calls happen here once the models are installed; translations are cached on disk under
``data/cache/rtt`` keyed by provider/direction/text/installed model versions.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any

from .anchored import _is_prose_like
from .llm_perturb import levenshtein_ratio
from .perturb import prose_sentences, word_count

RTT_PROVIDER = "argos"
RTT_SUPPORTED_LANGS = ("en", "fr", "de", "pt", "es", "zh", "ja", "ru")
RTT_BASE_TIERS = ("better", "human", "both")
RTT_PROSE_MIN_WORDS = 10
RTT_PROSE_MAX_WORDS = 40
RTT_MAX_ATTEMPTS = 12
RTT_LABEL_STATUS = "rtt_generated_pending_audit"
RTT_SCHEMA_VERSION = "1.0"
DEFAULT_RTT_CONFIG: dict[str, Any] = {
    "enabled": False,
    "count": 0,
    "base_tier": "better",
    "provider": RTT_PROVIDER,
    "pivots": ["en", "fr"],
    "min_levenshtein_ratio": 0.01,
    "max_levenshtein_ratio": 0.35,
    "min_word_length_ratio": 0.6,
    "max_word_length_ratio": 1.7,
    "seed": None,
}
RTT_CONFIG_KEYS = set(DEFAULT_RTT_CONFIG)

# Expected script sanity per supported language (at least one character in range).
_SCRIPT_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "en": ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F)),
    "fr": ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F)),
    "de": ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F)),
    "pt": ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F)),
    "es": ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F)),
    "ru": ((0x0400, 0x04FF),),
    "zh": ((0x3400, 0x4DBF), (0x4E00, 0x9FFF)),
    "ja": ((0x3040, 0x309F), (0x30A0, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF)),
}


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate_rtt_config(raw: Any, *, config_seed: int) -> dict[str, Any]:
    """Strictly validate/normalize the top-level ``rtt_perturbation`` config block."""
    if not isinstance(raw, dict):
        raise ValueError("config.rtt_perturbation must be a JSON object")
    bad = sorted(set(raw) - RTT_CONFIG_KEYS)
    if bad:
        raise ValueError(f"unknown rtt_perturbation config key(s): {bad}")
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("rtt_perturbation.enabled must be a boolean")
    count = raw.get("count", 0)
    if not _is_int(count) or int(count) < 0:
        raise ValueError("rtt_perturbation.count must be an integer >= 0")
    base_tier = raw.get("base_tier", "better")
    if not isinstance(base_tier, str) or base_tier not in RTT_BASE_TIERS:
        raise ValueError(
            "rtt_perturbation.base_tier must be one of 'better', 'human', 'both' "
            f"(default 'better'), got {base_tier!r}"
        )
    provider = raw.get("provider", RTT_PROVIDER)
    if provider != RTT_PROVIDER:
        raise ValueError(f"rtt_perturbation.provider must be {RTT_PROVIDER!r}, got {provider!r}")
    pivots_raw = raw.get("pivots", ["en", "fr"])
    if not isinstance(pivots_raw, list) or not pivots_raw:
        raise ValueError("rtt_perturbation.pivots must be a non-empty list")
    pivots: list[str] = []
    for p in pivots_raw:
        if not isinstance(p, str):
            raise ValueError(f"rtt_perturbation.pivots entries must be strings, got {p!r}")
        code = p.strip().lower()
        if code not in RTT_SUPPORTED_LANGS:
            raise ValueError(
                f"unknown rtt_perturbation pivot {p!r}; supported: {list(RTT_SUPPORTED_LANGS)}"
            )
        pivots.append(code)
    if len(set(pivots)) != len(pivots):
        raise ValueError("rtt_perturbation.pivots contains duplicates")
    min_lev = raw.get("min_levenshtein_ratio", 0.01)
    max_lev = raw.get("max_levenshtein_ratio", 0.35)
    if not _is_number(min_lev) or not (0.0 <= float(min_lev) <= 1.0):
        raise ValueError("rtt_perturbation.min_levenshtein_ratio must be a number in [0, 1]")
    if not _is_number(max_lev) or not (0.0 <= float(max_lev) <= 1.0):
        raise ValueError("rtt_perturbation.max_levenshtein_ratio must be a number in [0, 1]")
    if float(min_lev) > float(max_lev):
        raise ValueError("rtt_perturbation.min_levenshtein_ratio must be <= max_levenshtein_ratio")
    min_wl = raw.get("min_word_length_ratio", 0.6)
    max_wl = raw.get("max_word_length_ratio", 1.7)
    if not _is_number(min_wl) or float(min_wl) <= 0.0:
        raise ValueError("rtt_perturbation.min_word_length_ratio must be a positive number")
    if not _is_number(max_wl) or float(max_wl) <= 0.0:
        raise ValueError("rtt_perturbation.max_word_length_ratio must be a positive number")
    if float(min_wl) > float(max_wl):
        raise ValueError("rtt_perturbation.min_word_length_ratio must be <= max_word_length_ratio")
    seed = raw.get("seed")
    if seed is None:
        seed = config_seed
    if not _is_int(seed):
        raise ValueError("rtt_perturbation.seed must be an integer or null")
    return {
        "enabled": enabled,
        "count": int(count),
        "base_tier": base_tier,
        "provider": provider,
        "pivots": pivots,
        "min_levenshtein_ratio": float(min_lev),
        "max_levenshtein_ratio": float(max_lev),
        "min_word_length_ratio": float(min_wl),
        "max_word_length_ratio": float(max_wl),
        "seed": int(seed),
    }


def _span_conflict(s1: int, e1: int, s2: int, e2: int) -> bool:
    return s1 < e2 and s2 < e1


def eligible_rtt_sentences(text: str, excluded_spans: list[tuple[int, int]] | None = None) -> list[Any]:
    """Unique prose-like sentences (10-40 CJK-aware words) not overlapping excluded spans."""
    sents = prose_sentences(text, min_words=8)
    counts = Counter(s.text for s in sents)
    excluded = list(excluded_spans or [])
    out: list[Any] = []
    for s in sents:
        t = s.text
        if not _is_prose_like(t):
            continue
        if counts[t] != 1 or text.count(t) != 1:
            continue
        wc = word_count(t)
        if not (RTT_PROSE_MIN_WORDS <= wc <= RTT_PROSE_MAX_WORDS):
            continue
        if any(_span_conflict(int(s.start), int(s.end), int(xs), int(xe)) for xs, xe in excluded):
            continue
        out.append(s)
    return out


def _language_sanity(text: str, lang: str) -> bool:
    if not text or "\n" in text or "\r" in text:
        return False
    if not any(ch.isalpha() for ch in text):
        return False
    ranges = _SCRIPT_RANGES.get(lang)
    if ranges is not None:
        if not any(lo <= ord(ch) <= hi for ch in text for lo, hi in ranges):
            return False
    return True


def _levenshtein_roundtrip(source_sentence: str, back: str) -> float:
    return round(float(levenshtein_ratio(source_sentence, back)), 6)


def _word_length_roundtrip(source_sentence: str, back: str) -> tuple[int, int, float]:
    in_words = max(1, int(word_count(source_sentence)))
    out_words = max(1, int(word_count(back)))
    return in_words, out_words, round(out_words / in_words, 6)


def _similarity_roundtrip(source_sentence: str, back: str) -> float:
    return round(
        difflib.SequenceMatcher(None, source_sentence, back, autojunk=False).ratio(), 4
    )


class RttProviderError(RuntimeError):
    """Raised when the local RTT provider (Argos Translate) cannot be loaded/used."""


class RttTranslationCache:
    """Disk cache of local RTT translations keyed by provider/direction/text/model versions."""

    def __init__(self, cache_dir: Path | str | None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.hits = 0
        self.misses = 0

    def _path(self, key: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"rtt-{key}.json"

    @staticmethod
    def key(provider: str, source_lang: str, target_lang: str, text: str,
            model_version: str | None) -> str:
        payload = {
            "provider": provider, "source_lang": source_lang, "target_lang": target_lang,
            "text": text, "model_version": model_version,
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def get(self, key: str) -> str | None:
        p = self._path(key)
        if p is None or not p.exists():
            return None
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - corrupted cache entry is a miss
            return None
        val = obj.get("translation")
        return val if isinstance(val, str) else None

    def put(self, key: str, payload: dict[str, Any]) -> None:
        p = self._path(key)
        if p is None:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, p)


class ArgosTranslator:
    """Lazy local Argos Translate adapter.

    ``argostranslate`` is imported only when this class is instantiated. The default package
    directory is the repository-local cache ``data/cache/argos/packages`` unless
    ``ARGOS_PACKAGES_DIR`` is already set in the environment.
    """

    provider = RTT_PROVIDER

    def __init__(self, *, packages_dir: Path | str | None = None):
        if packages_dir is not None:
            os.environ.setdefault("ARGOS_PACKAGES_DIR", str(packages_dir))
        # Argos 1.9 packages ship legacy Stanza tokenizers that current PyTorch releases refuse to
        # unpickle with weights_only=True; MiniSBD is a lightweight ONNX sentence splitter that works.
        os.environ.setdefault("ARGOS_CHUNK_TYPE", "MINISBD")
        try:
            from argostranslate import package as argos_package
            from argostranslate import translate as argos_translate
        except Exception as exc:  # noqa: BLE001
            raise RttProviderError(
                "rtt_perturbation provider 'argos' requires the optional local 'argostranslate' package. "
                "Run the build with `uv run --with argostranslate synth-mqm build-triplets ...` (or install "
                "argostranslate in the environment) and install the required en<->xx Argos language packs "
                "(packages are read from ARGOS_PACKAGES_DIR, default data/cache/argos/packages)."
            ) from exc
        self._package = argos_package
        self._translate = argos_translate
        self._loaded: dict[tuple[str, str], Any] = {}
        self._versions: dict[str, str] | None = None

    def installed_versions(self) -> dict[str, str]:
        if self._versions is None:
            out: dict[str, str] = {}
            try:
                pkgs = self._package.get_installed_packages()
            except Exception as exc:  # noqa: BLE001
                raise RttProviderError(f"failed to read installed Argos packages: {exc}") from exc
            for p in pkgs:
                src = getattr(p, "from_code", None)
                tgt = getattr(p, "to_code", None)
                if not src or not tgt or src == tgt:
                    continue
                # Ignore sentence-boundary-detection packages (no real from/to language pair).
                if str(getattr(p, "type", "")).lower() in ("sbd", "sentence_boundary_detection"):
                    continue
                out[f"{src}->{tgt}"] = str(getattr(p, "package_version", "") or "")
            self._versions = out
        return dict(self._versions)

    def is_available(self, source_lang: str, target_lang: str) -> bool:
        return f"{source_lang}->{target_lang}" in self.installed_versions()

    def model_version(self, source_lang: str, target_lang: str) -> str | None:
        return self.installed_versions().get(f"{source_lang}->{target_lang}")

    def translate(self, source_lang: str, target_lang: str, text: str) -> str:
        key = (source_lang, target_lang)
        tr = self._loaded.get(key)
        if tr is None:
            try:
                tr = self._translate.get_translation_from_codes(source_lang, target_lang)
            except Exception as exc:  # noqa: BLE001
                raise RttProviderError(
                    f"Argos translation {source_lang}->{target_lang} unavailable: {exc}"
                ) from exc
            if tr is None:
                raise RttProviderError(
                    f"Argos translation {source_lang}->{target_lang} is not installed "
                    "(install the language pack first)"
                )
            self._loaded[key] = tr
        try:
            return str(tr.translate(text))
        except Exception as exc:  # noqa: BLE001
            raise RttProviderError(
                f"Argos translation {source_lang}->{target_lang} failed: {exc}"
            ) from exc


def _translate_cached(
    translator: Any,
    cache: RttTranslationCache,
    provider: str,
    source_lang: str,
    target_lang: str,
    text: str,
) -> tuple[str, bool, str]:
    version = translator.model_version(source_lang, target_lang)
    if version is None:
        raise RttProviderError(
            f"Argos translation {source_lang}->{target_lang} is not installed"
        )
    version = str(version)
    key = cache.key(provider, source_lang, target_lang, text, version)
    cached = cache.get(key)
    if cached is not None:
        cache.hits += 1
        return cached, True, version
    cache.misses += 1
    translated = translator.translate(source_lang, target_lang, text)
    cache.put(key, {
        "provider": provider, "source_lang": source_lang, "target_lang": target_lang,
        "text": text, "model_version": version, "translation": translated,
    })
    return translated, False, version


def _eligible_rtt_bases(
    base_rows: list[dict[str, Any]], base_tier: str,
) -> list[dict[str, Any]]:
    """Ordered per-document eligible bases: list of {doc fields, bases: [row, ...]}."""
    better_rows = [
        r for r in base_rows
        if r.get("candidate_kind") == "better" or str(r.get("base_tier")) == "better"
    ]
    better_ids = {id(r) for r in better_rows}
    human_rows = [
        r for r in base_rows
        if id(r) not in better_ids and (r.get("candidate_kind") == "human" or str(r.get("base_tier")) == "human")
    ]
    better_by_doc = {str(r.get("doc_id")): r for r in better_rows}
    docs: list[dict[str, Any]] = []
    for h in human_rows:
        did = str(h.get("doc_id"))
        b = better_by_doc.get(did)
        if base_tier == "human":
            bases = [h]
        elif base_tier == "both":
            bases = [h, b] if b is not None else [h]
        else:
            bases = [b if b is not None else h]
        docs.append({
            "doc_id": did, "anchor_id": h.get("anchor_id"), "lang": h.get("lang"),
            "bases": bases,
        })
    return docs


def build_rtt_rows(
    anchors: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    langs: list[str],
    cfg: dict[str, Any],
    seed: int,
    *,
    deterministic_neg_rows: list[dict[str, Any]] | None = None,
    llm_neg_rows: list[dict[str, Any]] | None = None,
    translator: Any = None,
    cache_dir: Path | str | None = None,
    argos_packages_dir: Path | str | None = None,
    max_attempts: int = RTT_MAX_ATTEMPTS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate pending-audit round-trip-translation negative rows (local Argos)."""
    rcfg = validate_rtt_config(cfg.get("rtt_perturbation", DEFAULT_RTT_CONFIG), config_seed=seed)
    enabled = bool(rcfg["enabled"])
    count = int(rcfg["count"])
    active = enabled and count > 0
    provider = rcfg["provider"]
    base_tier = rcfg["base_tier"]
    pivots = list(rcfg["pivots"])
    rseed = int(rcfg["seed"])
    config_info = dict(rcfg)
    docs_plan = _eligible_rtt_bases(base_rows, base_tier)
    info: dict[str, Any] = {
        "enabled": enabled, "count": count, "base_tier": base_tier, "provider": provider,
        "pivots": pivots, "config": config_info,
        "docs_total": len(docs_plan), "docs_covered": 0,
        "total_requested": (count * len(docs_plan)) if active else 0,
        "total_generated": 0, "total_shortfall": (count * len(docs_plan)) if active else 0,
        "attempts_total": 0, "skip_counts": {}, "by_pivot": {}, "by_lang": {},
        "by_base_tier": {}, "model_versions": {}, "cache": {"hits": 0, "misses": 0},
        "per_doc": {},
        "cost_usd": 0.0, "note": "",
    }
    if not active:
        info["note"] = (
            "rtt_perturbation disabled/zero: 0 RTT rows generated, no local Argos calls."
            if not enabled else
            "rtt_perturbation.count=0: 0 RTT rows generated, no local Argos calls."
        )
        return [], info

    if translator is None:
        translator = ArgosTranslator(packages_dir=argos_packages_dir)
    cache = RttTranslationCache(cache_dir)
    try:
        model_versions = translator.installed_versions()
    except Exception as exc:  # noqa: BLE001
        raise RttProviderError(f"failed to read RTT provider model versions: {exc}") from exc
    if not isinstance(model_versions, dict):
        model_versions = {}
    info["model_versions"] = {str(k): str(v) for k, v in sorted(model_versions.items())}
    info["cache"] = {"hits": 0, "misses": 0, "dir": str(cache_dir) if cache_dir else None}

    seen_texts_by_base: dict[str, set[str]] = {}
    for b in base_rows:
        seen_texts_by_base[str(b["record_id"])] = {str(b["candidate_text"])}
    for r in [*(deterministic_neg_rows or []), *(llm_neg_rows or [])]:
        bid = str(r.get("base_record_id"))
        if bid in seen_texts_by_base:
            seen_texts_by_base[bid].add(str(r.get("candidate_text")))

    rows_out: list[dict[str, Any]] = []
    used_spans_by_base: dict[str, list[tuple[int, int]]] = {}
    seq_by_base: Counter[str] = Counter()
    agg_skip: Counter = Counter()
    agg_attempts = 0

    for doc_plan in docs_plan:
        aid = str(doc_plan["anchor_id"])
        lang = str(doc_plan["lang"])
        did = str(doc_plan["doc_id"])
        bases = list(doc_plan["bases"])
        doc_stats: dict[str, Any] = {
            "anchor_id": aid, "lang": lang, "base_record_ids": [str(b["record_id"]) for b in bases],
            "requested": count, "generated": 0, "shortfall": 0,
            "attempts_total": 0, "skip_counts": {}, "pivot_counts": {},
            "record_ids": [], "eligible_sentence_counts": {}, "pivots_available": {},
        }
        doc_skip: Counter = Counter()
        doc_pivots: Counter = Counter()
        doc_attempts = 0
        doc_rows: list[dict[str, Any]] = []
        for b in bases:
            doc_stats["eligible_sentence_counts"][str(b["record_id"])] = len(
                eligible_rtt_sentences(str(b["candidate_text"]), used_spans_by_base.get(str(b["record_id"])))
            )
            doc_stats["pivots_available"][str(b["record_id"])] = [
                p for p in pivots
                if p != lang and translator.is_available(lang, p) and translator.is_available(p, lang)
            ]

        for slot in range(count):
            base = bases[slot % len(bases)]
            bid = str(base["record_id"])
            base_text = str(base["candidate_text"])
            tier = str(base["base_tier"])
            valid_pivots = [
                p for p in pivots
                if p != lang and translator.is_available(lang, p) and translator.is_available(p, lang)
            ]
            if not valid_pivots:
                doc_attempts += 1
                doc_skip["no_available_pivot"] += 1
                continue
            pivot_rng = random.Random(f"{rseed}:rtt:pivot:{bid}:slot{slot}")
            pivot = pivot_rng.choice(sorted(valid_pivots))
            sent_order = eligible_rtt_sentences(base_text, used_spans_by_base.get(bid))
            if not sent_order:
                doc_attempts += 1
                doc_skip["no_eligible_sentence"] += 1
                continue
            rng = random.Random(f"{rseed}:rtt:{bid}:slot{slot}:sentences")
            rng.shuffle(sent_order)
            accepted_row: dict[str, Any] | None = None
            for attempt_idx, sent in enumerate(sent_order[:max(1, int(max_attempts))]):
                source_sentence = str(sent.text)
                seg_start, seg_end = int(sent.start), int(sent.end)
                doc_attempts += 1
                reason: str | None = None
                pivot_text = ""
                back = ""
                versions: dict[str, str] = {}
                try:
                    pivot_raw, _fwd_hit, v1 = _translate_cached(
                        translator, cache, provider, lang, pivot, source_sentence
                    )
                    versions[f"{lang}->{pivot}"] = v1
                    pivot_text = str(pivot_raw).strip()
                    if not pivot_text or "\n" in pivot_text or "\r" in pivot_text:
                        reason = "invalid_pivot_output"
                    else:
                        back_raw, _back_hit, v2 = _translate_cached(
                            translator, cache, provider, pivot, lang, pivot_text
                        )
                        versions[f"{pivot}->{lang}"] = v2
                        back = str(back_raw).strip()
                except RttProviderError as exc:
                    raise exc
                if reason is None:
                    if not back or "\n" in back or "\r" in back:
                        reason = "empty_or_multiline_output"
                    elif back == source_sentence:
                        reason = "noop"
                    else:
                        ratio = _levenshtein_roundtrip(source_sentence, back)
                        if not (rcfg["min_levenshtein_ratio"] <= ratio <= rcfg["max_levenshtein_ratio"]):
                            reason = "levenshtein_ratio_out_of_range"
                        else:
                            in_w, out_w, wlr = _word_length_roundtrip(source_sentence, back)
                            if not (rcfg["min_word_length_ratio"] <= wlr <= rcfg["max_word_length_ratio"]):
                                reason = "word_length_ratio_out_of_range"
                            elif not _language_sanity(back, lang):
                                reason = "script_or_length_check_failed"
                            else:
                                candidate_text = base_text[:seg_start] + back + base_text[seg_end:]
                                if candidate_text == base_text or candidate_text in seen_texts_by_base[bid]:
                                    reason = "duplicate_text"
                if reason is not None:
                    doc_skip[reason] += 1
                    continue
                in_words, out_words, wlr = _word_length_roundtrip(source_sentence, back)
                ratio = _levenshtein_roundtrip(source_sentence, back)
                sim = _similarity_roundtrip(source_sentence, back)
                candidate_text = base_text[:seg_start] + back + base_text[seg_end:]
                seq_by_base[bid] += 1
                seq = seq_by_base[bid]
                rid = f"{aid}:{lang}:{tier}:rtt_{seq}_{pivot}"
                rtt_block = {
                    "source_sentence": source_sentence,
                    "pivot_text": pivot_text,
                    "back_translated_sentence": back,
                    "segment_start": seg_start,
                    "segment_end": seg_end,
                    "pivot": pivot,
                    "provider": provider,
                    "models": dict(sorted(versions.items())),
                    "levenshtein_ratio": ratio,
                    "similarity": sim,
                    "word_length_ratio": wlr,
                    "input_words": in_words,
                    "output_words": out_words,
                    "attempt": int(attempt_idx),
                }
                row = {
                    **_article_fields_from_base(base),
                    "record_id": rid,
                    "candidate_kind": "rtt_perturbed", "group": "negative_rtt",
                    "negative_family": "rtt",
                    "role": "perturbed", "base_tier": tier,
                    "perturbation": f"rtt_{pivot}", "perturbation_ops": [f"rtt_{pivot}"],
                    "n_injected_errors": None, "complexity": "rtt",
                    "candidate_text": candidate_text, "base_text": base_text,
                    "base_record_id": bid,
                    "annotations": {
                        "label_status": RTT_LABEL_STATUS,
                        "errors": [],
                        "scores": None,
                        "note": (
                            "Round-trip translation negative (local Argos Translate: target sentence -> pivot -> target). "
                            "RTT changes carry no typed MQM error labels or scores; pending independent audit — "
                            "NOT gold_by_construction."
                        ),
                        "rtt": rtt_block,
                    },
                    "provenance": {
                        "generator": "rtt", "provider": provider,
                        "models": dict(sorted(versions.items())),
                        "pivots": [pivot],
                        "base_tier": tier, "base_record_id": bid,
                        "base_text_chars": len(base_text),
                        "base_text_words": word_count(base_text),
                        "seed": rseed,
                        "filters": {
                            "min_levenshtein_ratio": rcfg["min_levenshtein_ratio"],
                            "max_levenshtein_ratio": rcfg["max_levenshtein_ratio"],
                            "min_word_length_ratio": rcfg["min_word_length_ratio"],
                            "max_word_length_ratio": rcfg["max_word_length_ratio"],
                        },
                        "note": (
                            "Local round-trip translation negative; exact segment replay from base_text; pending audit "
                            "(no typed gold error labels)."
                        ),
                    },
                    "schema_version": RTT_SCHEMA_VERSION,
                }
                accepted_row = row
                seen_texts_by_base[bid].add(candidate_text)
                used_spans_by_base.setdefault(bid, []).append((seg_start, seg_end))
                break
            if accepted_row is None:
                continue
            rows_out.append(accepted_row)
            doc_rows.append(accepted_row)
            doc_pivots[pivot] += 1

        doc_stats["generated"] = len(doc_rows)
        doc_stats["shortfall"] = max(0, count - len(doc_rows))
        doc_stats["attempts_total"] = doc_attempts
        doc_stats["skip_counts"] = dict(sorted(doc_skip.items()))
        doc_stats["pivot_counts"] = dict(sorted(doc_pivots.items()))
        doc_stats["record_ids"] = [str(r["record_id"]) for r in doc_rows]
        info["per_doc"][did] = doc_stats
        info["total_generated"] += len(doc_rows)
        agg_attempts += doc_attempts
        agg_skip.update(doc_skip)
        if doc_rows:
            info["docs_covered"] += 1
        for r in doc_rows:
            pivot = (r["annotations"]["rtt"] or {}).get("pivot")
            info["by_pivot"][str(pivot)] = info["by_pivot"].get(str(pivot), 0) + 1
            info["by_lang"][lang] = info["by_lang"].get(lang, 0) + 1
            tier = str(r.get("base_tier"))
            info["by_base_tier"][tier] = info["by_base_tier"].get(tier, 0) + 1

    info["total_shortfall"] = max(0, info["total_requested"] - info["total_generated"])
    info["attempts_total"] = agg_attempts
    info["skip_counts"] = dict(sorted(agg_skip.items()))
    info["by_pivot"] = dict(sorted(info["by_pivot"].items()))
    info["by_lang"] = dict(sorted(info["by_lang"].items()))
    info["by_base_tier"] = dict(sorted(info["by_base_tier"].items()))
    info["cache"] = {
        "hits": int(cache.hits), "misses": int(cache.misses),
        "dir": str(cache_dir) if cache_dir else None,
    }
    info["note"] = (
        "Local round-trip-translation negatives (provider=argos, no API cost): target sentence -> pivot -> target; "
        "filters enforce single-line non-empty back-translation, non-noop, Levenshtein/word-length bounds, script sanity "
        "and per-base candidate-text uniqueness. Rows are pending audit (rtt_generated_pending_audit) with no typed MQM "
        "errors/scores and are never gold_by_construction."
    )
    return rows_out, info


def _article_fields_from_base(base: dict[str, Any]) -> dict[str, Any]:
    """Article/attribution fields for an RTT row derived from a base candidate row."""
    out: dict[str, Any] = {}
    for key in (
        "anchor_id", "lang", "topic", "doc_id", "title", "url", "revision_id", "timestamp",
    ):
        out[key] = base.get(key)
    return out
