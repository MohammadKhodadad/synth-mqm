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
import itertools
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
RTT_LOW_RESOURCE_LANGS = ("hi", "sw", "bn", "id")
RTT_BASE_TIERS = ("better", "human", "both")
RTT_TYPES = ("single_round", "multi_hop", "low_resource")
RTT_ALLOWED_HOPS: dict[str, tuple[int, ...]] = {
    "single_round": (1,),
    "multi_hop": (2, 3, 4),
    "low_resource": (1,),
}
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
RTT_TYPE_KEYS = {"enabled", "type", "pivots", "count", "hops", "hop_counts"}
RTT_CONFIG_KEYS = set(DEFAULT_RTT_CONFIG) | {"types", "max_attempts_per_row"}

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


def _validate_rtt_pivots(
    raw: Any, *, allowed: tuple[str, ...], field: str, low_resource: bool = False,
) -> list[str]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{field} must be a non-empty list")
    pivots: list[str] = []
    for p in raw:
        if not isinstance(p, str):
            raise ValueError(f"{field} entries must be strings, got {p!r}")
        code = p.strip().lower()
        if code not in allowed:
            if low_resource:
                raise ValueError(
                    f"unknown rtt_perturbation low_resource pivot {p!r}; allowed RTT_LOW_RESOURCE_LANGS: {list(allowed)}"
                )
            raise ValueError(
                f"unknown rtt_perturbation pivot {p!r}; supported: {list(allowed)}"
            )
        pivots.append(code)
    if len(set(pivots)) != len(pivots):
        raise ValueError(f"{field} contains duplicates")
    return pivots


def _validate_rtt_type_entry(name: str, raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"rtt_perturbation.types[{name!r}] must be an object")
    bad = sorted(set(raw) - RTT_TYPE_KEYS)
    if bad:
        raise ValueError(f"unknown rtt_perturbation.types[{name!r}] key(s): {bad}")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"rtt_perturbation.types[{name!r}].enabled must be a boolean")
    rtype = raw.get("type")
    if not isinstance(rtype, str) or rtype not in RTT_TYPES:
        raise ValueError(
            f"rtt_perturbation.types[{name!r}].type must be one of {list(RTT_TYPES)}, got {rtype!r}"
        )
    if rtype == "low_resource":
        pivots = _validate_rtt_pivots(
            raw.get("pivots"), allowed=RTT_LOW_RESOURCE_LANGS,
            field=f"rtt_perturbation.types[{name!r}].pivots", low_resource=True,
        )
    else:
        pivots = _validate_rtt_pivots(
            raw.get("pivots"), allowed=RTT_SUPPORTED_LANGS,
            field=f"rtt_perturbation.types[{name!r}].pivots",
        )
    if "hops" in raw and "hop_counts" in raw:
        raise ValueError(
            f"rtt_perturbation.types[{name!r}] cannot specify both 'hops' and alias 'hop_counts'"
        )
    has_count = "count" in raw
    count_val: int | None = None
    if has_count:
        c = raw.get("count")
        if not _is_int(c) or int(c) < 0:
            raise ValueError(
                f"rtt_perturbation.types[{name!r}].count must be an integer >= 0"
            )
        count_val = int(c)
    allowed_hops = RTT_ALLOWED_HOPS[rtype]
    has_hops = "hops" in raw or "hop_counts" in raw
    hops_raw = raw.get("hops") if "hops" in raw else raw.get("hop_counts")
    if not has_hops:
        if count_val is None:
            raise ValueError(
                f"rtt_perturbation.types[{name!r}] requires count and/or hops"
            )
        hops_norm: list[int] | dict[str, int] = (
            [2, 3, 4] if rtype == "multi_hop" else [1]
        )
        count_norm = count_val
    elif isinstance(hops_raw, dict):
        if not hops_raw:
            raise ValueError(
                f"rtt_perturbation.types[{name!r}].hops object must be non-empty"
            )
        per_hop: dict[str, int] = {}
        for hk, hv in hops_raw.items():
            if not isinstance(hk, str) or not hk.isdigit() or str(int(hk)) != hk:
                raise ValueError(
                    f"rtt_perturbation.types[{name!r}].hops key {hk!r} must be a canonical positive integer string"
                )
            h = int(hk)
            if h not in allowed_hops:
                raise ValueError(
                    f"rtt_perturbation.types[{name!r}].hops hop {h} not allowed for type {rtype!r}; "
                    f"allowed: {list(allowed_hops)}"
                )
            if not _is_int(hv) or int(hv) < 0:
                raise ValueError(
                    f"rtt_perturbation.types[{name!r}].hops[{hk!r}] must be an integer >= 0"
                )
            per_hop[str(h)] = int(hv)
        hops_norm = {str(h): per_hop[str(h)] for h in sorted(int(x) for x in per_hop)}
        total = sum(hops_norm.values())
        if count_val is not None and count_val != total:
            raise ValueError(
                f"rtt_perturbation.types[{name!r}].count ({count_val}) != sum of hops counts ({total})"
            )
        count_norm = total if count_val is None else count_val
    elif isinstance(hops_raw, list):
        if not hops_raw:
            raise ValueError(
                f"rtt_perturbation.types[{name!r}].hops list must be non-empty"
            )
        seen: set[int] = set()
        hs: list[int] = []
        for h in hops_raw:
            if not _is_int(h) or int(h) not in allowed_hops:
                raise ValueError(
                    f"rtt_perturbation.types[{name!r}].hops invalid hop {h!r} for type {rtype!r}; "
                    f"allowed: {list(allowed_hops)}"
                )
            hi = int(h)
            if hi in seen:
                raise ValueError(
                    f"rtt_perturbation.types[{name!r}].hops contains duplicate hop {hi}"
                )
            seen.add(hi)
            hs.append(hi)
        if count_val is None:
            raise ValueError(
                f"rtt_perturbation.types[{name!r}].hops list requires count"
            )
        hops_norm = sorted(hs)
        count_norm = count_val
    else:
        raise ValueError(
            f"rtt_perturbation.types[{name!r}].hops must be a non-empty list of allowed hop "
            f"counts or an object mapping hop -> per-doc count"
        )
    return {
        "enabled": enabled,
        "type": rtype,
        "pivots": pivots,
        "count": int(count_norm),
        "hops": hops_norm,
    }


def _validate_rtt_types(raw: Any) -> dict[str, dict[str, Any]]:
    if isinstance(raw, dict):
        if not raw:
            raise ValueError("rtt_perturbation.types must be a non-empty object")
        items: list[tuple[Any, Any]] = list(raw.items())
    elif isinstance(raw, list):
        if not raw:
            raise ValueError("rtt_perturbation.types must be a non-empty list or object")
        items = []
        seen_names: set[str] = set()
        for idx, ent in enumerate(raw):
            if not isinstance(ent, dict):
                raise ValueError(f"rtt_perturbation.types[{idx}] must be an object")
            name = ent.get("name")
            if name is not None:
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(f"rtt_perturbation.types[{idx}].name must be a non-empty string")
                ent_body = {k: v for k, v in ent.items() if k != "name"}
            else:
                typ = ent.get("type")
                name = typ if isinstance(typ, str) and typ else f"type_{idx}"
                ent_body = dict(ent)
            if name in seen_names:
                raise ValueError(f"rtt_perturbation.types contains duplicate entry name {name!r}")
            seen_names.add(str(name))
            items.append((name, ent_body))
    else:
        raise ValueError("rtt_perturbation.types must be a non-empty object or list")
    out: dict[str, dict[str, Any]] = {}
    for name, ent_raw in items:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"rtt_perturbation.types entry name must be a non-empty string, got {name!r}")
        out[name] = _validate_rtt_type_entry(name, ent_raw)
    return out


def validate_rtt_config(raw: Any, *, config_seed: int) -> dict[str, Any]:
    """Strictly validate/normalize the top-level ``rtt_perturbation`` config block.

    Legacy configs (no ``types``) return the historical normalized shape. Typed configs
    (``types`` object/list) return top-level common fields plus normalized ``types`` entries
    and ``max_attempts_per_row`` (default 12).
    """
    if not isinstance(raw, dict):
        raise ValueError("config.rtt_perturbation must be a JSON object")
    bad = sorted(set(raw) - RTT_CONFIG_KEYS)
    if bad:
        raise ValueError(f"unknown rtt_perturbation config key(s): {bad}")
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("rtt_perturbation.enabled must be a boolean")
    typed = "types" in raw
    if typed:
        if "count" in raw or "pivots" in raw:
            raise ValueError(
                "rtt_perturbation.count/pivots cannot be combined with rtt_perturbation.types; "
                "configure per-type quotas/pivots inside types"
            )
        count = None
        pivots = None
    else:
        count = raw.get("count", 0)
        if not _is_int(count) or int(count) < 0:
            raise ValueError("rtt_perturbation.count must be an integer >= 0")
        pivots = _validate_rtt_pivots(
            raw.get("pivots", ["en", "fr"]), allowed=RTT_SUPPORTED_LANGS,
            field="rtt_perturbation.pivots",
        )
    base_tier = raw.get("base_tier", "better")
    if not isinstance(base_tier, str) or base_tier not in RTT_BASE_TIERS:
        raise ValueError(
            "rtt_perturbation.base_tier must be one of 'better', 'human', 'both' "
            f"(default 'better'), got {base_tier!r}"
        )
    provider = raw.get("provider", RTT_PROVIDER)
    if provider != RTT_PROVIDER:
        raise ValueError(f"rtt_perturbation.provider must be {RTT_PROVIDER!r}, got {provider!r}")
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
    out: dict[str, Any] = {
        "enabled": enabled,
        "base_tier": base_tier,
        "provider": provider,
    }
    if typed:
        ma = raw.get("max_attempts_per_row", RTT_MAX_ATTEMPTS)
        if not _is_int(ma) or int(ma) < 1:
            raise ValueError("rtt_perturbation.max_attempts_per_row must be an integer >= 1")
        out["types"] = _validate_rtt_types(raw.get("types"))
        out["max_attempts_per_row"] = int(ma)
    else:
        out["count"] = int(count)
        out["pivots"] = pivots
        if "max_attempts_per_row" in raw:
            ma = raw.get("max_attempts_per_row")
            if not _is_int(ma) or int(ma) < 1:
                raise ValueError("rtt_perturbation.max_attempts_per_row must be an integer >= 1")
            out["max_attempts_per_row"] = int(ma)
    out.update({
        "min_levenshtein_ratio": float(min_lev),
        "max_levenshtein_ratio": float(max_lev),
        "min_word_length_ratio": float(min_wl),
        "max_word_length_ratio": float(max_wl),
        "seed": int(seed),
    })
    return out


def rtt_type_entries(rcfg: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Normalized typed entries in config order (empty for legacy configs)."""
    types_cfg = rcfg.get("types")
    if isinstance(types_cfg, dict):
        return [(str(name), dict(entry)) for name, entry in types_cfg.items()]
    return []


def _slot_hops_for_type(
    type_name: str, entry: dict[str, Any], *, rseed: int, doc_id: str,
) -> list[int]:
    hops = entry.get("hops")
    count = int(entry.get("count", 0))
    if isinstance(hops, dict):
        out: list[int] = []
        for h in sorted(hops, key=int):
            out.extend([int(h)] * int(hops[h]))
        return out[:count] if len(out) >= count else out
    allowed = sorted(int(h) for h in (hops or []))
    if not allowed or count <= 0:
        return []
    if len(allowed) == 1:
        return [allowed[0]] * count
    rng = random.Random(f"{rseed}:rtt:hops:{type_name}:{entry.get('type')}:{doc_id}")
    return [int(rng.choice(allowed)) for _ in range(count)]


def plan_rtt_slots(rcfg: dict[str, Any], doc_id: str) -> list[dict[str, Any]]:
    """Deterministic per-document typed slot plan from normalized typed config.

    Returns slots in config-type order with a global ``slot_index`` and per-type slot index. Each
    slot is ``{type_name, rtt_type, hops, slot_index, type_slot}``. Legacy configs return [].
    """
    slots: list[dict[str, Any]] = []
    slot_index = 0
    rseed = int(rcfg.get("seed", 13))
    for type_name, entry in rtt_type_entries(rcfg):
        if not entry.get("enabled", True):
            continue
        count = int(entry.get("count", 0))
        if count <= 0:
            continue
        hs = _slot_hops_for_type(type_name, entry, rseed=rseed, doc_id=doc_id)
        if len(hs) != count:
            raise ValueError(
                f"rtt type {type_name!r} slot hop plan length {len(hs)} != count {count}"
            )
        for local_idx, h in enumerate(hs):
            slots.append({
                "type_name": type_name,
                "rtt_type": str(entry["type"]),
                "hops": int(h),
                "slot_index": slot_index,
                "type_slot": local_idx,
            })
            slot_index += 1
    return slots


def rtt_typed_requested_per_doc(rcfg: dict[str, Any]) -> int:
    return sum(
        int(entry.get("count", 0))
        for _name, entry in rtt_type_entries(rcfg)
        if entry.get("enabled", True)
    )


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
        return self.model_version(source_lang, target_lang) is not None

    def model_version(self, source_lang: str, target_lang: str) -> str | None:
        versions = self.installed_versions()
        direct = versions.get(f"{source_lang}->{target_lang}")
        if direct:
            return direct
        # Argos returns a CompositeTranslation for a non-English pair when a->en and en->b are
        # installed; expose a deterministic non-empty version descriptor containing both legs.
        if source_lang != "en" and target_lang != "en" and source_lang != target_lang:
            va = versions.get(f"{source_lang}->en")
            vb = versions.get(f"en->{target_lang}")
            if va and vb:
                return f"composite:{source_lang}->en@{va}+en->{target_lang}@{vb}"
        return None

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


def _direct_translation_available(translator: Any, source_lang: str, target_lang: str) -> bool:
    """Direct installed direction check used by legacy (non-typed) RTT configs."""
    installed = getattr(translator, "installed_versions", None)
    if callable(installed):
        try:
            vers = installed()
        except Exception:  # noqa: BLE001
            return False
        if isinstance(vers, dict):
            return bool(vers.get(f"{source_lang}->{target_lang}"))
    is_avail = getattr(translator, "is_available", None)
    return bool(is_avail(source_lang, target_lang)) if callable(is_avail) else False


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
    max_attempts: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate pending-audit round-trip-translation negative rows (local Argos).

    Legacy configs (no ``types``) generate exactly the historical single-round rows/schema.
    Typed configs support ``single_round``, ``multi_hop`` and ``low_resource`` entries with
    per-document type/hop quotas, multi-hop pivot chains and composite Argos descriptors.
    """
    rcfg = validate_rtt_config(cfg.get("rtt_perturbation", DEFAULT_RTT_CONFIG), config_seed=seed)
    typed = "types" in rcfg
    entries = rtt_type_entries(rcfg)
    enabled = bool(rcfg["enabled"])
    if typed:
        count = rtt_typed_requested_per_doc(rcfg)
        active = enabled and count > 0
        pivots: list[str] = []
        for _name, entry in entries:
            for p in entry.get("pivots") or []:
                if p not in pivots:
                    pivots.append(p)
        effective_max_attempts = (
            int(max_attempts) if max_attempts is not None
            else int(rcfg.get("max_attempts_per_row", RTT_MAX_ATTEMPTS))
        )
    else:
        count = int(rcfg["count"])
        active = enabled and count > 0
        pivots = list(rcfg["pivots"])
        effective_max_attempts = (
            int(max_attempts) if max_attempts is not None
            else int(rcfg.get("max_attempts_per_row", RTT_MAX_ATTEMPTS))
        )
    provider = rcfg["provider"]
    base_tier = rcfg["base_tier"]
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
    if typed:
        info.update({
            "max_attempts_per_row": effective_max_attempts,
            "by_type": {}, "by_hops": {}, "by_pivot_chain": {},
            "type_stats": {}, "hop_stats": {},
        })
    if not active:
        if not enabled:
            info["note"] = (
                "rtt_perturbation disabled/zero: 0 RTT rows generated, no local Argos calls."
            )
        else:
            info["note"] = (
                "rtt_perturbation count=0: 0 RTT rows generated, no local Argos calls."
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

    for doc_plan in docs_plan:
        aid = str(doc_plan["anchor_id"])
        lang = str(doc_plan["lang"])
        did = str(doc_plan["doc_id"])
        bases = list(doc_plan["bases"])
        if typed:
            slots = plan_rtt_slots(rcfg, did)
            requested_doc = len(slots)
        else:
            slots = [{
                "type_name": "legacy", "rtt_type": None, "hops": 1,
                "slot_index": s, "type_slot": s,
            } for s in range(count)]
            requested_doc = count
        doc_stats: dict[str, Any] = {
            "anchor_id": aid, "lang": lang, "base_record_ids": [str(b["record_id"]) for b in bases],
            "requested": requested_doc, "generated": 0, "shortfall": 0,
            "attempts_total": 0, "skip_counts": {}, "pivot_counts": {},
            "record_ids": [], "eligible_sentence_counts": {}, "pivots_available": {},
        }
        doc_skip: Counter = Counter()
        doc_pivots: Counter = Counter()
        doc_chains: Counter = Counter()
        doc_attempts = 0
        doc_rows: list[dict[str, Any]] = []
        doc_type_detail: dict[str, dict[str, Any]] = {}
        doc_hop_detail: dict[str, dict[str, Any]] = {}
        if typed:
            for slot in slots:
                kt, kh = str(slot["rtt_type"]), str(slot["hops"])
                if kt not in doc_type_detail:
                    doc_type_detail[kt] = {
                        "requested": 0, "generated": 0, "shortfall": 0,
                        "attempts_total": 0, "skip_counts": {},
                    }
                if kh not in doc_hop_detail:
                    doc_hop_detail[kh] = {
                        "requested": 0, "generated": 0, "shortfall": 0,
                        "attempts_total": 0, "skip_counts": {},
                    }
                doc_type_detail[kt]["requested"] += 1
                doc_hop_detail[kh]["requested"] += 1

        def _record_attempt(
            slot: dict[str, Any], _typed: bool = typed,
            _by_type: dict[str, dict[str, Any]] = doc_type_detail,
            _by_hops: dict[str, dict[str, Any]] = doc_hop_detail,
        ) -> None:
            nonlocal doc_attempts
            doc_attempts += 1
            if _typed:
                kt, kh = str(slot["rtt_type"]), str(slot["hops"])
                _by_type[kt]["attempts_total"] += 1
                _by_hops[kh]["attempts_total"] += 1

        def _record_skip(
            slot: dict[str, Any], reason: str, _typed: bool = typed,
            _skip: Counter = doc_skip,
            _by_type: dict[str, dict[str, Any]] = doc_type_detail,
            _by_hops: dict[str, dict[str, Any]] = doc_hop_detail,
        ) -> None:
            _skip[reason] += 1
            if _typed:
                kt, kh = str(slot["rtt_type"]), str(slot["hops"])
                for det in (_by_type[kt], _by_hops[kh]):
                    det["skip_counts"][reason] = int(det["skip_counts"].get(reason, 0)) + 1

        for b in bases:
            doc_stats["eligible_sentence_counts"][str(b["record_id"])] = len(
                eligible_rtt_sentences(str(b["candidate_text"]), used_spans_by_base.get(str(b["record_id"])))
            )
            doc_stats["pivots_available"][str(b["record_id"])] = [
                p for p in pivots
                if p != lang and (
                    _direct_translation_available(translator, lang, p)
                    and _direct_translation_available(translator, p, lang)
                    if not typed else
                    translator.is_available(lang, p) and translator.is_available(p, lang)
                )
            ]

        for slot in slots:
            slot_idx = int(slot["slot_index"])
            base = bases[slot_idx % len(bases)]
            bid = str(base["record_id"])
            base_text = str(base["candidate_text"])
            tier = str(base["base_tier"])
            rtt_type: str | None = None
            hops = 1
            chain: list[str] = []
            hop_dirs: list[str] = []
            if not typed:
                # Historical legacy single-round pivot/sentence/seed behavior (byte-compatible).
                valid_pivots = [
                    p for p in pivots
                    if p != lang and _direct_translation_available(translator, lang, p)
                    and _direct_translation_available(translator, p, lang)
                ]
                if not valid_pivots:
                    doc_attempts += 1
                    doc_skip["no_available_pivot"] += 1
                    continue
                pivot_rng = random.Random(f"{rseed}:rtt:pivot:{bid}:slot{slot_idx}")
                pivot = pivot_rng.choice(sorted(valid_pivots))
                chain = [pivot]
                hops = 1
                hop_dirs = [f"{lang}->{pivot}", f"{pivot}->{lang}"]
                sent_order = eligible_rtt_sentences(base_text, used_spans_by_base.get(bid))
                if not sent_order:
                    doc_attempts += 1
                    doc_skip["no_eligible_sentence"] += 1
                    continue
                rng = random.Random(f"{rseed}:rtt:{bid}:slot{slot_idx}:sentences")
                rng.shuffle(sent_order)
            else:
                rtt_type = str(slot["rtt_type"])
                hops = int(slot["hops"])
                entry = rcfg["types"][str(slot["type_name"])]
                entry_pivots = [str(p) for p in entry["pivots"]]
                if rtt_type in ("single_round", "low_resource"):
                    valid_pivots = [
                        p for p in entry_pivots
                        if p != lang and translator.is_available(lang, p) and translator.is_available(p, lang)
                    ]
                    if not valid_pivots:
                        _record_attempt(slot)
                        _record_skip(slot, "no_available_pivot")
                        continue
                    chain_rng = random.Random(
                        f"{rseed}:rtt:pivot:{slot['type_name']}:{rtt_type}:{bid}:slot{slot_idx}"
                    )
                    pivot = chain_rng.choice(sorted(valid_pivots))
                    chain = [pivot]
                    hop_dirs = [f"{lang}->{pivot}", f"{pivot}->{lang}"]
                else:
                    pool = sorted({p for p in entry_pivots if p != lang})
                    if len(pool) < hops:
                        _record_attempt(slot)
                        _record_skip(slot, "no_available_chain")
                        continue
                    valid_chains: list[tuple[str, ...]] = []
                    for combo in itertools.permutations(pool, hops):
                        seq_langs = [lang, *combo, lang]
                        if all(
                            translator.is_available(seq_langs[k], seq_langs[k + 1])
                            for k in range(len(seq_langs) - 1)
                        ):
                            valid_chains.append(combo)
                    if not valid_chains:
                        _record_attempt(slot)
                        _record_skip(slot, "no_available_chain")
                        continue
                    chain_rng = random.Random(
                        f"{rseed}:rtt:chain:{slot['type_name']}:{rtt_type}:{bid}:"
                        f"slot{slot_idx}:hops{hops}"
                    )
                    chain = list(chain_rng.choice(valid_chains))
                    hop_dirs = (
                        [f"{lang}->{chain[0]}"]
                        + [f"{chain[k]}->{chain[k + 1]}" for k in range(len(chain) - 1)]
                        + [f"{chain[-1]}->{lang}"]
                    )
                sent_order = eligible_rtt_sentences(base_text, used_spans_by_base.get(bid))
                if not sent_order:
                    _record_attempt(slot)
                    _record_skip(slot, "no_eligible_sentence")
                    continue
                sent_rng = random.Random(f"{rseed}:rtt:{rtt_type}:{bid}:slot{slot_idx}:sentences")
                sent_rng.shuffle(sent_order)

            leg_pairs: list[tuple[str, str]] = []
            for dkey in hop_dirs:
                src_l, _, tgt_l = dkey.partition("->")
                leg_pairs.append((src_l, tgt_l))
            accepted_row: dict[str, Any] | None = None
            for attempt_idx, sent in enumerate(sent_order[:max(1, effective_max_attempts)]):
                source_sentence = str(sent.text)
                seg_start, seg_end = int(sent.start), int(sent.end)
                if typed:
                    _record_attempt(slot)
                else:
                    doc_attempts += 1
                reason: str | None = None
                versions: dict[str, str] = {}
                hop_outputs: list[str] = []
                back = ""
                pivot_text = ""
                try:
                    current_piece = source_sentence
                    for leg_idx, (src_l, tgt_l) in enumerate(leg_pairs):
                        out_raw, _leg_hit, leg_ver = _translate_cached(
                            translator, cache, provider, src_l, tgt_l, current_piece
                        )
                        dkey = f"{src_l}->{tgt_l}"
                        versions[dkey] = leg_ver
                        if typed:
                            info["model_versions"].setdefault(dkey, leg_ver)
                        out_piece = str(out_raw).strip()
                        hop_outputs.append(out_piece)
                        if leg_idx < len(leg_pairs) - 1:
                            if not out_piece or "\n" in out_piece or "\r" in out_piece:
                                reason = "invalid_pivot_output"
                                break
                            current_piece = out_piece
                        else:
                            back = out_piece
                            pivot_text = hop_outputs[0]
                except RttProviderError as exc:
                    raise exc
                first_pivot = chain[0]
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
                    if typed:
                        _record_skip(slot, reason)
                    else:
                        doc_skip[reason] += 1
                    continue
                in_words, out_words, wlr = _word_length_roundtrip(source_sentence, back)
                ratio = _levenshtein_roundtrip(source_sentence, back)
                sim = _similarity_roundtrip(source_sentence, back)
                candidate_text = base_text[:seg_start] + back + base_text[seg_end:]
                seq_by_base[bid] += 1
                seq = seq_by_base[bid]
                rid = f"{aid}:{lang}:{tier}:rtt_{seq}_{first_pivot}"
                if not typed:
                    rtt_block = {
                        "source_sentence": source_sentence,
                        "pivot_text": pivot_text,
                        "back_translated_sentence": back,
                        "segment_start": seg_start,
                        "segment_end": seg_end,
                        "pivot": first_pivot,
                        "provider": provider,
                        "models": dict(sorted(versions.items())),
                        "levenshtein_ratio": ratio,
                        "similarity": sim,
                        "word_length_ratio": wlr,
                        "input_words": in_words,
                        "output_words": out_words,
                        "attempt": int(attempt_idx),
                    }
                    prov_block = {
                        "generator": "rtt", "provider": provider,
                        "models": dict(sorted(versions.items())),
                        "pivots": [first_pivot],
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
                    }
                    note_text = (
                        "Round-trip translation negative (local Argos Translate: target sentence -> pivot -> target). "
                        "RTT changes carry no typed MQM error labels or scores; pending independent audit — "
                        "NOT gold_by_construction."
                    )
                else:
                    rtt_block = {
                        "source_sentence": source_sentence,
                        "pivot_text": pivot_text,
                        "back_translated_sentence": back,
                        "segment_start": seg_start,
                        "segment_end": seg_end,
                        "pivot": first_pivot,
                        "rtt_type": rtt_type,
                        "hops": hops,
                        "pivot_chain": list(chain),
                        "hop_directions": list(hop_dirs),
                        "hop_outputs": list(hop_outputs),
                        "provider": provider,
                        "models": dict(sorted(versions.items())),
                        "levenshtein_ratio": ratio,
                        "similarity": sim,
                        "word_length_ratio": wlr,
                        "input_words": in_words,
                        "output_words": out_words,
                        "attempt": int(attempt_idx),
                    }
                    prov_block = {
                        "generator": "rtt", "provider": provider,
                        "rtt_type": rtt_type, "hops": hops,
                        "pivot_chain": list(chain), "pivots": list(chain),
                        "hop_directions": list(hop_dirs),
                        "hop_outputs": list(hop_outputs),
                        "models": dict(sorted(versions.items())),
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
                            "Local round-trip translation negative (typed RTT chain); exact segment replay from "
                            "base_text; pending audit (no typed gold error labels)."
                        ),
                    }
                    note_text = (
                        f"Typed round-trip translation negative (rtt_type={rtt_type}, hops={hops}, pivot_chain="
                        f"{'->'.join(chain)}; local Argos). RTT changes carry no typed MQM error labels or scores; "
                        "pending independent audit — NOT gold_by_construction."
                    )
                row = {
                    **_article_fields_from_base(base),
                    "record_id": rid,
                    "candidate_kind": "rtt_perturbed", "group": "negative_rtt",
                    "negative_family": "rtt",
                    "role": "perturbed", "base_tier": tier,
                    "perturbation": f"rtt_{first_pivot}", "perturbation_ops": [f"rtt_{first_pivot}"],
                    "n_injected_errors": None, "complexity": "rtt",
                    "candidate_text": candidate_text, "base_text": base_text,
                    "base_record_id": bid,
                    "annotations": {
                        "label_status": RTT_LABEL_STATUS,
                        "errors": [],
                        "scores": None,
                        "note": note_text,
                        "rtt": rtt_block,
                    },
                    "provenance": prov_block,
                    "schema_version": RTT_SCHEMA_VERSION,
                }
                accepted_row = row
                seen_texts_by_base[bid].add(candidate_text)
                used_spans_by_base.setdefault(bid, []).append((seg_start, seg_end))
                if typed:
                    kt, kh = str(rtt_type), str(hops)
                    doc_type_detail[kt]["generated"] += 1
                    doc_hop_detail[kh]["generated"] += 1
                    doc_chains["->".join(chain)] += 1
                break
            if accepted_row is None:
                continue
            rows_out.append(accepted_row)
            doc_rows.append(accepted_row)
            doc_pivots[str(chain[0])] += 1

        doc_stats["generated"] = len(doc_rows)
        doc_stats["shortfall"] = max(0, requested_doc - len(doc_rows))
        doc_stats["attempts_total"] = doc_attempts
        doc_stats["skip_counts"] = dict(sorted(doc_skip.items()))
        doc_stats["pivot_counts"] = dict(sorted(doc_pivots.items()))
        doc_stats["record_ids"] = [str(r["record_id"]) for r in doc_rows]
        if typed:
            for dets in (doc_type_detail, doc_hop_detail):
                for det in dets.values():
                    det["shortfall"] = max(0, int(det["requested"]) - int(det["generated"]))
                    det["skip_counts"] = dict(sorted(det["skip_counts"].items()))
            doc_stats["by_type"] = dict(sorted(doc_type_detail.items()))
            doc_stats["by_hops"] = {
                k: doc_hop_detail[k] for k in sorted(doc_hop_detail, key=int)
            }
            doc_stats["pivot_chain_counts"] = dict(sorted(doc_chains.items()))
        info["per_doc"][did] = doc_stats
        if doc_rows:
            info["docs_covered"] += 1

    info["total_generated"] = len(rows_out)
    info["total_requested"] = sum(int(st.get("requested", 0)) for st in info["per_doc"].values())
    info["total_shortfall"] = max(0, info["total_requested"] - info["total_generated"])
    info["attempts_total"] = sum(int(st.get("attempts_total", 0)) for st in info["per_doc"].values())

    by_pivot: Counter = Counter()
    by_lang: Counter = Counter()
    by_tier: Counter = Counter()
    by_type: Counter = Counter()
    by_hops_c: Counter = Counter()
    by_chain_c: Counter = Counter()
    agg_skip: Counter = Counter()
    type_stats: dict[str, dict[str, Any]] = {}
    hop_stats: dict[str, dict[str, Any]] = {}
    for r in rows_out:
        rblk = (r.get("annotations") or {}).get("rtt") or {}
        by_pivot[str(rblk.get("pivot"))] += 1
        by_lang[str(r.get("lang"))] += 1
        by_tier[str(r.get("base_tier"))] += 1
        if typed:
            by_type[str(rblk.get("rtt_type"))] += 1
            by_hops_c[str(rblk.get("hops"))] += 1
            by_chain_c["->".join(str(p) for p in (rblk.get("pivot_chain") or []))] += 1
    for st in info["per_doc"].values():
        agg_skip.update({str(k): int(v) for k, v in (st.get("skip_counts") or {}).items()})
        if typed:
            for k, det in (st.get("by_type") or {}).items():
                agg = type_stats.setdefault(k, {
                    "requested": 0, "generated": 0, "shortfall": 0,
                    "attempts_total": 0, "skip_counts": {},
                })
                for f in ("requested", "generated", "shortfall", "attempts_total"):
                    agg[f] += int(det.get(f, 0))
                for sk, sv in (det.get("skip_counts") or {}).items():
                    agg["skip_counts"][sk] = int(agg["skip_counts"].get(sk, 0)) + int(sv)
            for k, det in (st.get("by_hops") or {}).items():
                agg = hop_stats.setdefault(k, {
                    "requested": 0, "generated": 0, "shortfall": 0,
                    "attempts_total": 0, "skip_counts": {},
                })
                for f in ("requested", "generated", "shortfall", "attempts_total"):
                    agg[f] += int(det.get(f, 0))
                for sk, sv in (det.get("skip_counts") or {}).items():
                    agg["skip_counts"][sk] = int(agg["skip_counts"].get(sk, 0)) + int(sv)
    info["skip_counts"] = dict(sorted(agg_skip.items()))
    info["by_pivot"] = dict(sorted(by_pivot.items()))
    info["by_lang"] = dict(sorted(by_lang.items()))
    info["by_base_tier"] = dict(sorted(by_tier.items()))
    if typed:
        info["by_type"] = dict(sorted(by_type.items()))
        info["by_hops"] = dict(sorted(by_hops_c.items(), key=lambda kv: int(kv[0])))
        info["by_pivot_chain"] = dict(sorted(by_chain_c.items()))
        for dets in (type_stats, hop_stats):
            for det in dets.values():
                det["skip_counts"] = dict(sorted(det["skip_counts"].items()))
        info["type_stats"] = dict(sorted(type_stats.items()))
        info["hop_stats"] = {k: hop_stats[k] for k in sorted(hop_stats, key=int)}
    info["model_versions"] = dict(sorted(info["model_versions"].items()))
    info["cache"] = {
        "hits": int(cache.hits), "misses": int(cache.misses),
        "dir": str(cache_dir) if cache_dir else None,
    }
    if not typed:
        info["note"] = (
            "Local round-trip-translation negatives (provider=argos, no API cost): target sentence -> pivot -> target; "
            "filters enforce single-line non-empty back-translation, non-noop, Levenshtein/word-length bounds, script sanity "
            "and per-base candidate-text uniqueness. Rows are pending audit (rtt_generated_pending_audit) with no typed MQM "
            "errors/scores and are never gold_by_construction."
        )
    else:
        info["note"] = (
            "Typed local round-trip-translation negatives (provider=argos, no API cost): typed configurations may use "
            "single_round, multi_hop (2-4 intermediate distinct pivots; chain lang->p1->...->ph->lang) and low_resource "
            "(single hop through curated low-resource pivots); composite non-English Argos directions relay through "
            "installed a->en + en->b packs and are recorded as deterministic composite model descriptors. Filters enforce "
            "single-line non-empty hop outputs, non-noop back-translation, Levenshtein/word-length bounds, script sanity "
            "and per-base candidate-text uniqueness. Rows are pending audit (rtt_generated_pending_audit) with no typed "
            "MQM errors/scores and are never gold_by_construction."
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
