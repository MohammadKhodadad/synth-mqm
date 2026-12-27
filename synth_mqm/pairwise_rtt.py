"""Bounded, offline target-side Argos round trips for the legal pair pilot."""

import hashlib
import json
import os
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import version
from pathlib import Path
from random import Random

from .argos_models import MINISBD
from .rtt_perturb import (
    ArgosTranslator,
    _language_sanity,
    _levenshtein_roundtrip,
    _splice_segments,
    _word_length_roundtrip,
    eligible_rtt_sentences,
)

PIVOT = "en"
ASSET_FILES = {
    "metadata.json", "sentencepiece.model", "bpe.model", "model/model.bin",
    "model/shared_vocabulary.txt", "model/shared_vocabulary.json", "model/config.json",
}


def pinned_splitter(lang):
    """Argos uses the generic zh package code for its verified Simplified Chinese splitter."""
    return MINISBD.get("zh-hans" if lang == "zh" else lang)


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _pack_assets(packages, directions):
    found = {}
    for directory in sorted(packages.iterdir()):
        if not directory.is_dir():
            continue
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        direction = f"{metadata.get('from_code')}->{metadata.get('to_code')}"
        if direction not in directions:
            continue
        if direction in found:
            raise ValueError("duplicate Argos direction")
        found[direction] = {name: file_digest(directory / name) for name in sorted(ASSET_FILES)
                            if (directory / name).is_file()}
    if found.keys() != directions:
        raise ValueError("missing Argos direction")
    return found


class LocalRtt:
    """All assets must be provisioned before the process starts; no downloads."""

    def __init__(self, packages, languages):
        self.lanes = {}
        self.identity = {"provider": "argos", "pivot": PIVOT, "lanes": self.lanes}
        self.translator = None
        if packages is None or not packages.is_dir():
            self.lanes.update({lang: {"status": "missing_packages_directory"} for lang in languages})
            return
        try:
            with Path(os.devnull).open("w") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
                self.translator = ArgosTranslator(packages_dir=packages)
                versions = self.translator.installed_versions()
                from argostranslate import settings

                self.identity["runtime_settings"] = {key: getattr(settings, key) for key in
                                                     ("device", "inter_threads", "intra_threads", "compute_type")} | {
                    "beam_size": max(1, settings.beam_size),
                    "max_batch_size": settings.batch_size,
                }
            self.identity["runtime"] = {name: version(name) for name in
                                        ("argostranslate", "minisbd", "ctranslate2", "onnxruntime", "sentencepiece")}
        except Exception:  # noqa: BLE001 — backend errors can contain input or local paths
            self.lanes.update({lang: {"status": "backend_unavailable"} for lang in languages})
            return
        digests = {}
        for lang in languages:
            directions = {f"{lang}->{PIVOT}", f"{PIVOT}->{lang}"}
            if any(not versions.get(direction) for direction in directions):
                self.lanes[lang] = {"status": "missing_direct_pack"}
                continue
            try:
                with Path(os.devnull).open("w") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
                    self.translator.prepare(packages, {lang, PIVOT}, offline=True)
                    direct = self.translator._installed_package_translations()
                assets = _pack_assets(packages, directions)
                splitters = {}
                for direction in sorted(directions):
                    path = Path(direct[direction.replace("->", "-")].sentencizer.lang)
                    if not path.is_absolute() or not path.is_file():
                        raise ValueError("offline splitter not bound")
                    if path not in digests:
                        digests[path] = file_digest(path)
                    if digests[path] != pinned_splitter(direction.split("->")[0]):
                        raise ValueError("splitter is not the pinned source-language model")
                    splitters[direction] = digests[path]
                self.lanes[lang] = {
                    "status": "ready", "versions": {d: versions[d] for d in sorted(directions)},
                    "packs": assets, "splitters": splitters,
                }
            except Exception:  # noqa: BLE001 — report only a closed status, never exception strings
                self.lanes[lang] = {"status": "invalid_pack_or_splitter"}

    def status(self, lang):
        return self.lanes[lang]["status"]

    def translate(self, source, target, text):
        with Path(os.devnull).open("w") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
            return self.translator.translate(source, target, text)


def render_rtt(text, lang, backend, options, seed):
    """Require multiple distinct, changed sentences; never relabel output as audited."""
    status = backend.status(lang)
    if status != "ready":
        return {"status": "unsupported", "reason": status}
    # The approved Base flattened legal paragraphs. Distinct sentences are available;
    # distinct paragraphs and the old typed multi-hop policy are not emulated here.
    candidates = sorted(eligible_rtt_sentences(text), key=lambda s: s.start)
    rng = Random(seed)
    rng.shuffle(candidates)
    low, high = options["segments"]
    if len(candidates) < low:
        return {"status": "no_candidate", "reason": "too_few_distinct_sentences"}
    goal = min(high, max(low, round(options["sentence_fraction"] * len(candidates))))
    replacements = []
    attempts = 0
    rejected = 0
    for s in candidates[:options["max_attempts"]]:
        attempts += 1
        try:
            pivot = backend.translate(lang, PIVOT, s.text).strip()
            if not _language_sanity(pivot, PIVOT) or _comparison(pivot) == _comparison(s.text):
                rejected += 1
                continue
            target = backend.translate(PIVOT, lang, pivot).strip()
        except Exception:  # noqa: BLE001 — a failed attempt changes which segment would be selected
            return {"status": "backend_error", "reason": "translation_failed",
                    "rtt": {"attempted": attempts, "rejected": rejected, "provider_errors": 1,
                            "accepted_segments": len(replacements), "target_segments": goal}}
        if (not _language_sanity(target, lang) or _comparison(target) in {_comparison(s.text), _comparison(pivot)}
                or len(target) > len(s.text) * 3):
            rejected += 1
            continue
        distance = _levenshtein_roundtrip(s.text, target)
        _, _, ratio = _word_length_roundtrip(s.text, target)
        if not (options["edit_ratio"][0] <= distance <= options["edit_ratio"][1]
                and options["word_length_ratio"][0] <= ratio <= options["word_length_ratio"][1]):
            rejected += 1
            continue
        replacements.append((s.start, s.end, target))
        if len(replacements) == goal:
            break
    summary = {"attempted": attempts, "rejected": rejected, "provider_errors": 0,
               "accepted_segments": len(replacements), "target_segments": goal}
    if len(replacements) < low:
        return {"status": "no_candidate", "reason": "too_few_accepted_translations", "rtt": summary}
    candidate, edits = _splice_segments(text, replacements)
    return {"status": "generated", "text": candidate, "edits": edits, "rtt": summary}


def _comparison(text):
    # For RTT, a case/punctuation-only round trip is not a substantial replacement.
    return "".join(char for char in text.casefold() if char.isalnum())
