"""Pinned raw, holdout, and aligned CX dump inputs for the token Base."""

import json
import sqlite3
import tarfile
from collections import Counter
from contextlib import closing
from functools import partial
from hashlib import sha256
from pathlib import Path

from . import pairwise_wikimedia as cx
from .pairwise_adapters import SEGMENT_SOURCES, Unit, blocks_text, clean, clean_lines, excluded_file, normalize_file, pairs_for
from .pairwise_final_leakage import MAX_HOLDOUT_LINE, _content, _work
from .pairwise_final_pipeline import pinned_json
from .pairwise_negatives import StageError, fingerprint
from .pairwise_pipeline import KINDS, PROFILE_DEFAULTS, load_config, verify
from .pairwise_profile import json_rows, parquet_rows
from .pairwise_token_lengths import BOUNDS, counts, load_tokenizer, split_aligned

SOURCES = (*sorted(KINDS - {"wmt24pp"}), cx.SOURCE)
CX_ALIGNMENT = "cx_dump_direct_paired_section"
CX_ROLES = ("original_source", "cx_user_target")
SCOPES = {"multi_eurlex_dev_test", "opus100_test", "wmt24pp_all"}
# Pinned dev/test acts contain all translations on one line, up to 34,462,409 bytes.
MULTI_EURLEX_HOLDOUT_LINE_BYTES = 64 * 1024 * 1024
TRAIN_LIMITS = {
    "rows_per_file", "parquet_row_groups", "parquet_batch_size", "par3_human_versions_per_row", "json_line_bytes",
}


def _keys(value, keys, label):
    if not isinstance(value, dict) or value.keys() != set(keys.split()):
        raise StageError(f"invalid {label} settings")


def _pin(value, label):
    if not cx._sha(value):
        raise StageError(f"{label} requires a non-null exact SHA-256 pin")


def config_settings(path):
    payload = path.read_bytes()
    config = cx._load(payload)
    _keys(config, "schema raw wikimedia holdout tokenizer selection out", "token Base")
    if config["schema"] != "seven-source-token-base-v1":
        raise StageError("unknown token Base config schema")
    _keys(config["raw"], "root inventory_file inventory_sha256 scan", "raw")
    _keys(config["wikimedia"], "dump_dir index_file capture_file capture_sha256", "Wikimedia")
    _keys(config["holdout"], "file sha256", "external holdout")
    _keys(config["tokenizer"], "snapshot revision sha256 package_version", "tokenizer")
    selection_keys = "targets max_bundles_per_source surplus_shorts_per_source"
    if isinstance(config["selection"], dict) and "packing_targets" in config["selection"]:
        selection_keys += " packing_targets"
        if "min_long_bundles_per_source" in config["selection"]:
            selection_keys += " min_long_bundles_per_source"
        packing = config["selection"]["packing_targets"]
        _keys(packing, "medium long", "packing targets")
        for name, values in packing.items():
            lo, hi = BOUNDS[name]
            if (not isinstance(values, list) or not values
                    or any(type(n) is not int or not lo <= n <= hi for n in values)
                    or values != sorted(set(values))):
                raise StageError(f"invalid {name} packing targets")
    _keys(config["selection"], selection_keys, "selection")
    raw, wiki, hold = (config[key] for key in ("raw", "wikimedia", "holdout"))
    _pin(wiki["capture_sha256"], "Wikimedia dump capture")
    _pin(hold["sha256"], "external holdout")
    _pin(raw["inventory_sha256"], "original raw inventory")
    if (not isinstance(raw["scan"], dict) or raw["scan"].keys() != TRAIN_LIMITS
            or any(type(n) is not int or n <= 0 for n in raw["scan"].values())):
        raise StageError("raw scan requires positive limits for every training parser setting")
    select = config["selection"]
    targets = select["targets"]
    caps = select["max_bundles_per_source"]
    cap_limit = 4000 if "packing_targets" in select else 2000
    if (not isinstance(targets, dict) or targets.keys() != BOUNDS.keys()
            or any(type(n) is not int or not 0 <= n <= 10000 for n in targets.values()) or not sum(targets.values())
            or not isinstance(caps, dict) or caps.keys() != {"medium", "long"}
            or any(type(n) is not int or not 0 <= n <= cap_limit for n in caps.values())
            or type(select["surplus_shorts_per_source"]) is not int or not 0 <= select["surplus_shorts_per_source"] <= 200000):
        raise StageError("invalid token Base targets or bundle limits")
    floor = select.get("min_long_bundles_per_source", 0)
    if type(floor) is not int or not 0 <= floor <= caps["long"]:
        raise StageError("invalid long bundle floor: must be between zero and the long bundle cap")
    return config, sha256(payload).hexdigest()


def wikipedia_inputs(settings):
    capture = cx._load(pinned_json(Path(settings["capture_file"]), settings["capture_sha256"]))
    _keys(capture, "release index_sha256 dumps", "Wikimedia dump capture (not candidates)")
    inventory = cx.parse_inventory(capture["release"], pinned_json(Path(settings["index_file"]), capture["index_sha256"]))
    if (not isinstance(capture["dumps"], dict) or capture["dumps"].keys() != inventory.sizes.keys()
            or not all(cx._sha(value) for value in capture["dumps"].values())):
        raise StageError("Wikimedia capture pins must cover every inventoried local dump")
    dumps = [(Path(settings["dump_dir"]) / name, cx.DumpPin(inventory.release, name, size, capture["dumps"][name]))
             for name, size in inventory.sizes.items()]
    return inventory, dumps


def tokenizer_input(config):
    settings = config["tokenizer"]
    return load_tokenizer(Path(settings["snapshot"]), settings["revision"], settings["sha256"], settings["package_version"])


def original_inputs(settings):
    path = Path(settings["inventory_file"])
    pin = settings["inventory_sha256"]
    cx._load(pinned_json(path, pin))
    _, _, files = load_config(path)
    pinned_json(path, pin)
    kinds = {file.kind for file in files if not excluded_file(file)}
    if kinds != set(SOURCES) - {cx.SOURCE}:
        raise StageError("raw inventory must cover exactly the six original training sources")
    if any(excluded_file(file) and file.kind not in {"wmt24pp", "opus100"} for file in files):
        raise StageError("raw inventory contains additional holdout objects outside the declared policy")
    if not any(file.kind == "wmt24pp" for file in files) or not any(file.kind == "opus100" and file.holdout for file in files):
        raise StageError("raw inventory must include WMT24++ and OPUS-100 test holdouts")
    root = Path(settings["root"])
    local = []
    for file in files:
        state, digest = verify(file, file.local(root))
        if state != "verified":
            raise StageError(f"pinned original raw input {state}: {file.repo}/{file.path}")
        local.append(file.metadata() | {"sha256": digest})
    return files, root, local


def pinned_holdouts(graph, settings):
    path, expected = Path(settings["file"]), settings["sha256"]
    if path.is_symlink() or not path.is_file():
        raise StageError("external holdout inventory must be a regular local file")
    digest, tallies = sha256(), Counter()
    with path.open("rb") as src:
        for i, line in enumerate(iter(lambda: src.readline(MAX_HOLDOUT_LINE + 1), b""), 1):
            if len(line) > MAX_HOLDOUT_LINE:
                raise StageError("oversized external holdout row")
            digest.update(line)
            entry = cx._load(line)
            if (not isinstance(entry, dict) or entry.keys() - {"scope", "work_keys", "sides"}
                    or entry.get("scope") not in SCOPES):
                raise StageError("invalid external holdout entry; candidate artifacts are not holdout evidence")
            keys = entry.get("work_keys", [])
            if not isinstance(keys, list):
                raise StageError("external holdout work_keys must be an array")
            aliases = _work(keys)
            if "sides" in entry:
                aliases.update(_content(entry["sides"]))
            if not aliases:
                raise StageError("external holdout lacks a comparable identity")
            graph._link(f"external-holdout:{i}", aliases, protected=True)
            tallies[entry["scope"]] += 1
    if digest.hexdigest() != expected or tallies.keys() != SCOPES:
        raise StageError("external holdout SHA-256 or required-scope coverage differs")
    return {"sha256": expected, "rows_by_scope": dict(tallies)}


def sides_for(langs, roles, texts):
    return [{"language": lang, "role": role, "text": text}
            for lang, role, text in zip(langs, roles, texts, strict=True)]


def _held_pair(langs, texts):
    cleaned = tuple(map(clean, texts))
    return _content(sides_for(langs, ("holdout", "holdout"), cleaned)) if all(cleaned) else set()


def raw_holdouts(graph, files, root):
    tallies = Counter()

    def protect(file, scope, location, aliases):
        if aliases:
            graph._link(fingerprint(("raw-holdout", file.metadata(), location)), aliases, protected=True)
            tallies[scope] += 1

    limits = PROFILE_DEFAULTS | {"rows_per_file": 2**31 - 1, "parquet_row_groups": 2**31 - 1, "parquet_batch_size": 256}
    for file in files:
        path = file.local(root)
        if file.kind == "multi_eurlex":
            members = set()
            with tarfile.open(path, "r|gz") as tar:
                for member in tar:
                    name = member.name.removeprefix("./")
                    if name not in {"dev.jsonl", "test.jsonl"} or not member.isfile():
                        continue
                    if name in members:
                        raise StageError("duplicate MultiEURLEX holdout archive member")
                    members.add(name)
                    stream = tar.extractfile(member)
                    if stream is None:
                        raise StageError("cannot read the MultiEURLEX holdout member")
                    with stream:
                        for i, row in json_rows(stream, MULTI_EURLEX_HOLDOUT_LINE_BYTES):
                            if not isinstance(row, dict) or not isinstance(row.get("text"), dict):
                                raise StageError(f"invalid or oversized MultiEURLEX holdout row: {name}:{i + 1}")
                            key = row.get("celex_id")
                            aliases = _work([fingerprint((file.kind, key))]) if isinstance(key, str) and key.strip() else set()
                            for pair in pairs_for(file):
                                aliases.update(_held_pair(pair, (row["text"].get(lang) for lang in pair)))
                            protect(file, "multi_eurlex_dev_test", (name, i), aliases)
            if members != {"dev.jsonl", "test.jsonl"}:
                raise StageError("pinned MultiEURLEX archive lacks dev/test holdout members")
        elif file.kind == "opus100" and file.holdout:
            for location, row in parquet_rows(file, path, limits, columns=("translation",)):
                tr = row.get("translation")
                if not isinstance(tr, dict):
                    raise StageError("invalid OPUS-100 holdout row")
                for pair in pairs_for(file):
                    protect(file, "opus100_test", (location, pair), _held_pair(pair, (tr.get(lang) for lang in pair)))
        elif file.kind == "wmt24pp":
            with path.open("rb") as stream:
                for i, row in json_rows(stream, limits["json_line_bytes"]):
                    if not isinstance(row, dict):
                        raise StageError("invalid WMT24++ holdout row")
                    protect(file, "wmt24pp_all", i, _held_pair(("en", file.config_name), (row.get("source"), row.get("target"))))
    if tallies.keys() != SCOPES:
        raise StageError("incomplete raw holdout scope coverage")
    return dict(tallies)


def _article_chunks(blocks, count_tokens):
    # Each excerpt is trimmed, but its raw line span still includes any trailing blank lines.
    start = 0
    texts = ()
    for i, block in enumerate(blocks):
        if texts:
            previous = blocks[i - 1]
            trial = tuple(
                text + "\n" * (end - begin - prior.count("\n")) + following
                for text, (begin, end), prior, following in zip(
                    texts, previous.spans, previous.texts, block.texts, strict=True
                )
            )
            if max(counts(trial, count_tokens)) <= BOUNDS["long"][1]:
                texts = trial
                continue
            if i - start > 1:
                yield blocks[start:i], texts
        start, texts = i, block.texts
    if len(blocks) - start > 1:
        yield blocks[start:], texts


def _token_merge(count_tokens, langs, roles, evidence, runs, work, detail, *, exclude_span=None, v2=False):
    for blocks in runs:
        if len(blocks) < 2:
            continue
        if v2 and detail["coordinate"] == "raw_line":
            for chunk, fitted in _article_chunks(blocks, count_tokens):
                yield Unit(langs, roles, fitted, "excerpt", evidence, tuple(chunk), work, detail, True)
            continue
        texts = blocks_text(blocks)
        for chunk, fitted, _ in split_aligned(blocks, texts, counts(texts, count_tokens), count_tokens,
                                               texts_of=lambda block: block.texts, on_overflow=lambda: None):
            extent = tuple(value for lhs, rhs in zip(chunk[0].spans, chunk[-1].spans, strict=True)
                           for value in (lhs[0], rhs[1]))
            if len(chunk) > 1 and extent != exclude_span:
                yield Unit(langs, roles, fitted, "excerpt", evidence, tuple(chunk), work, detail, True)


def original_rows(file, path, limits, count_tokens, receipt, *, v2=False):
    def score(text, _):
        size = count_tokens(text)
        return size if size <= BOUNDS["long"][1] else -1

    merge = partial(_token_merge, count_tokens, v2=v2)
    for location, unit in normalize_file(file, path, limits, receipt, merge, score, v2=v2):
        langs, roles, texts = unit.langs, unit.roles, unit.texts
        work = fingerprint((file.kind, unit.work)) if unit.work is not None else None
        detail = unit.detail or {}
        if v2 and file.kind in SEGMENT_SOURCES:
            work = fingerprint((file.kind, "raw_row", file.repo, file.revision, file.path, location))
            detail = detail | {"work_scope": "raw_row"}
        provenance = {"repo": file.repo, "revision": file.revision, "path": file.path, "raw_location": location,
                      "work_fingerprint": work, "source_detail": detail,
                      "constituents": [block.metadata() for block in unit.constituents]}
        yield file.kind, sides_for(langs, roles, texts), unit.origin, unit.evidence, provenance, unit.merged, [
            sides_for(langs, roles, block.texts) for block in unit.constituents
        ]


def wikipedia_sections(source, scratch, receipt, *, v2=False):
    inventory, dumps = source
    with cx._scratch(scratch) as path, closing(sqlite3.connect(path)) as db:
        db.executescript("PRAGMA cache_size=-8192; PRAGMA journal_mode=OFF; PRAGMA temp_store=FILE;")
        pins = cx._stage_dumps(db, inventory, dumps, receipt)
        for lane, tid, group in cx._translation_groups(db, receipt):
            duplicates = Counter(part[1] for part in group)
            work = fingerprint((cx.SOURCE, "cx_translation_id", tid))
            for _, sid, filename, location, payload in group:
                if duplicates[sid] > 1:
                    receipt.add("section_duplicate_id", lane)
                    continue
                record = json.loads(payload)
                texts, engine, status, reason = cx._paired_section(record)
                if reason:
                    receipt.add(reason, lane)
                    continue
                if v2:
                    texts = tuple(clean_lines(record[key]["content"]) for key in ("source", "target"))
                pin = pins[filename]
                provenance = {
                    "repo": cx.DUMP_ROOT, "revision": pin.release, "path": pin.name,
                    "raw_location": [location], "work_fingerprint": work,
                    "source_detail": {
                        "translation_id": tid, "dump_url": pin.url, "dump_sha256": pin.sha256,
                        "dump_size": pin.size, "inventory_sha256": inventory.sha256,
                        "target_editing_origin": "unknown",
                    },
                    "constituents": [{"key": sid, "dump_record": location, "mt_engine": engine, "mt_status": status}],
                }
                receipt.add("paired_dump_section", lane)
                receipt.add(f"section_{status}", lane)
                yield cx.SOURCE, sides_for(lane, CX_ROLES, texts), "segment", CX_ALIGNMENT, provenance, False, []
    receipt.complete = True
