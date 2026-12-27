"""Bounded, offline metadata profiling for the pairwise acquisition milestone."""

import json
import re
import tarfile
from collections import Counter, defaultdict
from itertools import combinations, islice
from unicodedata import normalize

from .pairwise_pipeline import verify

ENGLISH_WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
LONG_THRESHOLDS = (1000, 3000)
ARCHIVE_SPLITS = {"train.jsonl": "train", "dev.jsonl": "validation", "test.jsonl": "test"}
PARQUET_COLUMNS = {
    "par3": ("source_lang", "target_lang", "source", "human_translations"),
    "dochplt": ("src_doc", "tgt_doc", "alignment", "lang_pair"),
}
LIMITATIONS = {
    "multi_eurlex": "Same CELEX co-versions, not a proven direction, identical amendment version, or clause alignment.",
    "par3": "Non-English source to English human alternatives; list slots do not identify editions or permit joins. "
            "Do not interpret the zh stratum as contemporary Mandarin.",
    "dochplt": "Web pages with released links, not parallel throughout. Page order is not original-language direction.",
    "un_pc": "Translation rows lack document keys; cannot reconstruct UN documents or infer direction.",
    "scielo": "Translation rows lack article keys; cannot reconstruct articles or infer direction.",
    "opus100": "Translation rows are segments, not documents; origin, rights, direction and adequacy are unverified.",
    "wmt24pp": "All locales and document groups are held out. Released groups are not necessarily whole works, "
               "and no locale joins are performed.",
}


def clean(value):
    return " ".join(value.split()) if isinstance(value, str) else ""


def measures(text, lang):
    result = {"characters": len(text)}
    if lang == "en":
        result["english_words"] = sum(1 for _ in ENGLISH_WORD.finditer(normalize("NFC", text)))
    return result


class Stats:
    def __init__(self, split, holdout, unit, langs, roles, limits, candidate_rule="nonempty_segment"):
        self.limits = limits
        self.data = {
            "split": split, "holdout": holdout, "unit": unit, "languages": list(langs), "roles": list(roles),
            "candidate_rule": candidate_rule, "units_seen": 0, "clean_units": 0, "pilot_english_length_units": 0,
            "qualifying_candidates": 0, "candidate_locations": [], "lengths": {lang: {} for lang in langs},
            "english_word_thresholds": {
                str(words): {"clean_units_at_or_above": 0, "qualifying_candidates": 0, "candidate_locations": []}
                for words in LONG_THRESHOLDS
            } if "en" in langs else {},
        }

    def observe(self, texts, location, eligible=True):
        lengths = [measures(text, lang) if text else None for lang, text in zip(self.data["languages"], texts, strict=True)]
        self.observe_lengths(lengths, location, eligible)
        return lengths

    def observe_lengths(self, lengths, location, eligible=True):
        data = self.data
        data["units_seen"] += 1
        if any(side is None for side in lengths):
            return
        data["clean_units"] += 1
        words = max(side.get("english_words", 0) for side in lengths)
        pilot = words >= self.limits["long_english_words"]
        data["pilot_english_length_units"] += int(pilot)
        for lang, side in zip(data["languages"], lengths, strict=True):
            for metric, value in side.items():
                summary = data["lengths"][lang].setdefault(metric, {"min": value, "max": value, "sum": 0})
                summary["min"] = min(summary["min"], value)
                summary["max"] = max(summary["max"], value)
                summary["sum"] += value
        if eligible and (data["candidate_rule"] == "nonempty_segment" or pilot):
            record_candidate(data, location)
        for threshold, summary in data["english_word_thresholds"].items():
            if words >= int(threshold):
                summary["clean_units_at_or_above"] += 1
                if eligible:
                    record_candidate(summary, location)


def record_candidate(summary, location):
    summary["qualifying_candidates"] += 1
    if len(summary["candidate_locations"]) < 5:
        summary["candidate_locations"].append(location)


def json_rows(stream, line_limit):
    index = 0
    while line := stream.readline(line_limit + 1):
        if len(line) > line_limit:
            while line and not line.endswith(b"\n"):
                line = stream.readline(line_limit + 1)
            obj = None
        else:
            try:
                obj = json.loads(line)
            except (ValueError, RecursionError):
                obj = None
        yield index, obj if isinstance(obj, dict) else None
        index += 1


def parquet_rows(file, path, limits, *, columns=None):
    try:
        from pyarrow import parquet
    except ImportError as exc:
        raise ImportError("Parquet profiling requires PyArrow: install the project pairwise extra or pyarrow.") from exc

    if columns is None:
        columns = PARQUET_COLUMNS.get(file.kind, ("translation",))
    with parquet.ParquetFile(path) as reader:
        if not set(columns) <= set(reader.schema_arrow.names):
            raise ValueError(f"missing expected parquet columns in {file.path}")
        budget = limits["rows_per_file"]
        group_count = min(reader.num_row_groups, limits["parquet_row_groups"], budget)
        for i in range(group_count):
            group = i * (reader.num_row_groups - 1) // (group_count - 1) if group_count > 1 else 0
            take = (budget + group_count - 1 - i) // group_count
            offset = 0
            batches = reader.iter_batches(
                row_groups=[group], columns=list(columns),
                batch_size=min(take, limits["parquet_batch_size"]), use_threads=False,
            )
            for batch in batches:
                for row in batch.slice(0, take - offset).to_pylist():
                    yield {"row_group": group, "row_in_group": offset}, row
                    offset += 1
                if offset == take:
                    break


def profile_archive(file, path, limits):
    result = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if name not in ARCHIVE_SPLITS or not member.isfile():
                continue
            if name in result:
                raise ValueError("duplicate profiled MultiEURLEX archive member")
            pairs = {pair: Stats(ARCHIVE_SPLITS[name], name != "train.jsonl", "whole_act_co_version", pair,
                                 ("official_version", "official_version"), limits, "english_length")
                     for pair in combinations(file.languages, 2)}
            count = 0
            rejected = Counter()
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError("unable to read expected MultiEURLEX archive member")
            with stream:
                for index, row in islice(json_rows(stream, limits["json_line_bytes"]), limits["rows_per_file"]):
                    count += 1
                    if not row or not row.get("celex_id") or not isinstance(row.get("text"), dict):
                        rejected["invalid_act_row"] += 1
                        continue
                    texts = {lang: clean(row["text"].get(lang)) for lang in file.languages}
                    for pair, stats in pairs.items():
                        stats.observe((texts[lang] for lang in pair), {"row": index})
            result[name] = {"rows_sampled": count, "rejected": dict(rejected),
                            "strata": [stats.data for stats in pairs.values()]}
            if result.keys() == ARCHIVE_SPLITS.keys():
                break
    if result.keys() != ARCHIVE_SPLITS.keys():
        raise ValueError("missing an expected train/dev/test MultiEURLEX archive member")
    return {"members": result}


def page(doc):
    doc = doc if isinstance(doc, dict) else {}
    ids = doc.get("ids") or []
    sentences = [clean(text) for text in doc.get("sentences") or []]
    text = " ".join(filter(None, sentences))
    ids_usable = len(ids) == len(sentences) and all(isinstance(key, str) and key for key in ids)
    if not ids_usable:
        return text, set(), set()
    released = set(ids)
    if len(released) != len(ids):
        return text, set(), set()
    return text, released, {key for key, sentence in zip(ids, sentences, strict=True) if sentence}


def link_coverage(released_left, released_right, nonempty_left, nonempty_right, links):
    left_seen, right_seen = set(), set()
    for link in links or []:
        if not isinstance(link, dict):
            continue
        left = link.get("src") or []
        right = link.get("tgt") or []
        if released_left.issuperset(left) and released_right.issuperset(right):
            left_nonempty = nonempty_left.intersection(left)
            right_nonempty = nonempty_right.intersection(right)
            if left_nonempty and right_nonempty:
                left_seen.update(left_nonempty)
                right_seen.update(right_nonempty)
    return all(count and linked * 5 >= count * 4 for linked, count in (
        (len(left_seen), len(nonempty_left)), (len(right_seen), len(nonempty_right)),
    ))


def profile_parquet(file, path, limits):
    stats = {}
    rejected = Counter()
    if file.kind in {"par3", "dochplt"}:
        pairs = [(lang, "en") for lang in file.languages] if file.kind == "par3" else [("en", "ja")]
        if file.kind == "par3":
            kind, roles, rule = "paragraph_fragment", ("original_source", "human_english_alternative"), "english_length"
        else:
            kind, roles, rule = "whole_web_pages", ("released_src_page", "released_tgt_page"), "english_length_and_80pct_links"
    else:
        pairs = list(combinations(file.config_name.split("-"), 2))
        kind, roles, rule = "segment", ("released_side", "released_side"), "nonempty_segment"
    for pair in pairs:
        stats[pair] = Stats(file.split, file.holdout, kind, pair, roles, limits, rule)
    count = 0
    link_screen_passes = 0
    for location, row in parquet_rows(file, path, limits):
        count += 1
        if file.kind == "par3":
            pair = (row["source_lang"], row["target_lang"])
            if pair not in stats:
                rejected["out_of_scope_direction"] += 1
                continue
            translations = row["human_translations"] or []
            if not translations:
                rejected["no_human_alternatives"] += 1
                continue
            cap = limits["par3_human_versions_per_row"]
            if len(translations) > cap:
                rejected["alternative_slots_above_cap"] += len(translations) - cap
            for slot, target in enumerate(translations[:cap]):
                stats[pair].observe((clean(row["source"]), clean(target)), location | {"human_alternative_slot": slot})
        elif file.kind == "dochplt":
            if row["lang_pair"] != "en-ja":
                rejected["unexpected_lang_pair"] += 1
                continue
            left, released_left, nonempty_left = page(row["src_doc"])
            right, released_right, nonempty_right = page(row["tgt_doc"])
            eligible = link_coverage(released_left, released_right, nonempty_left, nonempty_right, row["alignment"])
            link_screen_passes += int(eligible)
            stats[pairs[0]].observe((left, right), location, eligible)
        else:
            translations = row["translation"] or {}
            for pair, bucket in stats.items():
                bucket.observe((clean(translations.get(lang)) for lang in pair), location)
    result = {"rows_sampled": count, "rejected": dict(rejected), "strata": [value.data for value in stats.values()]}
    if file.kind == "dochplt":
        result["rows_with_80pct_released_link_coverage"] = link_screen_passes
    return result


def profile_wmt(file, path, limits):
    langs = ("en", file.config_name)
    roles = ("english_source", "released_post_edit")
    segments = Stats(file.split, True, "segment", langs, roles, limits)
    documents = Stats(file.split, True, "released_document_group", langs, roles, limits, "english_length_and_min_segments")
    groups = defaultdict(dict)
    bad_groups = set()
    rejected = Counter()
    count = 0
    complete = True
    with path.open("rb") as stream:
        for index, row in json_rows(stream, limits["json_line_bytes"]):
            if index >= limits["rows_per_file"]:
                complete = False
                break
            count += 1
            if row and (row.get("domain") == "canary" or row.get("document_id") == "canary"):
                rejected["canary"] += 1
                continue
            doc = row.get("document_id") if row else None
            segment = row.get("segment_id") if row else None
            if not isinstance(doc, str) or not doc or type(segment) is not int:
                rejected["invalid_group_key"] += 1
                continue
            if row.get("is_bad_source") is not False or row.get("lp") != f"en-{file.config_name}":
                rejected["bad_source_flag_or_locale"] += 1
                bad_groups.add(doc)
                continue
            if segment in groups[doc]:
                rejected["duplicate_segment"] += 1
                bad_groups.add(doc)
                continue
            lengths = segments.observe((clean(row.get("source")), clean(row.get("target"))), {"row": index})
            if any(side is None for side in lengths):
                rejected["empty_side"] += 1
                bad_groups.add(doc)
            else:
                groups[doc][segment] = (index, lengths)
    group_complete = complete and not rejected["invalid_group_key"]
    if group_complete:
        for doc, members in groups.items():
            if doc in bad_groups:
                continue
            totals = [Counter(), Counter()]
            for _, lengths in members.values():
                for total, side in zip(totals, lengths, strict=True):
                    total.update(side)
            for total in totals:
                total["characters"] += len(members) - 1  # conceptual separators; no concatenation
            documents.observe_lengths(totals, {"first_sample_row": min(index for index, _ in members.values()),
                                               "segments": len(members)}, len(members) >= limits["wmt_min_group_segments"])
    return {"rows_sampled": count, "file_fully_sampled": complete, "group_stats_available": group_complete,
            "groups_excluded_for_unclean_segments": len(bad_groups), "rejected": dict(rejected),
            "strata": [segments.data, documents.data]}


def profile(files, root, limits):
    result = {
        "schema_version": 1, "limits": limits, "limitations": LIMITATIONS,
        "interpretation": "Deterministic samples, not prevalence estimates. Length and released links do not verify "
                          "alignment, equivalence, source authorship, edition, rights, or training suitability. "
                          "Text, upstream IDs and URLs are omitted; candidate locations are zero-based and limited to five per stratum.",
        "verified_files": 0, "files": [],
    }
    for file in files:
        path = file.local(root)
        state, sha = verify(file, path)
        entry = file.metadata() | {"status": state}
        result["files"].append(entry)
        if state != "verified":
            continue
        result["verified_files"] += 1
        adapter = {"wmt24pp": profile_wmt, "multi_eurlex": profile_archive}.get(file.kind, profile_parquet)
        entry.update({"sha256": sha} | adapter(file, path, limits))
    return result
