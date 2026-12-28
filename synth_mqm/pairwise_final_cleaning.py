"""Conservative, offline cleaning of the exact bilingual rows proposed for the final Base."""

import json
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from uuid import uuid4

from .pairwise_assemble import CJK, count_units
from .pairwise_final_base import normalize
from .pairwise_final_bundles import ORIGIN
from .pairwise_negatives import StageError, _private_open, encode, fingerprint

CLEANING_VERSION = "pairwise-base-cleaning-v1"
CLEANING_POLICY = {
    "version": CLEANING_VERSION,
    "scope": "train_only",
    "hard_rejects": ["empty_side", "reference_only_side", "copied_cross_language_prose", "exact_duplicate"],
    "flags_only": ["extreme_length_imbalance", "changed_single_year"],
    "duplicates": "exact_case_sensitive_nfc_whitespace_content_in_actual_translation_direction_and_split",
    "canonical_precedence": "original_then_imported; native_then_merged_then_bundle; lowest_pair_id",
    "holdout_action": "quarantine_reached_original_train; block_reached_imports_or_final_train",
    "copied_prose_min_words": 24,
    "extreme_length_min_units": 100,
    "extreme_length_ratio": 8,
}

REFERENCE = re.compile(
    r"(?:https?://[^\s<>]+|doi:\s*10\.\d{4,9}/\S+|ISBN(?:-1[03])?:?\s+[\dXx\- ]{10,19})",
    re.IGNORECASE,
)
YEAR = re.compile(r"(?<![\w/:\+\-])(?<!\d[.,])(?:18|19|20)[0-9]{2}(?![\w/:\+\-]|[.,]\d)")
WORD = re.compile(r"[^\W\d_]+")
SENTENCE_END = re.compile(r"[.!?](?:[\"”»’])?(?:\s|$)")
PROSE_WORDS = {
    "en": frozenset("the and that this with from have were which their would there into in of for shall after".split()),
    "de": frozenset("der die das und mit aus auch eine nicht sind sich für von".split()),
    "es": frozenset("los las que del una para con por como este esta desde".split()),
    "fr": frozenset("les des une dans avec pour que qui est sont cette ces".split()),
    "pt": frozenset("dos das uma para com por que esta este não são pelo".split()),
}
WORD_COUNT_LANGS = PROSE_WORDS.keys() | {"it", "nl", "ru"}
MULTILINGUAL_END = re.compile(r"[.!?؟।](?=\s|$)|[。！？]")
EAST_ASIAN = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3]")
RUSSIAN_PROSE_WORDS = frozenset("в и не на с что это как по для из от о при к который или были также".split())


def cleaning_policy(settings):
    if settings != {"version": CLEANING_VERSION}:
        raise StageError(f"pipeline.base_cleaning requires only version {CLEANING_VERSION}")
    return CLEANING_POLICY


def _text(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def _language(side):
    return side["language"].replace("_", "-").casefold()


def _prose(text, langs):
    words = WORD.findall(text)
    # Require lowercase grammar markers, not just repeated names, script or shared vocabulary.
    grammar = set(words)
    return (len(words) >= CLEANING_POLICY["copied_prose_min_words"]
            and len(set(word.casefold() for word in words)) >= 12
            and len(SENTENCE_END.findall(text)) >= 2
            and any(len(grammar & PROSE_WORDS[lang]) >= 4 for lang in langs if lang in PROSE_WORDS))


def _multilingual_prose(text):
    """Fallback for exact copies where declared languages lack a grammar list."""
    if len(MULTILINGUAL_END.findall(text)) < 2:
        return False
    characters = EAST_ASIAN.findall(text)
    if len(characters) >= 80 and len(set(characters)) >= 32:
        return True
    words = WORD.findall(text)
    if len(words) < CLEANING_POLICY["copied_prose_min_words"] or len({word.casefold() for word in words}) < 12:
        return False
    grammar = set(words)
    if any(len(grammar & markers) >= 4 for markers in (*PROSE_WORDS.values(), RUSSIAN_PROSE_WORDS)):
        return True
    # Exclude title/name lists; require recurring short words as evidence of running prose.
    ordinary = Counter(word for word in words if word == word.lower())
    return len(ordinary) >= 12 and sum(len(word) <= 5 and n >= 2 for word, n in ordinary.items()) >= 2


def _inspect(sides, *, v2=False):
    langs = [_language(side).split("-", 1)[0] for side in sides]
    texts = [_text(side["text"]) for side in sides]
    hard, flags = [], []
    if any(not text or all(unicodedata.category(c) in {"Cf", "Cc"} for c in text.replace(" ", ""))
           for text in texts):
        hard.append("empty_side")
    lines = [[_text(line) for line in side["text"].splitlines() if line.strip()] for side in sides]
    if any(side_lines and all(REFERENCE.fullmatch(line) for line in side_lines) for side_lines in lines):
        hard.append("reference_only_side")
    left, right = texts
    if langs[0] != langs[1] and left.casefold() == right.casefold():
        if any(_prose(t, langs) for t in texts) or (
            v2 and any(lang not in PROSE_WORDS for lang in langs) and any(_multilingual_prose(t) for t in texts)
        ):
            hard.append("copied_cross_language_prose")
    metric = ("cjk_units" if all(lang in CJK for lang in langs) else
              "non_cjk_word_tokens" if all(lang in WORD_COUNT_LANGS for lang in langs) else None)
    if metric:
        smaller, larger = sorted(count_units(text, metric) for text in texts)
        if (larger >= CLEANING_POLICY["extreme_length_min_units"]
                and larger >= CLEANING_POLICY["extreme_length_ratio"] * max(1, smaller)):
            flags.append("extreme_length_imbalance")
    years = [set(YEAR.findall(REFERENCE.sub("", text))) for text in texts]
    if len(years[0]) == len(years[1]) == 1 and years[0] != years[1]:
        flags.append("changed_single_year")
    return hard, flags


def _assess(row, *, v2=False):
    hard, flags = set(), set()

    def inspect(sides, origin, provenance):
        rejects, warnings = _inspect(sides, v2=v2)
        hard.update(rejects)
        flags.update(warnings)
        if origin in {"topical_bundle", ORIGIN} or (v2 and origin == "token_base_noncontiguous_bundle"):
            for member in provenance["members"]:
                rendered = [side | {"text": side["text"][start:end]} for side, (start, end)
                            in zip(sides, member["output_char_spans"], strict=True)]
                inspect(rendered, member["origin"], member["provenance"])

    inspect(row["sides"], row["origin"], row["provenance"])
    return sorted(hard), sorted(flags)


class _Rows:
    def __init__(self, db):
        self.db = db

    def add(self, row, *, appended=False):
        # The graph has already verified language identity and all nested spans.
        self.db.execute("INSERT INTO candidates(id,payload,appended) VALUES (?,?,?)",
                        (row["id"], encode(row), appended))

    def clean(self, graph, audit, *, verified_external):
        counts = defaultdict(Counter)
        totals = Counter()

        def record(row, appended, action, *, hard=(), flags=(), **evidence):
            group = counts[(row["source"], row["pair"], row["tier"])]
            for counter in (totals, group):
                counter["seen"] += 1
                counter[action] += 1
                counter.update(hard)
                counter.update(flags)
                if flags:
                    counter["flagged"] += 1
            if hard or flags or evidence:
                audit.write({"pair_id": row["id"], "source": row["source"], "lane": row["pair"], "tier": row["tier"],
                             "input": "import" if appended else "original",
                             "action": action, "reasons": hard, "flags": flags} | evidence)

        # Quarantine first, even if quality would independently reject the same row.
        for row_id, payload, appended in self.db.execute("SELECT id,payload,appended FROM candidates ORDER BY seq"):
            row = json.loads(payload)
            if row["split"] != "train":
                record(row, appended, "protected")
            elif graph.reached(row_id):
                aliases = graph.overlap_aliases(row_id)
                record(row, appended, "holdout_quarantined", holdout_aliases=aliases)
                self.db.execute("UPDATE candidates SET keep=0 WHERE id=?", (row_id,))
            else:
                hard, flags = _assess(row)
                if hard:
                    record(row, appended, "quality_rejected", hard=hard, flags=flags)
                    self.db.execute("UPDATE candidates SET keep=0 WHERE id=?", (row_id,))
                else:
                    direct = normalize(row)
                    sides = [direct["source_side"], direct["positive_side"]]
                    key = fingerprint([row["split"], [(_language(side), _text(side["text"])) for side in sides]])
                    quality = 2 if row["origin"] in {"topical_bundle", ORIGIN} else int(row["merged"])
                    self.db.execute("UPDATE candidates SET dedup=?, quality=?, flags=? WHERE id=?",
                                    (key, quality, encode(flags), row_id))
        self.db.executescript("""
            CREATE TABLE canonical AS SELECT DISTINCT dedup, FIRST_VALUE(id) OVER (
                PARTITION BY dedup ORDER BY appended, quality, id
            ) AS id FROM candidates WHERE dedup IS NOT NULL;
            CREATE UNIQUE INDEX canonical_key ON canonical(dedup);
        """)
        for row_id, payload, appended, flags_json, canonical in self.db.execute("""
            SELECT c.id, c.payload, c.appended, c.flags, k.id FROM candidates c
            JOIN canonical k USING(dedup) ORDER BY c.seq
        """):
            row, flags = json.loads(payload), json.loads(flags_json)
            if row_id == canonical:
                record(row, appended, "train_retained", flags=flags)
            else:
                record(row, appended, "quality_rejected", hard=["exact_duplicate"], flags=flags, canonical_id=canonical)
                self.db.execute("UPDATE candidates SET keep=0 WHERE id=?", (row_id,))
        return {
            "counts": dict(totals),
            "by_source_lane_tier": [
                {"source": source, "lane": lane, "tier": tier, "counts": dict(group)}
                for (source, lane, tier), group in sorted(counts.items())
            ],
            "verified_external_holdouts": verified_external,
        }

    def retained(self):
        for payload, appended in self.db.execute("SELECT payload,appended FROM candidates WHERE keep=1 ORDER BY seq"):
            yield json.loads(payload), bool(appended)


@contextmanager
def cleaning_rows(directory):
    path = directory / f".cleaning-{uuid4().hex}.sqlite"
    try:
        _private_open(path).close()
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""
                PRAGMA journal_mode=OFF;
                PRAGMA temp_store=MEMORY;
                PRAGMA cache_size=-8192;
                CREATE TABLE candidates(seq INTEGER PRIMARY KEY, id TEXT UNIQUE, payload TEXT, appended INTEGER,
                                        keep INTEGER DEFAULT 1, dedup TEXT, quality INTEGER, flags TEXT);
            """)
            yield _Rows(db)
    finally:
        path.unlink(missing_ok=True)
