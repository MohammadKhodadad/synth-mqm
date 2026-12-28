"""Disk-backed exact-content and work-alias closure for expanded Base promotion."""

import json
import sqlite3
import unicodedata
from collections import Counter
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from .pairwise_final_bundles import ORIGIN
from .pairwise_negatives import DIGEST, StageError, _private_open, fingerprint

MAX_HOLDOUT_LINE = 8 * 1024 * 1024
LEAKAGE_POLICY = "exact-content-work-alias-bundle-spans-v4"


def _content(sides, *, allow_blank=False):
    if len(sides) != 2:
        raise StageError("holdout or candidate needs exactly two bilingual sides")
    codes = [side["language"].replace("_", "-").casefold() for side in sides]
    texts = [" ".join(unicodedata.normalize("NFC", side["text"]).casefold().split()) for side in sides]
    if len(set(codes)) != 2 or not all(codes):
        raise StageError("invalid bilingual identity for holdout comparison")
    if not all(texts):
        if allow_blank:
            return set()
        raise StageError("invalid bilingual identity for holdout comparison")
    # A mis-tagged or script-aliased duplicate is still a suspect.
    return {"content:" + fingerprint(sorted(texts))}


def _work(keys):
    if not all(isinstance(key, str) and DIGEST.fullmatch(key) for key in keys):
        raise StageError("work aliases must be exact SHA-256 identities")
    return {"work:" + key for key in keys}


def work_aliases(provenance):
    keys = set(provenance.get("source_detail", {}).get("work_keys", ()))
    if fingerprint := provenance.get("work_fingerprint"):
        keys.add(fingerprint)
    return _work(keys)


def _member_id(key):
    if not isinstance(key, str) or not DIGEST.fullmatch(key):
        raise StageError("bundle member identity must be an exact pair ID")
    return "member:" + key


def _bundle_aliases(sides, provenance, *, allow_blank=False):
    members = provenance["members"]
    separator = provenance["separator"]
    if len(members) < 2 or not isinstance(separator, str) or not separator:
        raise StageError("invalid assembled bundle member metadata")
    ends = [0, 0]
    aliases = set()
    for member in members:
        offsets = member["output_char_spans"]
        if len(offsets) != 2:
            raise StageError("invalid assembled bundle bilingual spans")
        rendered = []
        for index, (side, (start, end)) in enumerate(zip(sides, offsets, strict=True)):
            text = side["text"]
            gap = separator if ends[index] else ""
            if (type(start) is not int or type(end) is not int or not ends[index] <= start < end <= len(text)
                    or text[ends[index]:start] != gap):
                raise StageError("invalid assembled bundle member span")
            ends[index] = end
            rendered.append({"language": side["language"], "text": text[start:end]})
        aliases.add(_member_id(member["id"]))
        aliases.update(work_aliases(member["provenance"]))
        aliases.update(_content(rendered, allow_blank=allow_blank))
        if member["origin"] in {"topical_bundle", ORIGIN}:
            aliases.update(_bundle_aliases(rendered, member["provenance"], allow_blank=allow_blank))
    if ends != [len(side["text"]) for side in sides]:
        raise StageError("assembled bundle spans do not cover both sides")
    return aliases


class _Graph:
    def __init__(self, db):
        self.db = db

    def _link(self, node, aliases, *, protected=False, appended=False):
        if protected:
            self.db.execute("INSERT INTO protected VALUES (?)", (node,))
        if appended:
            self.db.execute("INSERT INTO appended VALUES (?)", (node,))
        for alias in aliases:
            self.db.executemany("INSERT OR IGNORE INTO edges VALUES (?,?)", ((node, alias), (alias, node)))

    def add(self, row, *, appended=False, allow_blank=False):
        provenance = row["provenance"]
        sides = row["sides"]
        aliases = work_aliases(provenance) | _content(sides, allow_blank=allow_blank) | {_member_id(row["id"])}
        if row["origin"] in {"topical_bundle", ORIGIN}:
            aliases.update(_bundle_aliases(sides, provenance, allow_blank=allow_blank))
        self._link(row["id"], aliases,
                   protected=row["split"] != "train", appended=appended)
        if not appended and row["split"] == "train":
            self.db.execute("INSERT INTO original_train VALUES (?)", (row["id"],))

    def add_inventory(self, settings):
        path = Path(settings["file"])
        expected, scopes = settings["sha256"], settings["required_scopes"]
        if path.is_symlink() or not path.is_file() or not isinstance(expected, str) or not DIGEST.fullmatch(expected):
            raise StageError("reviewed external holdout inventory requires an exact local SHA-256 pin")
        counts, digest = Counter(), sha256()
        with path.open("rb") as src:
            for index, line in enumerate(iter(lambda: src.readline(MAX_HOLDOUT_LINE + 1), b""), 1):
                if len(line) > MAX_HOLDOUT_LINE:
                    raise StageError("external holdout inventory row exceeds the configured parser bound")
                digest.update(line)
                entry = json.loads(line)
                scope = entry["scope"]
                if scope not in scopes:
                    raise StageError("external holdout inventory contains an undeclared scope")
                aliases = _work(entry.get("work_keys", ()))
                if "sides" in entry:
                    aliases.update(_content(entry["sides"]))
                if not aliases:
                    raise StageError("external holdout inventory entry has no comparable identity")
                self._link(f"holdout:{index}", aliases, protected=True)
                counts[scope] += 1
        if digest.hexdigest() != expected or counts.keys() != set(scopes):
            raise StageError("external holdout inventory SHA-256 or required-scope coverage differs")
        return {"sha256": expected, "rows_by_scope": dict(counts)}

    def protect_aliases(self, aliases):
        self.db.executemany("INSERT OR IGNORE INTO protected VALUES (?)", ((alias,) for alias in aliases))

    def reached_aliases(self):
        return (alias for (alias,) in self.db.execute("SELECT node FROM reachable_nodes WHERE instr(node, ':') > 0 "
                                                      "AND node NOT LIKE 'holdout:%' ORDER BY node"))

    def reached(self, row_id):
        return self.db.execute("SELECT 1 FROM reachable_nodes WHERE node=?", (row_id,)).fetchone() is not None

    def overlap_aliases(self, row_id):
        return [node for (node,) in self.db.execute(
            "SELECT b FROM edges JOIN reachable_nodes ON node=b WHERE a=? ORDER BY b", (row_id,)
        )]

    def report(self, *, refresh=False):
        if refresh:
            self.db.execute("DROP TABLE reachable_nodes")
        self.db.execute("""
            CREATE TABLE reachable_nodes AS
            WITH RECURSIVE reachable(node) AS (
                SELECT node FROM protected
                UNION SELECT edges.b FROM edges JOIN reachable ON edges.a=reachable.node
            )
            SELECT node FROM reachable
        """)
        self.db.execute("CREATE UNIQUE INDEX reached_key ON reachable_nodes(node)")
        result = {}
        for table, label in (("appended", "appended"), ("original_train", "original_train")):
            where = f"FROM {table} JOIN reachable_nodes USING(node)"
            result[f"{label}_holdout_suspect_count"] = self.db.execute(f"SELECT COUNT(*) {where}").fetchone()[0]
            result[f"{label}_suspect_pair_ids_sample"] = [
                row[0] for row in self.db.execute(f"SELECT node {where} ORDER BY node LIMIT 100")
            ]
        return result


@contextmanager
def leakage_graph(directory, *, checkpoint=None, resume=False):
    path = checkpoint or directory / f".holdout-{uuid4().hex}.sqlite"
    try:
        if resume:
            if not checkpoint or path.is_symlink() or not path.is_file():
                raise StageError("missing or invalid token Base checkpoint")
        else:
            _private_open(path).close()
        with closing(sqlite3.connect(path)) as db:
            if checkpoint:
                db.execute("PRAGMA journal_mode=DELETE")
                db.execute("PRAGMA temp_store=FILE")
                db.execute("PRAGMA cache_size=-131072")
                db.execute("BEGIN EXCLUSIVE")
                db.execute("PRAGMA locking_mode=EXCLUSIVE")
            else:
                db.execute("PRAGMA journal_mode=OFF")
                db.execute("PRAGMA temp_store=MEMORY")
                db.execute("PRAGMA cache_size=-8192")
            if not resume:
                db.execute("CREATE TABLE edges(a TEXT,b TEXT,PRIMARY KEY(a,b)) WITHOUT ROWID")
                for name in ("protected", "appended", "original_train"):
                    db.execute(f"CREATE TABLE {name}(node TEXT PRIMARY KEY) WITHOUT ROWID")
            yield _Graph(db)
    finally:
        if not checkpoint:
            path.unlink(missing_ok=True)
