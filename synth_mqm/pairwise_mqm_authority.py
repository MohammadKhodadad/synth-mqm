"""A private reservation journal outside the local artifact restore domain."""

import os
import sqlite3
from contextlib import closing, contextmanager
from uuid import uuid4

from .pairwise_negatives import DIGEST, StageError, _private_open, _sync_directory, fingerprint

SCHEMA_VERSION = 2
COMPLIANT = ("scored", "invalid", "refused", "incomplete", "failed")
HALTS = ("pending", "ambiguous", "guard_violation")
OUTCOMES = frozenset((*COMPLIANT, *HALTS[1:]))


def _identity(path):
    info = path.stat()
    if not info.st_ino:
        raise StageError("filesystem does not expose stable reservation authority identity")
    return [info.st_dev, info.st_ino]


class ReservationAuthority:
    def __init__(self, db, binding):
        self.db = db
        self.binding = binding

    def _plan(self):
        rows = self.db.execute("SELECT sha FROM approved_plan").fetchall()
        if len(rows) > 1:
            raise StageError("reservation authority has multiple approved plans")
        return rows[0][0] if rows else None

    def prepare(self, plan_id, *, allow_replan=False, require_prepared=False):
        existing = self._plan()
        if existing == plan_id:
            return
        if (require_prepared or (existing is not None and not allow_replan)
                or self.db.execute("SELECT 1 FROM reservations LIMIT 1").fetchone() is not None):
            raise StageError("reservation authority does not contain the approved prepared plan")
        with self.db:
            self.db.execute("DELETE FROM approved_plan")
            self.db.execute("INSERT INTO approved_plan VALUES (?)", (plan_id,))

    def reservations(self, plan_id):
        return {key: amount for key, (amount, _, _) in self.snapshot(plan_id).items()}

    def snapshot(self, plan_id):
        self.prepare(plan_id, require_prepared=True)
        rows = {}
        for key, amount, status, digest in self.db.execute(
            "SELECT request_sha, amount, status, outcome_sha FROM reservations",
        ):
            if (not isinstance(key, str) or not DIGEST.fullmatch(key) or type(amount) is not int or amount <= 0
                    or (status == "pending" and digest is not None)
                    or (status != "pending" and (status not in OUTCOMES or not isinstance(digest, str)
                                                 or not DIGEST.fullmatch(digest)))):
                raise StageError("invalid authority reservation or outcome")
            rows[key] = (amount, status, digest)
        return rows

    def can_submit(self, plan_id):
        self.prepare(plan_id, require_prepared=True)
        return self.db.execute(
            "SELECT 1 FROM reservations WHERE status NOT IN (?, ?, ?, ?, ?) LIMIT 1", COMPLIANT,
        ).fetchone() is None

    def reserve(self, plan_id, key, amount, cap):
        self.prepare(plan_id, require_prepared=True)
        if (not DIGEST.fullmatch(key) or type(amount) is not int or amount <= 0
                or type(cap) is not int or cap <= 0):
            raise StageError("invalid authority reservation")
        with self.db:
            # Serialization is enforced by the exclusive SQLite lock held by this connection.
            if self.db.execute("SELECT 1 FROM reservations WHERE request_sha=?", (key,)).fetchone():
                raise StageError("request already reserved by the durable authority")
            if not self.can_submit(plan_id):
                raise StageError("reservation authority is halted by an unresolved or noncompliant paid outcome")
            previous = self.db.execute("SELECT COALESCE(SUM(amount), 0) FROM reservations").fetchone()[0]
            if previous + amount > cap:
                raise StageError("authority cumulative worst-case reservations would exceed the paid spending cap")
            self.db.execute("INSERT INTO reservations (request_sha, amount) VALUES (?, ?)", (key, amount))

    def record_outcome(self, plan_id, key, status, digest):
        self.prepare(plan_id, require_prepared=True)
        if status not in OUTCOMES or not isinstance(digest, str) or not DIGEST.fullmatch(digest):
            raise StageError("invalid authority outcome")
        with self.db:
            updated = self.db.execute(
                "UPDATE reservations SET status=?, outcome_sha=? WHERE request_sha=? AND status='pending'",
                (status, digest, key),
            )
            if updated.rowcount != 1:
                raise StageError("authority outcome requires an unresolved reservation")


@contextmanager
def open_reservation_authority(state_dir, out, ledger_binding, *, create=False):
    """Open an exclusive, separately provisioned journal; never initialize a pre-existing file."""
    if state_dir is None or state_dir.is_symlink() or not state_dir.is_dir():
        raise StageError("provision a private reservation state directory before dry planning")
    state = state_dir.resolve(strict=True)
    output = out.resolve(strict=True)
    if state.is_relative_to(output) or output.is_relative_to(state):
        raise StageError("reservation authority must be outside the artifact and checkpoint directory tree")
    if os.name == "posix" and state.stat().st_mode & 0o077:
        raise StageError("reservation state directory must be private (mode 0700)")
    output_id = ledger_binding.get("location_sha256")
    if not isinstance(output_id, str) or not DIGEST.fullmatch(output_id):
        raise StageError("invalid local ledger identity for reservation authority")
    location = fingerprint([os.path.normcase(str(state)), _identity(state)])
    # Use a single file per local output path identity. A new ledger for that path can't replace an old one.
    path = state / f"mqm-paid-{output_id}.sqlite"
    created = False
    if not path.exists() and not path.is_symlink() and create:
        try:
            with _private_open(path) as handle:
                os.fsync(handle.fileno())
            created = True
            _sync_directory(state)
        except FileExistsError:
            pass
    if path.is_symlink() or not path.is_file():
        raise StageError("missing or symbolic-link reservation authority; never recreate for an approved plan")
    if os.name == "posix" and path.stat().st_mode & 0o077:
        raise StageError("reservation authority file must be private (mode 0600)")
    physical = fingerprint(_identity(path))
    local = fingerprint(ledger_binding)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, timeout=0)) as db:
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        if db.execute("PRAGMA journal_mode").fetchone() != ("delete",):
            raise StageError("reservation authority requires a rollback journal")
        db.execute("PRAGMA synchronous=EXTRA")
        try:
            db.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc):
                raise StageError("reservation authority is locked by another run") from None
            raise
        if created:
            db.execute("CREATE TABLE authority (id TEXT PRIMARY KEY, location TEXT NOT NULL, "
                       "physical TEXT NOT NULL, local TEXT NOT NULL)")
            db.execute("INSERT INTO authority VALUES (?, ?, ?, ?)", (uuid4().hex, location, physical, local))
            db.execute("CREATE TABLE approved_plan (sha TEXT PRIMARY KEY)")
            db.execute("CREATE TABLE reservations (request_sha TEXT PRIMARY KEY, "
                       "amount INTEGER NOT NULL CHECK(amount > 0), status TEXT NOT NULL DEFAULT 'pending', "
                       "outcome_sha TEXT, CHECK((status = 'pending') = (outcome_sha IS NULL)))")
            db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"authority", "approved_plan", "reservations"} <= tables:
            raise StageError("missing reservation authority tables; never recreate an existing authority")
        if db.execute("PRAGMA user_version").fetchone() != (SCHEMA_VERSION,):
            raise StageError("reservation authority schema lacks durable outcomes; never upgrade a paid ledger in place")
        rows = db.execute("SELECT id, location, physical, local FROM authority").fetchall()
        if (len(rows) != 1 or not isinstance(rows[0][0], str) or not rows[0][0]
                or rows[0][1:] != (location, physical, local)):
            raise StageError("reservation authority identity or location differs from the original")
        db.commit()
        if created:
            _sync_directory(state)
        yield ReservationAuthority(db, {"id": rows[0][0], "location_sha256": location, "file_sha256": physical,
                                        "local_ledger_sha256": local, "schema_version": SCHEMA_VERSION})
