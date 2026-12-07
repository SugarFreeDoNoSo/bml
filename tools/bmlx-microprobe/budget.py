"""Local operator ledger shared across runs. Amounts are integer USD cents."""
import argparse
from contextlib import closing
import os
from pathlib import Path
import sqlite3


def cents(value):
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("expected a nonnegative integer amount in cents")
    return value


def initialize(path, ceiling, billed, outstanding):
    if cents(billed) + cents(outstanding) > cents(ceiling) or not ceiling:
        raise ValueError("initial commitments exceed budget")
    # Never truncate an existing ledger or silently recreate a missing one on use.
    os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE budget (ceiling INTEGER, prior INTEGER)")
        db.execute("INSERT INTO budget VALUES (?, ?)", (ceiling, billed + outstanding))
        db.execute("CREATE TABLE holds (id TEXT PRIMARY KEY, arn TEXT NOT NULL,"
                   " amount INTEGER NOT NULL, claimed INTEGER NOT NULL DEFAULT 0)")


def reserve(path, record):
    estimates = record["upper_bound_cents"]
    required = {"compute", "invocations", "requests", "storage", "network", "logs", "cleanup_margin"}
    if estimates.keys() != required or not estimates["cleanup_margin"]:
        raise ValueError("incomplete cost estimate or missing cleanup margin")
    amount = sum(cents(v) for v in estimates.values())
    if amount != cents(record["required_hold_cents"]):
        raise ValueError("cost estimate differs from requested reservation")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        ceiling, prior = db.execute("SELECT ceiling, prior FROM budget").fetchone()
        held, = db.execute("SELECT COALESCE(SUM(amount), 0) FROM holds").fetchone()
        declared_prior = cents(record["billed_cents"]) + cents(record["other_reserved_cents"])
        if declared_prior > prior:
            raise ValueError("external commitments exceed the ledger baseline; reconcile before reserving")
        if ceiling != record["ceiling_cents"] or prior + held + amount > ceiling:
            raise ValueError("insufficient unreserved budget or ceiling mismatch")
        db.execute("INSERT INTO holds (id, arn, amount) VALUES (?, ?, ?)",
                   (record["reservation_id"], record["function_arn"], amount))


def claim(path, record):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True)) as db, db:
        changed = db.execute("UPDATE holds SET claimed=1 WHERE id=? AND arn=? AND amount=? AND claimed=0",
                             (record["reservation_id"], record["function_arn"], record["required_hold_cents"]))
        if changed.rowcount != 1:
            raise ValueError("missing, mismatched or previously claimed reservation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    for field in ("ceiling", "billed", "outstanding"):
        parser.add_argument("--" + field + "-cents", type=int, required=True)
    args = parser.parse_args()
    initialize(args.ledger, args.ceiling_cents, args.billed_cents, args.outstanding_cents)
