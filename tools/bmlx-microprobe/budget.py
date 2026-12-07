"""Local operator ledger shared across runs. Amounts are integer USD cents."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import teardown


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


def bind_stack(path, reservation_id, stack_id, read=teardown.inspect):
    """Pin the physical stack while it still exists; names can be reused."""
    function = teardown.function_arn(stack_id)
    stack, = read("cloudformation", "describe-stacks", "--stack-name", stack_id)["Stacks"]
    if stack["StackId"] != stack_id or stack["StackStatus"].startswith("DELETE"):
        raise ValueError("expected the original live stack")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        # Additive migration also works for existing ledgers and reservations.
        db.execute("CREATE TABLE IF NOT EXISTS settlement (id TEXT PRIMARY KEY, stack TEXT UNIQUE NOT NULL,"
                   " estimate INTEGER NOT NULL, actual INTEGER, bill TEXT, cleanup TEXT)")
        hold = db.execute("SELECT arn, amount FROM holds WHERE id=?", (reservation_id,)).fetchone()
        if not hold or hold[0] != function:
            raise ValueError("reservation does not own this function")
        bound = db.execute("SELECT stack FROM settlement WHERE id=?", (reservation_id,)).fetchone()
        if bound:
            if bound[0] != stack_id:
                raise ValueError("reservation already bound to another stack")
            return
        db.execute("INSERT INTO settlement (id, stack, estimate) VALUES (?, ?, ?)",
                   (reservation_id, stack_id, hold[1]))


def verify_cleanup(path, reservation_id, read=teardown.inspect):
    """Preserve verified inventory while deleted-stack history is available."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True)) as db, db:
        row = db.execute("SELECT stack, cleanup FROM settlement WHERE id=?", (reservation_id,)).fetchone()
        if not row:
            raise ValueError("no stack bound to reservation")
        stack, cleanup = row
        if cleanup is None:
            evidence = teardown.verify(stack, read)
            cleanup = json.dumps(evidence, sort_keys=True)
            db.execute("UPDATE settlement SET cleanup=COALESCE(cleanup, ?) WHERE id=?", (cleanup, reservation_id))
            # Prevent late claims without releasing any money.
            db.execute("UPDATE holds SET claimed=1 WHERE id=?", (reservation_id,))
        return json.loads(cleanup)


def reconcile(path, statement):
    reservation_id, stack = statement["reservation_id"], statement["stack_id"]
    actual = cents(statement["actual_cents"])
    bill = statement["billing_reference"]
    if statement["currency"] != "USD" or statement["final"] is not True or not isinstance(bill, str) or not bill.strip():
        raise ValueError("final attributable USD billing evidence required")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        bound = db.execute("SELECT stack, estimate, actual, bill, cleanup FROM settlement WHERE id=?",
                           (reservation_id,)).fetchone()
        if not bound or bound[0] != stack:
            raise ValueError("unbound reservation or incorrect stack")
        if bound[4] is None:
            raise ValueError("cleanup has not been verified")
        if bound[2] is None:
            db.execute("UPDATE settlement SET actual=?, bill=? WHERE id=?", (actual, bill, reservation_id))
            # Move the actual charge into the cumulative baseline, even if it
            # exceeds the estimate. Keep the ID consumed and release only once.
            prior, = db.execute("SELECT prior FROM budget").fetchone()
            db.execute("UPDATE budget SET prior=?", (cents(prior + actual),))
            db.execute("UPDATE holds SET claimed=1, amount=0 WHERE id=?", (reservation_id,))
        elif (actual, bill) != bound[2:4]:
            raise ValueError("conflicting final statement")
        return dict(reservation_id=reservation_id, estimate_cents=bound[1], actual_cents=actual,
                    difference_cents=bound[1] - actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    for field in ("ceiling", "billed", "outstanding"):
        parser.add_argument("--" + field + "-cents", type=int, required=True)
    args = parser.parse_args()
    initialize(args.ledger, args.ceiling_cents, args.billed_cents, args.outstanding_cents)
