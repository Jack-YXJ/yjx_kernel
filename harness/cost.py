"""Local SQLite is authoritative; CSV is a recoverable per-request projection.

All paid requests must go through one database. Prices and historical spend are
supplied with evidence, never guessed. Money uses integer nanodollars rounded up.
"""
from __future__ import annotations

import csv
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

SCALE = Decimal(10**9)
HARD_CAP = 26 * 10**9


class BudgetError(RuntimeError):
    pass


class UsageMissing(BudgetError):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat()


def _decimal(value):
    if isinstance(value, (float, bool)):
        raise ValueError("Use a decimal string, not binary float/bool")
    result = Decimal(value)
    if not result.is_finite() or result < 0:
        raise ValueError("Money must be finite and nonnegative")
    return result


def _units(value):
    return int((_decimal(value) * SCALE).to_integral_value(rounding=ROUND_CEILING))


def _usd(value):
    return str(Decimal(value) / SCALE) if value is not None else None


def _tokens(value):
    if type(value) is not int or value < 0:
        raise ValueError("Token count must be an explicit nonnegative integer")
    return value


@dataclass(frozen=True)
class Price:
    model: str
    input_per_million: str
    output_per_million: str
    source: str
    verified_at: str

    def __post_init__(self):
        if not all(isinstance(x, str) and x.strip() for x in
                   (self.model, self.source, self.verified_at)):
            raise ValueError("Model, price source, and verification time are required")
        _decimal(self.input_per_million)
        _decimal(self.output_per_million)

    def charge(self, input_tokens, output_tokens):
        dollars = (_decimal(self.input_per_million) * _tokens(input_tokens)
                   + _decimal(self.output_per_million) * _tokens(output_tokens)) / 10**6
        return _units(dollars)


@dataclass(frozen=True)
class Reservation:
    request_id: str
    max_input_tokens: int
    max_output_tokens: int
    reserved_usd: str


class Ledger:
    """One local disk database shared by every condition/process on this host.

    Initial creation requires reconciled opening spend and its evidence. Reopen
    with Ledger(path). Pending reservations survive crashes and are never freed
    on timeout. Missing usage blocks ALL new reservations until reconciled.
    """
    def __init__(self, path="logs/cost.sqlite3", *, opening_spend_usd=None,
                 opening_evidence=None, cap_usd="26"):
        self.path = Path(path).resolve()
        self.csv_path = self.path.with_name("cost.csv")
        cap = _units(cap_usd)
        if not 0 < cap <= HARD_CAP:
            raise ValueError("Cap must be positive and cannot exceed $26")
        if not self.path.exists() and (opening_spend_usd is None or not opening_evidence):
            raise BudgetError("Reconcile historical spend before creating the ledger")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY CHECK(id=1), cap INTEGER NOT NULL, opening INTEGER NOT NULL, evidence TEXT NOT NULL, blocked TEXT)")
            conn.execute("""CREATE TABLE IF NOT EXISTS requests (
                request_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, finished_at TEXT,
                condition TEXT NOT NULL, task TEXT NOT NULL, model TEXT NOT NULL,
                max_input INTEGER NOT NULL, max_output INTEGER NOT NULL, reserved INTEGER NOT NULL,
                input_tokens INTEGER, output_tokens INTEGER, actual INTEGER,
                status TEXT NOT NULL, price_json TEXT NOT NULL, note TEXT)""")
            row = conn.execute("SELECT * FROM settings WHERE id=1").fetchone()
            if row is None:
                if opening_spend_usd is None or not opening_evidence:
                    raise BudgetError("Opening spend and evidence are required")
                opening = _units(opening_spend_usd)
                if opening > cap:
                    raise BudgetError("Opening spend already exceeds cap")
                conn.execute("INSERT INTO settings VALUES (1,?,?,?,NULL)", (cap, opening, str(opening_evidence)))
            elif (cap != row["cap"] or (opening_spend_usd is not None and _units(opening_spend_usd) != row["opening"])):
                raise BudgetError("Existing opening balance/cap cannot be reset")
        self.export_csv()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA synchronous=FULL")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _exposure(conn):
        opening = conn.execute("SELECT opening FROM settings WHERE id=1").fetchone()[0]
        used = conn.execute("SELECT COALESCE(SUM(COALESCE(actual,reserved)),0) FROM requests").fetchone()[0]
        return opening + used

    def reserve(self, *, condition, task, price, max_input_tokens, max_output_tokens, request_id=None):
        if not all(isinstance(x, str) and x.strip() for x in (condition, task)):
            raise ValueError("Condition and task are required")
        if _tokens(max_input_tokens) < 1 or _tokens(max_output_tokens) < 1:
            raise ValueError("Positive provider-enforceable input/output upper bounds are required")
        request_id = request_id or uuid.uuid4().hex
        reserved = price.charge(max_input_tokens, max_output_tokens)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            settings = conn.execute("SELECT * FROM settings WHERE id=1").fetchone()
            unknown = conn.execute("SELECT COUNT(*) FROM requests WHERE status='usage_missing'").fetchone()[0]
            if settings["blocked"] or unknown:
                raise BudgetError("Ledger is blocked by unresolved usage or a bound violation")
            if self._exposure(conn) + reserved > settings["cap"]:
                raise BudgetError("Maximum possible charge would exceed the hard cap")
            try:
                conn.execute("""INSERT INTO requests
                    (request_id,created_at,condition,task,model,max_input,max_output,reserved,status,price_json)
                    VALUES (?,?,?,?,?,?,?,?,?,?)""", (request_id, _now(), condition, task, price.model,
                    max_input_tokens, max_output_tokens, reserved, "reserved", json.dumps(price.__dict__, sort_keys=True)))
            except sqlite3.IntegrityError as exc:
                raise BudgetError("Duplicate request_id; do not send the request again") from exc
        self.export_csv()  # Failure here leaves funds reserved and prevents call().
        return Reservation(request_id, max_input_tokens, max_output_tokens, _usd(reserved))

    def mark_usage_missing(self, request_id, *, note="usage_missing"):
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            count = conn.execute("UPDATE requests SET status='usage_missing', note=?, finished_at=? WHERE request_id=? AND actual IS NULL",
                                 (note, _now(), request_id)).rowcount
            if count != 1:
                raise BudgetError("Unknown or already settled request")
        self.export_csv()

    def settle(self, request_id, *, input_tokens, output_tokens):
        try:
            _tokens(input_tokens)
            _tokens(output_tokens)
        except (ValueError, TypeError) as exc:
            self.mark_usage_missing(request_id, note="invalid_usage")
            raise UsageMissing("Actual provider usage is absent or invalid; new calls blocked") from exc
        overrun = False
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM requests WHERE request_id=?", (request_id,)).fetchone()
            if row is None or row["actual"] is not None:
                raise BudgetError("Unknown or already settled request")
            price = Price(**json.loads(row["price_json"]))
            actual = price.charge(input_tokens, output_tokens)
            overrun = input_tokens > row["max_input"] or output_tokens > row["max_output"] or actual > row["reserved"]
            conn.execute("UPDATE requests SET input_tokens=?,output_tokens=?,actual=?,status=?,finished_at=? WHERE request_id=?",
                         (input_tokens, output_tokens, actual, "bound_violation" if overrun else "settled", _now(), request_id))
            if overrun:
                conn.execute("UPDATE settings SET blocked='provider_usage_exceeded_reserved_bound' WHERE id=1")
        self.export_csv()
        if overrun:
            raise BudgetError("Provider usage exceeded enforced bounds; actual cost recorded and ledger blocked")
        return _usd(actual)

    def call(self, *, invoke, usage, **reservation_args):
        """invoke(Reservation) makes exactly one request; usage(response)->(in,out).

        Adapter MUST disable automatic retries and enforce both token bounds,
        including reasoning tokens. A different paid retry needs a new reserve.
        Do not log responses or exception messages here (they may contain keys).
        """
        reservation = self.reserve(**reservation_args)
        try:
            response = invoke(reservation)
            input_tokens, output_tokens = usage(response)
        except BaseException as exc:
            self.mark_usage_missing(reservation.request_id, note=type(exc).__name__)
            raise
        self.settle(reservation.request_id, input_tokens=input_tokens, output_tokens=output_tokens)
        return response

    def snapshot(self):
        with self._connect() as conn:
            conn.execute("BEGIN")
            settings = conn.execute("SELECT * FROM settings WHERE id=1").fetchone()
            rows = conn.execute("SELECT * FROM requests ORDER BY created_at,request_id").fetchall()
            missing = any(r["actual"] is None for r in rows)
            return {"cap_usd": _usd(settings["cap"]), "opening_spend_usd": _usd(settings["opening"]),
                    "exposure_usd": _usd(self._exposure(conn)), "requests": len(rows),
                    "actual_request_cost_usd": None if missing else _usd(sum(r["actual"] for r in rows)),
                    "blocked": bool(settings["blocked"] or any(r["status"] == "usage_missing" for r in rows)),
                    "unresolved_requests": [r["request_id"] for r in rows if r["actual"] is None]}

    def export_csv(self):
        # Same writer lock as reserve/settle; concurrent exports cannot clobber
        # newer rows. SQLite remains authoritative after interrupted exports.
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute("SELECT * FROM requests ORDER BY created_at,request_id").fetchall()
            temporary = self.csv_path.with_suffix(".csv.tmp")
            with temporary.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("request_id", "time_utc", "finished_utc", "condition", "task", "model",
                                 "input_tokens", "output_tokens", "cost_usd", "reserved_usd", "status", "price_source", "note"))
                for row in rows:
                    writer.writerow((row["request_id"], row["created_at"], row["finished_at"], row["condition"], row["task"],
                                     row["model"], row["input_tokens"], row["output_tokens"], _usd(row["actual"]), _usd(row["reserved"]),
                                     row["status"], json.loads(row["price_json"])["source"], row["note"]))
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, self.csv_path)
