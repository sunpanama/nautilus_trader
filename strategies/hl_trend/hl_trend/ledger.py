"""
Append-only, hash-chained trade ledger (JSON Lines).

Same idea as the approval-records ledger in the ``hq`` repo: every record
carries the hash of the record before it, so editing, deleting or reordering
any past line breaks ``verify_chain()`` from that point on.

Each line:
    {"seq": 12, "ts": "...", "kind": "fill", "data": {...},
     "prev_hash": "<64 hex>", "hash": "<64 hex>"}

hash = sha256(canonical JSON of the record without "hash").

What this proves: the file has not been altered since each line was written,
given you trust the latest hash. Publish the head hash somewhere you cannot
rewrite (a git commit, a message to yourself, on-chain memo) to anchor it.
Hyperliquid fills are public on-chain, so ``reconcile`` can independently
check that the ledger's fills match the exchange's.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from datetime import UTC
from datetime import datetime
from pathlib import Path


GENESIS = "0" * 64


class LedgerError(RuntimeError):
    pass


def _canonical(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


def record_hash(record: dict) -> str:
    body = {k: v for k, v in record.items() if k != "hash"}
    return hashlib.sha256(_canonical(body)).hexdigest()


def iter_records(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise LedgerError(f"line {lineno}: not valid JSON") from exc


def verify_chain(path: Path) -> tuple[bool, int, str]:
    """
    Returns (ok, records_checked, message). Stops at the first bad record.
    """
    prev = GENESIS
    n = 0
    try:
        for n, rec in enumerate(iter_records(path), 1):
            if rec.get("seq") != n:
                return False, n, f"record {n}: seq is {rec.get('seq')}, expected {n}"
            if rec.get("prev_hash") != prev:
                return False, n, f"record {n}: prev_hash does not match record {n - 1}"
            if record_hash(rec) != rec.get("hash"):
                return False, n, f"record {n}: content does not match its hash (edited?)"
            prev = rec["hash"]
    except LedgerError as exc:
        return False, n, str(exc)
    return True, n, f"ok: {n} records, head {prev}"


class Ledger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ok, n, msg = verify_chain(path)
        if not ok:
            raise LedgerError(f"refusing to append to a broken ledger: {msg}")
        self.seq = n
        self.head = GENESIS
        for rec in iter_records(path):
            self.head = rec["hash"]

    def append(self, kind: str, data: dict) -> dict:
        rec = {
            "seq": self.seq + 1,
            "ts": datetime.now(UTC).isoformat(),
            "kind": kind,
            "data": data,
            "prev_hash": self.head,
        }
        rec["hash"] = record_hash(rec)
        line = json.dumps(rec, sort_keys=True, default=str) + "\n"
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line.encode())
            os.fsync(fd)
        finally:
            os.close(fd)
        self.seq += 1
        self.head = rec["hash"]
        return rec
