"""Append-only versions and immutable, content-addressed snapshots (stdlib only)."""

from dataclasses import dataclass
import json
from pathlib import Path

from .schema import SCHEMA_VERSION, canonical, digest, validate_record


class FrozenError(RuntimeError):
    pass


def record_key(row):
    return row["record_id"], row["version"]


def source_closure(records):
    """Include all evidence, ancestors and earlier versions; unknowns stay unknown."""
    lookup = {record_key(row): row for row in records}
    resolved, visiting = {}, set()

    def visit(key):
        if key in resolved:
            return resolved[key]
        if key not in lookup or key in visiting:
            raise ValueError(f"Missing or cyclic lineage: {key}")
        visiting.add(key)
        row = lookup[key]
        tasks = set(row["source_task_ids"] or [])
        complete = row["source_task_ids"] is not None and row["lineage"] is not None
        for evidence in row["evidence"] or []:
            tasks.update(evidence["source_task_ids"] or [])
            complete = complete and evidence["source_task_ids"] is not None
        parents = {record_key(parent) for parent in row["lineage"] or []}
        if row["version"] > 1:
            parents.add((row["record_id"], row["version"] - 1))
        for parent in sorted(parents):
            inherited, known = visit(parent)
            tasks.update(inherited)
            complete = complete and known
        visiting.remove(key)
        resolved[key] = (tuple(sorted(tasks)), complete)
        return resolved[key]

    for key in sorted(lookup):
        visit(key)
    return resolved


@dataclass(frozen=True)
class Snapshot:
    """Immutable JSON string internally; callers receive detached dictionaries."""

    _json: str

    def __post_init__(self):
        data = json.loads(self._json)
        if (set(data) != {"schema_version", "success_only", "records"}
                or type(data["schema_version"]) is not int
                or data["schema_version"] != SCHEMA_VERSION
                or type(data["success_only"]) is not bool
                or not isinstance(data["records"], list)):
            raise ValueError("Invalid snapshot format")
        records = [validate_record(row) for row in data["records"]]
        keys = [record_key(row) for row in records]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate record version in snapshot")
        if data["success_only"] and any(row["outcome"] != "success" for row in records):
            raise ValueError("C1 store contains a non-success")
        source_closure(records)
        data["records"] = sorted(records, key=record_key)
        object.__setattr__(self, "_json", canonical(data))

    @property
    def snapshot_id(self):
        return "sha256:" + digest(self._json)

    def to_dict(self):
        return json.loads(self._json)

    def records(self, *, active_only=False):
        rows = self.to_dict()["records"]
        if not active_only:
            return rows
        active = {row["record_id"]: row for row in rows}
        return [active[key] for key in sorted(active)]

    def save(self, path):
        """Create once; never overwrite an existing snapshot with different content."""
        path = Path(path)
        envelope = canonical({"snapshot_id": self.snapshot_id, "payload": self.to_dict()}) + "\n"
        try:
            with path.open("x", encoding="utf-8", newline="\n") as output:
                output.write(envelope)
        except FileExistsError:
            if path.read_text(encoding="utf-8") != envelope:
                raise FrozenError(f"Refusing to change a pinned snapshot: {path}")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if set(data) != {"snapshot_id", "payload"}:
            raise ValueError("Invalid snapshot envelope")
        snapshot = cls(canonical(data["payload"]))
        if snapshot.snapshot_id != data["snapshot_id"]:
            raise ValueError("Snapshot hash mismatch")
        return snapshot


class MemoryStore:
    """Single-writer in-memory training store. freeze() is permanent for this instance."""

    def __init__(self, *, success_only=False):
        if type(success_only) is not bool:
            raise ValueError("success_only must be boolean")
        self._success_only = success_only
        self._records = {}
        self._frozen = False

    @property
    def frozen(self):
        return self._frozen

    def add(self, record):
        if self._frozen:
            raise FrozenError("Held-out evaluation store is frozen")
        row = validate_record(record)
        if self._success_only and row["outcome"] != "success":
            raise ValueError("C1 store accepts only successful records")
        key = record_key(row)
        versions = [version for ident, version in self._records if ident == key[0]]
        if key[1] != max(versions, default=0) + 1:
            raise ValueError("Record versions must be appended consecutively, starting at 1")
        for parent in row["lineage"] or []:
            if record_key(parent) not in self._records:
                raise ValueError("Lineage must reference an existing exact record version")
        candidate = [json.loads(value) for value in self._records.values()] + [row]
        source_closure(candidate)
        self._records[key] = canonical(row)
        return json.loads(self._records[key])

    def snapshot(self):
        return Snapshot(canonical({"schema_version": SCHEMA_VERSION,
                                   "success_only": self._success_only,
                                   "records": [json.loads(self._records[key])
                                               for key in sorted(self._records)]}))

    def freeze(self):
        snapshot = self.snapshot()
        self._frozen = True
        return snapshot

    @classmethod
    def from_snapshot(cls, snapshot):
        """Reopening a published snapshot never silently restores write permission."""
        store = cls(success_only=snapshot.to_dict()["success_only"])
        store._records = {record_key(row): canonical(row) for row in snapshot.records()}
        store._frozen = True
        return store
