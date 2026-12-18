"""Operation types exchanged between replicas.

Three operation kinds exist:

* ``insert``  -- create a character node after a parent (predecessor) node.
* ``delete``  -- tombstone a character node (the node stays so concurrent
  inserts that reference it as parent still have somewhere to attach).
* ``restore`` -- clear a tombstone; this is how undoing a delete is expressed
  as a normal, causally-delivered operation rather than local state surgery.

Every operation carries ``deps``: the creator's vector clock *before* the
operation.  A receiver may apply the operation only when its clock dominates
``deps``, which guarantees the parent/target node already exists locally.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, Optional

from .ids import OpId


@dataclass(frozen=True)
class Operation:
    kind: str  # "insert" | "delete" | "restore"
    op_id: OpId
    deps: Dict[str, int] = field(default_factory=dict)
    parent_id: Optional[OpId] = None   # insert only
    target_id: Optional[OpId] = None   # delete / restore only
    char: Optional[str] = None         # insert only

    def __post_init__(self):
        if self.kind not in ("insert", "delete", "restore"):
            raise ValueError(f"unknown operation kind: {self.kind!r}")
        if self.kind == "insert":
            if self.parent_id is None or self.char is None or len(self.char) != 1:
                raise ValueError("insert needs a parent_id and a single char")
        else:
            if self.target_id is None:
                raise ValueError(f"{self.kind} needs a target_id")

    @property
    def site(self) -> str:
        return self.op_id.site

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "id": self.op_id.to_list(),
            "deps": dict(self.deps),
            "parent": self.parent_id.to_list() if self.parent_id else None,
            "target": self.target_id.to_list() if self.target_id else None,
            "char": self.char,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Operation":
        return cls(
            kind=data["kind"],
            op_id=OpId.from_list(data["id"]),
            deps={str(k): int(v) for k, v in (data.get("deps") or {}).items()},
            parent_id=OpId.from_list(data["parent"]) if data.get("parent") else None,
            target_id=OpId.from_list(data["target"]) if data.get("target") else None,
            char=data.get("char"),
        )

    def to_bytes(self) -> bytes:
        """Compact JSON wire encoding (used for overhead measurements)."""
        return json.dumps(self.to_dict(), separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    @classmethod
    def from_bytes(cls, raw: bytes) -> "Operation":
        return cls.from_dict(json.loads(raw.decode("utf-8")))
