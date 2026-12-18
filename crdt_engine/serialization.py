"""Snapshot serialisation: a replica's full state as JSON bytes.

A snapshot contains every node (including tombstones and child ordering via
parent pointers), the vector clock, and the set of seen operation ids, so a
restored replica can keep editing and correctly deduplicate / causally order
operations that arrive afterwards.  Snapshot size is also the honest way to
measure per-character metadata overhead.
"""
from __future__ import annotations

import json

from .ids import OpId, VectorClock
from .replica import Replica


def snapshot(replica: Replica) -> bytes:
    seq = replica.sequence
    payload = {
        "site_id": replica.site_id,
        "clock": replica.clock.to_dict(),
        "seen": sorted([op_id.to_list() for op_id in replica._seen]),
        "nodes": [
            {
                "id": node.node_id.to_list(),
                "parent": node.parent_id.to_list(),
                "char": node.char,
                "tombstone": node.tombstone,
                "deleted_by": node.deleted_by.to_list() if node.deleted_by else None,
            }
            for node in seq.ordered_nodes()
        ],
    }
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def restore(raw: bytes, site_id: str | None = None) -> Replica:
    """Rebuild a replica from snapshot bytes.

    Pass a new ``site_id`` to fork the document under a fresh identity (the
    usual "new collaborator joins from a snapshot" flow); the clock is kept
    so causal delivery still works, and the new site starts its own counter.
    """
    payload = json.loads(raw.decode("utf-8"))
    replica = Replica(site_id or payload["site_id"])
    # Insert parents before children: snapshot order is document order, in
    # which a parent always precedes its children.
    for entry in payload["nodes"]:
        node_id = OpId.from_list(entry["id"])
        parent_id = OpId.from_list(entry["parent"])
        replica.sequence.insert_node(node_id, parent_id, entry["char"])
        if entry["tombstone"]:
            deleted_by = OpId.from_list(entry["deleted_by"]) if entry.get("deleted_by") else None
            replica.sequence.set_tombstone(node_id, True, by=deleted_by)
    replica.clock = VectorClock.from_dict(payload["clock"])
    replica._seen = {OpId.from_list(item) for item in payload["seen"]}
    return replica
