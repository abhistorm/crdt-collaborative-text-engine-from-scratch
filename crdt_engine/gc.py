"""Tombstone garbage collection.

Deleted characters remain as tombstones because concurrent inserts may use
them as parents.  A tombstone can be physically removed once it is
*causally stable* -- every replica has observed the delete -- and no
in-flight operation still references it (in practice: collect after a full
sync round, when all clocks agree).  Children are spliced into the removed
node's slot in its parent's child list, which preserves the visible
document order exactly, so non-leaf tombstones can be collected too.  All
replicas should collect the same stable set so their trees stay identical.

Stability is expressed as a *stable clock*: the component-wise minimum of
all replicas' vector clocks.  A delete by ``(site, counter)`` is stable when
``stable_clock[site] >= counter``.
"""
from __future__ import annotations

from typing import Dict, Iterable

from .ids import VectorClock
from .replica import Replica


def stable_clock(clocks: Iterable[VectorClock]) -> VectorClock:
    """Component-wise minimum across replica clocks."""
    clocks = list(clocks)
    if not clocks:
        return VectorClock()
    sites = set()
    for clock in clocks:
        sites.update(clock.sites())
    return VectorClock({site: min(c.get(site) for c in clocks) for site in sites})


def collect_garbage(replica: Replica, stable: VectorClock) -> Dict[str, int]:
    """Remove causally-stable tombstones from ``replica``.

    Returns counts: tombstones before/after and nodes removed.  The visible
    text is guaranteed unchanged.
    """
    seq = replica.sequence
    before = seq.tombstone_count
    removed = 0
    progress = True
    while progress:
        progress = False
        for node in list(seq.nodes.values()):
            if not node.tombstone:
                continue
            if node.deleted_by is None:
                continue
            if stable.get(node.deleted_by.site) < node.deleted_by.counter:
                continue  # not yet causally stable everywhere
            if seq.remove_node(node.node_id):
                removed += 1
                progress = True
    return {
        "tombstones_before": before,
        "tombstones_after": seq.tombstone_count,
        "removed": removed,
    }
