"""A sequence CRDT for collaborative text editing, built from scratch.

RGA-style character tree, vector-clock causal delivery with out-of-order
buffering, tombstones with causally-stable garbage collection, undo as
ordinary operations, snapshot serialisation, and a simulated network with
latency, reordering, duplication and partitions.
"""
from .baselines import LWWDocument, central_sequencer_simulation, lww_concurrent_storm
from .gc import collect_garbage, stable_clock
from .ids import ROOT, OpId, VectorClock
from .network import SimulatedNetwork
from .ops import Operation
from .replica import Replica
from .sequence import SequenceCRDT
from .serialization import restore, snapshot

__all__ = [
    "ROOT",
    "LWWDocument",
    "OpId",
    "Operation",
    "Replica",
    "SequenceCRDT",
    "SimulatedNetwork",
    "VectorClock",
    "central_sequencer_simulation",
    "collect_garbage",
    "lww_concurrent_storm",
    "restore",
    "snapshot",
    "stable_clock",
]
