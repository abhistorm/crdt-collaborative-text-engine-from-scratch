"""A replica: sequence CRDT + vector clock + causal delivery buffer + undo.

Local edits create operations, apply them immediately (local-first: the user
never waits for the network) and return them for broadcast.  Remote
operations go through :meth:`Replica.receive`, which

* drops duplicates (idempotence -- safe under at-least-once delivery),
* buffers operations whose causal dependencies have not arrived yet
  (out-of-order delivery), and
* flushes the buffer whenever an application unblocks waiting operations.
"""
from __future__ import annotations

from typing import List, Optional, Set, Tuple

from .ids import OpId, VectorClock
from .ops import Operation
from .sequence import SequenceCRDT


class Replica:
    def __init__(self, site_id: str):
        if not site_id:
            raise ValueError("site_id must be non-empty")
        self.site_id = site_id
        self.sequence = SequenceCRDT()
        self.clock = VectorClock()
        self._seen: Set[OpId] = set()
        self._buffer: List[Operation] = []
        self._buffered_ids: Set[OpId] = set()
        # Undo stack entries: (kind, target_id) for this replica's own edits.
        self._undo_stack: List[Tuple[str, OpId]] = []
        self.stats = {"applied": 0, "duplicates_dropped": 0, "buffered_total": 0}

    # ------------------------------------------------------------------ #
    # Local editing
    # ------------------------------------------------------------------ #
    def _next_op(self, kind: str, **kwargs) -> Operation:
        deps = self.clock.to_dict()
        counter = self.clock.tick(self.site_id)
        op = Operation(kind=kind, op_id=OpId(self.site_id, counter), deps=deps, **kwargs)
        self._apply(op)
        return op

    def insert(self, pos: int, text: str) -> List[Operation]:
        """Insert a string at visible position ``pos``; one op per character."""
        ops: List[Operation] = []
        parent = self.sequence.parent_for_position(pos)
        for char in text:
            op = self._next_op("insert", parent_id=parent, char=char)
            parent = op.op_id  # next character chains after this one
            self._undo_stack.append(("insert", op.op_id))
            ops.append(op)
        return ops

    def delete(self, pos: int, count: int = 1) -> List[Operation]:
        """Delete ``count`` visible characters starting at ``pos``."""
        targets = [self.sequence.node_at_position(pos + i).node_id for i in range(count)]
        ops: List[Operation] = []
        for target in targets:
            op = self._next_op("delete", target_id=target)
            self._undo_stack.append(("delete", target))
            ops.append(op)
        return ops

    def undo(self) -> Optional[Operation]:
        """Undo this replica's most recent local edit, as a new operation.

        Undoing an insert tombstones the character; undoing a delete restores
        it.  Because the undo is itself a normal operation it propagates and
        converges like any other edit.  Returns None if nothing to undo.
        """
        if not self._undo_stack:
            return None
        kind, target = self._undo_stack.pop()
        if kind == "insert":
            return self._next_op("delete", target_id=target)
        return self._next_op("restore", target_id=target)

    # ------------------------------------------------------------------ #
    # Remote delivery
    # ------------------------------------------------------------------ #
    def receive(self, op: Operation) -> bool:
        """Deliver a remote operation.  True if applied now, False if the
        operation was a duplicate or had to be buffered."""
        if op.op_id in self._seen or op.op_id in self._buffered_ids:
            self.stats["duplicates_dropped"] += 1
            return False
        if not self._deliverable(op):
            self._buffer.append(op)
            self._buffered_ids.add(op.op_id)
            self.stats["buffered_total"] += 1
            return False
        self._apply(op)
        self._flush_buffer()
        return True

    def _deliverable(self, op: Operation) -> bool:
        if not self.clock.dominates(op.deps):
            return False
        # Belt and braces: the referenced node must exist.  Causal deps
        # normally guarantee this; GC of stable leaf tombstones cannot remove
        # a node a future op references (future parents/targets are visible).
        ref = op.parent_id if op.kind == "insert" else op.target_id
        return ref in self.sequence.nodes

    def _apply(self, op: Operation) -> None:
        if op.kind == "insert":
            self.sequence.insert_node(op.op_id, op.parent_id, op.char)
        elif op.kind == "delete":
            self.sequence.set_tombstone(op.target_id, True, by=op.op_id)
        else:  # restore
            self.sequence.set_tombstone(op.target_id, False, by=None)
        self._seen.add(op.op_id)
        self.clock.merge(op.deps)
        self.clock.update(op.site, op.op_id.counter)
        self.stats["applied"] += 1

    def _flush_buffer(self) -> None:
        progress = True
        while progress:
            progress = False
            remaining: List[Operation] = []
            for op in self._buffer:
                if self._deliverable(op):
                    self._buffered_ids.discard(op.op_id)
                    self._apply(op)
                    progress = True
                else:
                    remaining.append(op)
            self._buffer = remaining

    # ------------------------------------------------------------------ #
    # Views / helpers
    # ------------------------------------------------------------------ #
    def text(self) -> str:
        return self.sequence.text()

    def __len__(self) -> int:
        return len(self.sequence)

    @property
    def buffered_count(self) -> int:
        return len(self._buffer)

    @property
    def seen_count(self) -> int:
        return len(self._seen)
