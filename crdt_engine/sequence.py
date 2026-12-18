"""The RGA-style sequence CRDT core.

Data model
----------
Each character is a node with a globally unique id, a *parent* pointer to the
character it was inserted after (or the root sentinel), the character itself,
and a tombstone flag.  Children of a node are kept sorted in descending
``(counter, site)`` order -- newest sibling first.  The document text is a
pre-order depth-first traversal from the root, skipping tombstoned nodes.

Why this converges: the set of nodes and parent pointers is identical on
every replica once the same operations have been delivered (operations are
idempotent and inserts/deletes commute), and the traversal order is a pure
deterministic function of that set.  Delivery order therefore cannot affect
the final text -- only *which* operations have arrived matters.

Why newest-sibling-first: a local insert at position ``p`` uses the visible
character at ``p-1`` as parent.  Being the newest child of that parent, the
new node is visited immediately after the parent in the traversal, i.e.
exactly at position ``p`` -- local editing behaves like a plain string.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .ids import ROOT, OpId


@dataclass
class Node:
    node_id: OpId
    parent_id: OpId
    char: str
    tombstone: bool = False
    deleted_by: Optional[OpId] = None
    children: List[OpId] = field(default_factory=list)


class SequenceCRDT:
    """The replicated sequence itself (no clocks / networking -- see Replica)."""

    def __init__(self):
        self.nodes: Dict[OpId, Node] = {ROOT: Node(ROOT, ROOT, "")}
        self._visible_count = 0
        self._last_visible_id = None  # append fast-path cache

    # ------------------------------------------------------------------ #
    # Mutation (assumes causal preconditions already checked by Replica)
    # ------------------------------------------------------------------ #
    def insert_node(self, node_id: OpId, parent_id: OpId, char: str) -> bool:
        """Insert a character node.  Returns False if already present."""
        if node_id in self.nodes:
            return False
        if parent_id not in self.nodes:
            raise KeyError(f"parent {parent_id} not present")
        self.nodes[node_id] = Node(node_id, parent_id, char)
        siblings = self.nodes[parent_id].children
        # Keep children sorted descending by (counter, site).
        key = node_id.sort_key()
        lo, hi = 0, len(siblings)
        while lo < hi:
            mid = (lo + hi) // 2
            if siblings[mid].sort_key() > key:
                lo = mid + 1
            else:
                hi = mid
        siblings.insert(lo, node_id)
        if self._visible_count == 0 or parent_id == self._last_visible_id:
            # A visible child of the last visible node becomes the new last
            # visible node (anything after the parent was tombstone-only).
            self._last_visible_id = node_id
        self._visible_count += 1
        return True

    def set_tombstone(self, target_id: OpId, deleted: bool, by: Optional[OpId]) -> bool:
        node = self.nodes.get(target_id)
        if node is None or target_id == ROOT:
            return False
        changed = node.tombstone != deleted
        if changed:
            self._visible_count += -1 if deleted else 1
            if deleted and target_id == self._last_visible_id:
                self._last_visible_id = None
            if not deleted:
                self._last_visible_id = None  # restored node may be last
        node.tombstone = deleted
        node.deleted_by = by if deleted else None
        return changed

    def remove_node(self, node_id: OpId) -> bool:
        """Physically drop a tombstone node (garbage collection).

        The node's children are spliced into its slot in its parent's child
        list.  Pre-order traversal visits a node, then its children's
        subtrees, then its next sibling -- so splicing the children into the
        node's slot preserves the visible document order exactly.  Callers
        must only collect causally stable tombstones (see gc.py), and every
        replica should collect consistently.
        """
        node = self.nodes.get(node_id)
        if node is None or node_id == ROOT or not node.tombstone:
            return False
        parent = self.nodes.get(node.parent_id)
        if parent is not None:
            idx = parent.children.index(node_id)
            parent.children[idx:idx + 1] = node.children
            for child_id in node.children:
                self.nodes[child_id].parent_id = node.parent_id
        del self.nodes[node_id]
        return True

    # ------------------------------------------------------------------ #
    # Views
    # ------------------------------------------------------------------ #
    def ordered_nodes(self) -> List[Node]:
        """All nodes (incl. tombstones) in document order, excluding root."""
        out: List[Node] = []
        stack: List[OpId] = list(reversed(self.nodes[ROOT].children))
        while stack:
            nid = stack.pop()
            node = self.nodes[nid]
            out.append(node)
            for child in reversed(node.children):
                stack.append(child)
        return out

    def visible_nodes(self) -> List[Node]:
        return [n for n in self.ordered_nodes() if not n.tombstone]

    def text(self) -> str:
        return "".join(n.char for n in self.ordered_nodes() if not n.tombstone)

    def __len__(self) -> int:
        return self._visible_count

    @property
    def tombstone_count(self) -> int:
        return sum(1 for n in self.nodes.values() if n.tombstone)

    @property
    def node_count(self) -> int:
        return len(self.nodes) - 1  # minus root

    def parent_for_position(self, pos: int) -> OpId:
        """Parent id for an insert at visible position ``pos``."""
        if pos < 0 or pos > self._visible_count:
            raise IndexError(
                f"insert position {pos} out of range 0..{self._visible_count}")
        if pos == 0:
            return ROOT
        if pos == self._visible_count:
            if self._last_visible_id is None:
                self._last_visible_id = self.node_at_position(pos - 1).node_id
            return self._last_visible_id
        return self.node_at_position(pos - 1).node_id

    def node_at_position(self, pos: int) -> Node:
        if pos < 0 or pos >= self._visible_count:
            raise IndexError(
                f"position {pos} out of range 0..{self._visible_count - 1}")
        seen = -1
        stack: List[OpId] = list(reversed(self.nodes[ROOT].children))
        while stack:
            node = self.nodes[stack.pop()]
            if not node.tombstone:
                seen += 1
                if seen == pos:
                    return node
            for child in reversed(node.children):
                stack.append(child)
        raise IndexError(pos)  # pragma: no cover - count guarantees a hit
