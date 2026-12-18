"""Operation identifiers and vector clocks.

Every operation in the system is identified by ``(site_id, counter)`` where
``counter`` is a per-site strictly increasing integer starting at 1.  The pair
is globally unique without any coordination, which is the foundation that lets
replicas generate operations while partitioned.

A :class:`VectorClock` maps site ids to the highest counter observed from
that site.  It is used for causal delivery: an operation carries the clock of
its creator at creation time (its causal dependencies) and a receiver only
applies it once its own clock dominates those dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

ROOT_ID: Tuple[str, int] = ("", 0)


@dataclass(frozen=True, order=True)
class OpId:
    """Globally unique operation / character identifier.

    Ordering is by ``(counter, site)`` -- counter first so that, between two
    siblings in the sequence tree, the more recently created one sorts first
    under the RGA rule used in :mod:`crdt_engine.sequence`.  ``site`` breaks
    ties deterministically so every replica orders concurrent inserts
    identically.
    """

    site: str
    counter: int

    def sort_key(self) -> Tuple[int, str]:
        return (self.counter, self.site)

    def to_list(self) -> list:
        return [self.site, self.counter]

    @classmethod
    def from_list(cls, data) -> "OpId":
        return cls(site=str(data[0]), counter=int(data[1]))

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.site}:{self.counter}"


ROOT = OpId("", 0)


class VectorClock:
    """A vector clock: site id -> highest counter observed from that site."""

    def __init__(self, initial: Dict[str, int] | None = None):
        self._clock: Dict[str, int] = dict(initial or {})

    def get(self, site: str) -> int:
        return self._clock.get(site, 0)

    def tick(self, site: str) -> int:
        self._clock[site] = self.get(site) + 1
        return self._clock[site]

    def update(self, site: str, counter: int) -> None:
        if counter > self.get(site):
            self._clock[site] = counter

    def merge(self, other: "VectorClock | Dict[str, int]") -> None:
        items = other._clock.items() if isinstance(other, VectorClock) else other.items()
        for site, counter in items:
            self.update(site, int(counter))

    def dominates(self, other: "VectorClock | Dict[str, int]") -> bool:
        """True if this clock is >= ``other`` component-wise."""
        items = other._clock.items() if isinstance(other, VectorClock) else other.items()
        return all(self.get(site) >= int(counter) for site, counter in items)

    def copy(self) -> "VectorClock":
        return VectorClock(self._clock)

    def to_dict(self) -> Dict[str, int]:
        return dict(self._clock)

    @classmethod
    def from_dict(cls, data: Dict[str, int]) -> "VectorClock":
        return cls({str(k): int(v) for k, v in (data or {}).items()})

    def sites(self) -> Iterable[str]:
        return self._clock.keys()

    def __eq__(self, other) -> bool:
        if isinstance(other, VectorClock):
            return self._clock == other._clock
        if isinstance(other, dict):
            return self._clock == other
        return NotImplemented

    def __repr__(self) -> str:
        return f"VectorClock({self._clock!r})"
