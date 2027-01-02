"""The chunk scheduler's contract with visuals and caches.

The scheduler core knows keys, classes, ranks, tiers, states and slots, and
nothing about textures, LUTs or zarr.  A visual describes what it wants with
one `DesiredSet` per cache, and each cache is a `Residency`
that writes arrived data into a slot and decides what to draw.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import numpy as np

from cellier.events._events import loading_stage, sum_intermediate

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence


class ChunkState(enum.IntEnum):
    """Where a record is in its life."""

    QUEUED = 0
    FETCHING = 1
    ARRIVED = 2
    RESIDENT = 3
    FAILED = 4


class Tier(enum.IntEnum):
    """How much the latest pass wants a record; higher is more.

    The values are part of the scheduler's recorded traces
    (``tests/render/scheduling/trace_baseline.json``), so they stay fixed.
    """

    #: An earlier pass wanted the record and the latest one did not.  A
    #: resident is kept until a commit needs its slot.  Backstop bricks are
    #: evicted last, the rest least recently wanted first
    #: (``recent_importance`` in ``_core``).
    RECENT = 0
    #: The latest pass wants the record.
    VISIBLE = 2


class ChunkClass(enum.IntEnum):
    """The request class: a priority, where higher is more important.

    ``TARGET`` and ``BACKSTOP`` are the two ends.  The values between them
    are plain integers: an intermediate stage of offset ``k`` (``k`` levels
    coarser than the target) has class ``k``, so a coarser stage, which is
    cheaper, loads first.  The registry column is ``uint8``, so an offset
    is at most 254.  Nothing assumes how many classes there are.
    """

    TARGET = 0
    BACKSTOP = 255


class PlanMode(enum.Enum):
    """What a planner should emit."""

    FULL = "full"
    BACKSTOP_ONLY = "backstop_only"


@dataclass(frozen=True, slots=True)
class CachePolicy:
    """How the scheduler treats one cache's reads; declared by its adapter.

    Read once, when the cache is registered (like ``n_slots``).  The default
    is what an image or labels atlas wants, and is the scheduler's behaviour
    before policies existed.

    Parameters
    ----------
    max_target_fetching : int or None
        At most this many ``TARGET`` reads of the cache in flight at once,
        wanted or not.  A read is never cancelled, so this is what stops a
        slow target read (a whole mesh level) from being started again for
        every newer request.  A ``BACKSTOP`` read is never held by it, so a
        coarse read can start beside a target read still in flight.  A
        capped cache also waits to start a target read while a ``VISIBLE``
        backstop arrival of its own waits for its commit round.  ``None`` is
        no cap.
    resource : {"io", "compute"}
        What a read of the cache occupies.  ``"io"`` reads share
        ``SchedulerConfig.max_in_flight`` and the backstop lane.
        ``"compute"`` reads (work done in an executor) count against
        ``SchedulerConfig.compute_budget`` instead, and take neither.
    retry_max_attempts : int or None
        Reads of a key before it is given up; ``None`` uses
        ``SchedulerConfig.retry_max_attempts``.
    retry_on_pass : bool
        Whether a later pass that wants a given-up key grants it one more
        attempt.  ``True`` suits a store that may have been unreachable.
        ``False`` suits a read that fails the same way every time: the key
        is tried again only when its store is invalidated.
    commit_stale : bool
        Whether a result an invalidation makes stale is still shown, as kept, until
        its re-read lands.  A read invalidated in flight, and an arrival an
        invalidation hits before its commit round, are both handed to the adapter's
        ``write_kept`` in the next commit round instead of being dropped; the record
        is requeued either way.  Only for a whole-item cache under a change stream
        (in-memory data being painted), whose adapter implements ``write_kept``.
    """

    max_target_fetching: int | None = None
    resource: Literal["io", "compute"] = "io"
    retry_max_attempts: int | None = None
    retry_on_pass: bool = True
    commit_stale: bool = False

    def __post_init__(self) -> None:
        """Reject values the scheduler cannot honour."""
        if self.max_target_fetching is not None and self.max_target_fetching < 1:
            raise ValueError(
                f"max_target_fetching must be at least 1 or None, got "
                f"{self.max_target_fetching}."
            )
        if self.resource not in ("io", "compute"):
            raise ValueError(
                f"resource must be 'io' or 'compute', got {self.resource!r}."
            )
        if self.retry_max_attempts is not None and self.retry_max_attempts < 1:
            raise ValueError(
                f"retry_max_attempts must be at least 1 or None, got "
                f"{self.retry_max_attempts}."
            )


#: The policy of a cache whose adapter declares none.
DEFAULT_CACHE_POLICY = CachePolicy()


@dataclass(frozen=True, slots=True, eq=False)
class DesiredSet:
    """What a planner wants for one cache, in load order.

    Parameters
    ----------
    cache_id : int
        The cache the keys belong to; registered with the scheduler.
    keys : np.ndarray
        ``int64``, unique, in load order: the backstop block first, then
        each intermediate stage, then the target.  A key's position is its
        rank, which is its priority within its class.  At most ``n_slots -
        1`` keys, so that while one wanted record is being committed a
        free or ``RECENT`` slot always exists.
    cls : np.ndarray
        ``uint8`` priority per key (`ChunkClass`): ``BACKSTOP``,
        ``TARGET``, or a stage's offset.
    slice_ids : np.ndarray
        ``int32`` interned collapsed selection per key, used to order the
        background by slice.
    build_request : Callable[[np.ndarray], Sequence[Any]]
        Keys to store requests, one per key, vectorised over a batch.
    store : Any
        Serves ``await store.get_data(request)``.  Its ``id`` names it to
        `ChunkScheduler.invalidate`.
    n_truncated_target : int
        Target keys the planner dropped to fit the cache (progress).
    n_truncated_backstop : int
        Backstop keys the planner dropped under its slot cap (progress).
    n_truncated_intermediate : int
        Intermediate-stage keys the planner dropped under the stages' slot
        cap (progress).
    intermediate_offsets : tuple of int
        The stages the plan was made with, coarse to fine, so progress
        reports a stage that is empty for this view too.  A class between
        the two named ones that is not listed is still counted.
    """

    cache_id: int
    keys: np.ndarray
    cls: np.ndarray
    slice_ids: np.ndarray
    build_request: Callable[[np.ndarray], Sequence[Any]]
    store: Any
    n_truncated_target: int = 0
    n_truncated_backstop: int = 0
    n_truncated_intermediate: int = 0
    intermediate_offsets: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Coerce the arrays and check that they line up."""
        keys = np.ascontiguousarray(self.keys, dtype=np.int64)
        cls = np.ascontiguousarray(self.cls, dtype=np.uint8)
        slice_ids = np.ascontiguousarray(self.slice_ids, dtype=np.int32)
        if keys.ndim != 1 or cls.shape != keys.shape or slice_ids.shape != keys.shape:
            raise ValueError(
                "DesiredSet keys, cls and slice_ids must be 1-D and the same "
                f"length; got {keys.shape}, {cls.shape} and {slice_ids.shape}."
            )
        object.__setattr__(self, "keys", keys)
        object.__setattr__(self, "cls", cls)
        object.__setattr__(self, "slice_ids", slice_ids)


@runtime_checkable
class Residency(Protocol):
    """What a cache provides to the scheduler.

    Slots are numbered ``0 .. n_slots - 1``; the adapter maps them onto its
    own storage (an atlas may reserve a slot of its own for "empty").

    ``policy`` says how the scheduler treats the cache's reads
    (`CachePolicy`).  It is read once, at registration; an adapter
    without the attribute gets the default.
    """

    n_slots: int
    policy: CachePolicy

    def write(self, slot: int, key: int, data: Any) -> None:
        """Upload *data* for *key* into *slot*."""
        ...

    def rebuild_draw(self, view: RegistryView) -> None:
        """Rebuild what is drawn from the cache's registry."""
        ...

    def keys_in_region(self, keys: np.ndarray, region: Any) -> np.ndarray:
        """Boolean mask: which *keys* intersect *region* (invalidation)."""
        ...

    # Optional, called only for a cache whose policy has ``commit_stale``:
    #
    #     def write_kept(self, key: int, data: Any) -> None:
    #         """Keep a stale result of *key* to draw until its re-read lands."""


@runtime_checkable
class ChunkedVisual(Protocol):
    """A visual whose data the scheduler loads.

    Implementations also set the class attribute ``chunked = True``
    (`is_chunked_visual`).
    """

    def plan(self, request: Any, config: Any, mode: PlanMode) -> list[DesiredSet]:
        """Return one desired set per drawn cache."""
        ...

    def residencies(self) -> Mapping[int, Residency]:
        """``cache_id -> adapter`` for every cache the visual owns."""
        ...


def is_chunked_visual(visual: object) -> bool:
    """Whether *visual* loads through the chunk scheduler (``ChunkedVisual``).

    Read off the class (``chunked = True``), so a mock or a visual that
    happens to have a ``plan`` attribute is not routed by accident.
    """
    return getattr(type(visual), "chunked", False) is True


def _readonly(array: np.ndarray) -> np.ndarray:
    view = array.view()
    view.flags.writeable = False
    return view


@dataclass(frozen=True, slots=True, eq=False)
class RegistryView:
    """A read-only view of one cache's registry, for ``rebuild_draw``.

    Arrays are parallel, one entry per live record, sorted by key.  They are
    views of the registry, not copies: read them during the call and do not
    keep them.

    Attributes
    ----------
    key, state, tier, cls, rank, slot, slice_id, wanted_gen : np.ndarray
        The registry columns.  ``slot`` is -1 when the record holds none.  A
        ``RESIDENT`` record holds one, and so does an outdated one: a
        ``VISIBLE`` record that is read again while its old data stays drawn
        (`SchedulerCore.invalidate` with *keep_drawn*).
    generation : int
        The cache's current pass generation.
    complete : bool
        Every ``VISIBLE`` record is resident or given up.
    """

    key: np.ndarray
    state: np.ndarray
    tier: np.ndarray
    cls: np.ndarray
    rank: np.ndarray
    slot: np.ndarray
    slice_id: np.ndarray
    wanted_gen: np.ndarray
    generation: int
    complete: bool

    @classmethod
    def from_arrays(
        cls, arrays: Mapping[str, np.ndarray], generation: int, complete: bool
    ) -> RegistryView:
        """Wrap *arrays* in read-only views."""
        names = ("key", "state", "tier", "cls", "rank", "slot", "slice_id")
        columns = {name: _readonly(arrays[name]) for name in (*names, "wanted_gen")}
        return cls(**columns, generation=generation, complete=complete)

    def paint_groups(self) -> list[np.ndarray]:
        """Indices of the records that hold a slot, in painter's order.

        Background first, only while the ``VISIBLE`` set is incomplete, then
        the foreground: every ``VISIBLE`` record with a slot.

        The background is grouped by *slice generation*: each record takes
        the newest ``wanted_gen`` among the residents sharing its slice id,
        and records with the same value form one group, oldest first.  A
        pass has one slice position, so a group is one earlier view; its
        slice ids differ only where a planner interns a per-level selection,
        and grouping those together keeps their levels in one group.  Within
        a group the order is by key; a mosaic adapter sorts each group
        coarsest to finest itself.

        Returns
        -------
        list[np.ndarray]
            Index arrays into this view.  The last is the foreground (it may
            be empty).
        """
        resident = self.slot >= 0  # or outdated, and still drawn
        foreground = np.flatnonzero(resident & (self.tier == Tier.VISIBLE))
        if self.complete:
            return [foreground]
        background = np.flatnonzero(resident & (self.tier != Tier.VISIBLE))
        if not len(background):
            return [foreground]
        _, inverse = np.unique(self.slice_id[background], return_inverse=True)
        newest = np.full(int(inverse.max()) + 1, np.iinfo(np.int64).min, np.int64)
        np.maximum.at(newest, inverse, self.wanted_gen[background])
        group_gen = newest[inverse]
        groups = [background[group_gen == g] for g in np.unique(group_gen).tolist()]
        groups.append(foreground)
        return groups

    def paint_groups_current_slice(self, levels: np.ndarray) -> list[np.ndarray]:
        """Painter's order that never paints another slice.

        For a cache whose earlier views must not show through: a MaskedImage
        colours one image's surface from another, so a surface of one time
        point under values of another would be wrong, not stale.  While the
        ``VISIBLE`` set is incomplete the background keeps only the records
        of a slice the ``VISIBLE`` set has **at the same level** (an earlier
        zoom of the current time point), in one group under the foreground.
        A slice id names a collapsed selection and not a level, and one
        selection can mean different positions at two levels, so each record
        is compared with its level.

        Parameters
        ----------
        levels : np.ndarray
            Each record's level, one entry per record (the adapter decodes
            it from the key, since the core does not look inside a key).

        Returns
        -------
        list[np.ndarray]
            Index arrays into this view; the last is the foreground.
        """
        resident = self.slot >= 0  # or outdated, and still drawn
        visible = self.tier == Tier.VISIBLE
        foreground = np.flatnonzero(resident & visible)
        if self.complete:
            return [foreground]
        pair = (np.asarray(levels, dtype=np.int64) << 32) | np.asarray(
            self.slice_id, dtype=np.int64
        )
        wanted = np.unique(pair[visible])
        earlier = np.flatnonzero(resident & ~visible & np.isin(pair, wanted))
        return [earlier, foreground] if len(earlier) else [foreground]

    def paint_groups_keeping(self, current: np.ndarray) -> tuple[list[np.ndarray], int]:
        """Painter's order that keeps some earlier records above the backstop.

        For a cache whose earlier views can show the data now on screen (a
        2D atlas after a camera move): *current* marks those records, and the
        adapter decides it, since the core does not look inside a key.
        While the ``VISIBLE`` set is incomplete the order is

        1. the background that is not *current*, grouped as in
           `paint_groups`;
        2. the ``VISIBLE`` backstop;
        3. the ``VISIBLE`` intermediate stages and the *current* background,
           as one group, so a mosaic adapter's coarsest-to-finest order
           within a group puts a stage tile over the coarser kept tiles and
           under the finer ones;
        4. the ``VISIBLE`` target.

        Complete, it is the foreground alone, as `paint_groups` gives.

        Parameters
        ----------
        current : np.ndarray
            Boolean, one entry per record.  Only resident records outside
            the ``VISIBLE`` tier are read.

        Returns
        -------
        groups : list[np.ndarray]
            Index arrays into this view (the last three may be empty).
        n_background : int
            How many leading groups are step 1's.
        """
        resident = self.slot >= 0  # or outdated, and still drawn
        visible = self.tier == Tier.VISIBLE
        foreground = resident & visible
        if self.complete:
            return [np.flatnonzero(foreground)], 0
        recent = resident & ~visible
        kept = recent & np.asarray(current, dtype=bool)
        stale = np.flatnonzero(recent & ~kept)
        groups: list[np.ndarray] = []
        if len(stale):
            _, inverse = np.unique(self.slice_id[stale], return_inverse=True)
            newest = np.full(int(inverse.max()) + 1, np.iinfo(np.int64).min, np.int64)
            np.maximum.at(newest, inverse, self.wanted_gen[stale])
            group_gen = newest[inverse]
            groups = [stale[group_gen == g] for g in np.unique(group_gen).tolist()]
        n_background = len(groups)
        backstop = foreground & (self.cls == ChunkClass.BACKSTOP)
        target = foreground & (self.cls == ChunkClass.TARGET)
        middle = (foreground & ~backstop & ~target) | kept
        groups += [np.flatnonzero(backstop), np.flatnonzero(middle)]
        groups.append(np.flatnonzero(target))
        return groups, n_background


@dataclass(slots=True)
class CacheProgress:
    """Loading progress for one cache.

    Attributes
    ----------
    needed_backstop, resident_backstop : int
        ``VISIBLE`` backstop records, and how many are resident.
    needed_target, resident_target : int
        The same for the target class.
    in_flight : int
        Reads outstanding for this cache, any tier.
    failed : int
        ``VISIBLE`` records given up after ``retry_max_attempts``.
    truncated_target, truncated_backstop : int
        Keys the planner dropped to fit, from the latest desired set.
    truncated_intermediate : int
        The same for the intermediate stages, under their slot cap.
    intermediate : tuple of (offset, needed, resident)
        One triple per intermediate stage, coarsest first: its ``VISIBLE``
        records, and how many are resident.  ``()`` with no stage.
    """

    needed_backstop: int = 0
    resident_backstop: int = 0
    needed_target: int = 0
    resident_target: int = 0
    in_flight: int = 0
    failed: int = 0
    truncated_target: int = 0
    truncated_backstop: int = 0
    truncated_intermediate: int = 0
    intermediate: tuple[tuple[int, int, int], ...] = ()

    @property
    def stage(self) -> str | None:
        """The most important class with a needed record not resident.

        ``"coarse"``, ``"intermediate_1"`` ... ``"intermediate_n"``,
        ``"target"``, or ``None``.
        """
        return loading_stage(
            self.needed_backstop,
            self.resident_backstop,
            self.intermediate,
            self.needed_target,
            self.resident_target,
        )

    def __add__(self, other: CacheProgress) -> CacheProgress:
        """Sum two caches' counts, as a visual does over its caches.

        The stages are added by offset.
        """
        counts = {
            name: getattr(self, name) + getattr(other, name)
            for name in self.__slots__
            if name != "intermediate"
        }
        return CacheProgress(
            **counts,
            intermediate=sum_intermediate(self.intermediate, other.intermediate),
        )


@dataclass(slots=True, eq=False)
class ReadTicket:
    """One issued read: what to fetch and where the answer goes.

    Attributes
    ----------
    cache_id : int
        The cache the read is for.
    key : int
        The record's key.
    request : Any
        The store request built for the key.
    store : Any
        The store to read from.
    lane : int
        The capacity the read holds: ``0`` shared, ``1`` the backstop lane,
        ``2`` the compute lane.
    token : object
        The cache incarnation that issued it; a read for a removed (or
        removed and re-registered) cache is dropped when it lands.
    """

    cache_id: int
    key: int
    request: Any
    store: Any
    lane: int
    token: object = field(repr=False)
