"""Random traces in which an invalidation may keep the old data drawn.

``test_property.py``'s environment and invariants.  This one knows on its own
which keys may be drawn outdated, and with which version: what was wanted and
loaded when ``invalidate(..., keep_drawn=True)`` hit it, until it is committed
again, leaves the desired set, or is invalidated without *keep_drawn*.  The
checks then hold the scheduler to exactly those: each keeps its slot and is
drawn, and everything else that is drawn is current.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import pytest

from cellier.render.scheduling import SchedulerCore
from tests.render.scheduling import test_property as tp

if TYPE_CHECKING:
    import numpy as np


class KeepDrawnEnvironment(tp.Environment):
    """``Environment`` whose invalidations keep the old data half of the time."""

    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.fail_p = float(self.rng.choice([0.0, 0.1, 0.5]))

    def _register(self, cache_id: int) -> None:
        super()._register(cache_id)
        if not hasattr(self, "outdated"):
            self.outdated: dict[int, dict[int, int]] = {}
        self.outdated[cache_id] = {}

    def act(self) -> str:
        # Changes come in bursts, so that one hits data that is outdated.
        while self.rng.random() < 0.1:
            self._invalidate()
        return super().act()

    def _outdated_keys(self, cache_id: int) -> dict[int, int]:
        return self.outdated[cache_id]

    def _process(self) -> None:
        super()._process()
        for cache_id, outdated in self.outdated.items():
            for key in set(outdated) - set(self.latest[cache_id]):
                del outdated[key]
                self.stats["outdated_left_the_view"] += 1

    def _announce(self, hit) -> None:
        keep = bool(self.rng.random() < 0.5)
        for cache_id in self.core.cache_ids:
            outdated = self.outdated[cache_id]
            for key in [k for k in outdated if hit(k)]:
                self.stats["outdated_hit_again"] += 1
                if not keep:
                    del outdated[key]
            if not keep:
                continue
            reg = self.core.registry(cache_id)
            loaded = (reg.state == tp._RESIDENT) & (reg.tier == tp._VISIBLE)
            for key, slot in zip(reg.key[loaded].tolist(), reg.slot[loaded].tolist()):
                if hit(key):
                    outdated[key] = self.residency[cache_id].slots[slot][1]
                    self.stats["outdated"] += 1
        self.core.invalidate(self.store.id, hit, keep_drawn=keep)

    def _on_trace(self, kind: str, payload: tuple) -> None:
        super()._on_trace(kind, payload)
        if kind == "commit":
            cache_id, key, _ = payload
            if self.outdated[cache_id].pop(key, None) is not None:
                self.stats["outdated_replaced"] += 1

    def _check_cache(self, cache_id: int) -> None:
        super()._check_cache(cache_id)
        reg = self.core.registry(cache_id)
        for key in self.outdated[cache_id]:
            state = int(reg.state[reg.find(key)])
            assert state != tp._RESIDENT
            self.stats["outdated_gave_up"] += state == tp._FAILED


def _run(seed: int, steps: int, core_class=SchedulerCore) -> Counter[str]:
    class Env(KeepDrawnEnvironment):
        pass

    Env.core_class = core_class
    env = Env(seed)
    if seed % 2:
        env.prefill()
    for step in range(steps):
        env.act()
        env.check()
        if step % 300 == 299:
            env.quiesce()
    env.quiesce()
    return env.stats


def test_invariants_hold_when_old_data_stays_drawn() -> None:
    total: Counter[str] = Counter()
    for seed in range(8):
        total += _run(seed, tp.STEPS // 2)
    for kind in (
        "outdated",
        "outdated_hit_again",
        "outdated_left_the_view",
        "outdated_replaced",
        "outdated_gave_up",
        "trace_evict",
    ):
        assert total[kind] > 0, f"no {kind} in the traces: {dict(total)}"


class _LeaksTheSlot(SchedulerCore):
    """Forgets the slot of outdated data that left the view."""

    def _release_slots(self, cache, mask) -> None:
        reg = cache.registry
        if not (mask & (reg.state == tp._RESIDENT)).any():
            reg.slot[mask] = -1
            return
        super()._release_slots(cache, mask)


class _KeepsItOutOfView(SchedulerCore):
    """Holds on to the slot of outdated data that left the view."""

    def _release_slots(self, cache, mask) -> None:
        reg = cache.registry
        super()._release_slots(cache, mask & (reg.state == tp._RESIDENT))


class _CountsOldDataAsLoaded(SchedulerCore):
    def _done_mask(self, cache) -> np.ndarray:
        return super()._done_mask(cache) | (cache.registry.slot >= 0)


@pytest.mark.parametrize(
    "mutant",
    [_LeaksTheSlot, _KeepsItOutOfView, _CountsOldDataAsLoaded],
    ids=lambda cls: cls.__name__.strip("_"),
)
def test_a_mutant_core_is_caught(mutant) -> None:
    for seed in range(20):
        try:
            _run(seed, 300, core_class=mutant)
        except AssertionError:
            return
    pytest.fail(f"{mutant.__name__} passed every invariant")
