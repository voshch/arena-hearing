"""Team belief over several callers: a log intensity over free and unknown cells that fades to a uniform prior.

Its sum is the expected number of callers not yet found. A heard bearing weighs each cell by the chance of hearing
it there times how well the bearing matches the direction the cell's call arrives from; silence lowers each cell
by the chance it would have been heard. Where that direction points is injected, so the doorway graph and
free-space rays run the same update.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol

import attrs
import numpy as np

from arena_hearing.team_belief.graph import Directions, DoorwayGraph, Routes, free_space_routes
from arena_hearing.team_belief.hearing import HearingModel, Worker

_TINY = 1e-300


@attrs.frozen(kw_only=True)
class TeamBeliefConfig:
    spread_deg: float
    floor: float
    fade_s: float
    callers: float
    min_callers: float
    call_period_s: float
    same_call_s: float


class CallPeriod:
    """The prior call period until two calls are heard, then the mean gap between heard calls."""

    def __init__(self, prior_s: float, same_call_s: float) -> None:
        self._prior_s = prior_s
        self._same_call_s = same_call_s
        self._times: list[float] = []

    @property
    def value(self) -> float:
        if len(self._times) < 2:
            return self._prior_s
        return (self._times[-1] - self._times[0]) / (len(self._times) - 1)

    def heard(self, t_s: float) -> None:
        if not self._times or t_s - self._times[-1] >= self._same_call_s:
            self._times.append(t_s)


class Belief(Protocol):
    def fade(self, dt: float) -> None: ...
    def hear(self, listener: str, xy: tuple[float, float], bearing_rad: float, t_s: float, *, workers: Sequence[Worker] = ()) -> None: ...
    def silence(self, listener: str, xy: tuple[float, float], dt: float, *, workers: Sequence[Worker] = ()) -> None: ...
    def find(self) -> None: ...
    def room_mass(self) -> np.ndarray: ...
    def best_rooms(self, n: int) -> tuple[int, ...]: ...


class TeamBelief:
    """One belief fed by every listener; the listener name is not used."""

    def __init__(self, graph: DoorwayGraph, directions: Directions, hearing: HearingModel, config: TeamBeliefConfig) -> None:
        self.graph = graph
        self.config = config
        self._directions = directions
        self._hearing = hearing
        self._log = np.zeros(graph.room.shape)
        self._found = 0
        self._period = CallPeriod(config.call_period_s, config.same_call_s)
        self._routes: dict[tuple[float, float], Routes] = {}

    def _routes_from(self, xy: tuple[float, float]) -> Routes:
        if xy not in self._routes:
            self._routes[xy] = self._directions(xy)
        return self._routes[xy]

    def _chance(self, routes: Routes, xy: tuple[float, float], workers: Sequence[Worker]) -> np.ndarray:
        return self._hearing.chance(self._hearing.margin(routes.distance, routes.openings, xy, workers=workers))

    def fade(self, dt: float) -> None:
        """Fade toward the uniform prior, whose log is zero."""
        self._log *= math.exp(-dt / self.config.fade_s)

    def hear(self, listener: str, xy: tuple[float, float], bearing_rad: float, t_s: float, *, workers: Sequence[Worker] = ()) -> None:
        """One heard bearing, map frame."""
        routes = self._routes_from(xy)
        arrival = np.arctan2(routes.target_y - xy[1], routes.target_x - xy[0])
        error = (bearing_rad - arrival + math.pi) % (2.0 * math.pi) - math.pi
        sigma = math.radians(self.config.spread_deg)
        likelihood = self._chance(routes, xy, workers) * (self.config.floor + np.exp(-0.5 * (error / sigma) ** 2))
        self._log += np.log(np.maximum(likelihood, _TINY))
        self._period.heard(t_s)

    def silence(self, listener: str, xy: tuple[float, float], dt: float, *, workers: Sequence[Worker] = ()) -> None:
        """A listener at xy heard nothing for the last dt, over which the belief has already faded."""
        lasting = -self.config.fade_s * math.expm1(-dt / self.config.fade_s)
        self._log -= self._chance(self._routes_from(xy), xy, workers) * lasting / self._period.value

    def find(self) -> None:
        self._found += 1

    def intensity(self) -> np.ndarray:
        """The expected callers per cell, zero on walls."""
        cells = self.graph.cells
        log = np.where(cells, self._log, -np.inf)
        weights = np.exp(log - log[cells].max())
        return max(self.config.callers - self._found, self.config.min_callers) * weights / weights.sum()

    def room_mass(self) -> np.ndarray:
        """Expected callers per room of the doorway graph, the unknown room last."""
        cells = self.graph.cells
        return np.bincount(self.graph.room[cells], weights=self.intensity()[cells], minlength=self.graph.n_rooms)

    def best_rooms(self, n: int) -> tuple[int, ...]:
        return _top(self.room_mass(), n)


class PerRobotBelief:
    """One belief per listener, fed only its own bearings and silence; a room weighs what the most confident robot gives it."""

    def __init__(self, factory: Callable[[], TeamBelief]) -> None:
        self._factory = factory
        self._found = 0
        self.beliefs: dict[str, TeamBelief] = {}

    def _fresh(self) -> TeamBelief:
        belief = self._factory()
        for _ in range(self._found):
            belief.find()
        return belief

    def _of(self, listener: str) -> TeamBelief:
        if listener not in self.beliefs:
            self.beliefs[listener] = self._fresh()
        return self.beliefs[listener]

    def fade(self, dt: float) -> None:
        for belief in self.beliefs.values():
            belief.fade(dt)

    def hear(self, listener: str, xy: tuple[float, float], bearing_rad: float, t_s: float, *, workers: Sequence[Worker] = ()) -> None:
        self._of(listener).hear(listener, xy, bearing_rad, t_s, workers=workers)

    def silence(self, listener: str, xy: tuple[float, float], dt: float, *, workers: Sequence[Worker] = ()) -> None:
        self._of(listener).silence(listener, xy, dt, workers=workers)

    def find(self) -> None:
        self._found += 1
        for belief in self.beliefs.values():
            belief.find()

    def room_mass(self) -> np.ndarray:
        """The uniform prior before any listener reports."""
        return np.max(np.stack([belief.room_mass() for belief in self.beliefs.values() or (self._fresh(),)]), axis=0)

    def best_rooms(self, n: int) -> tuple[int, ...]:
        return _top(self.room_mass(), n)


def _top(mass: np.ndarray, n: int) -> tuple[int, ...]:
    return tuple(int(room) for room in np.argsort(-mass, kind="stable")[:n])


def contestants(graph: DoorwayGraph, hearing: HearingModel, config: TeamBeliefConfig) -> Mapping[str, Belief]:
    """The compared beliefs on one graph: doorway graph, free-space triangulation, belief per robot."""
    return {
        "doorway_graph": TeamBelief(graph, graph.routes, hearing, config),
        "free_space": TeamBelief(graph, lambda xy: free_space_routes(graph, xy), hearing, config),
        "per_robot": PerRobotBelief(lambda: TeamBelief(graph, graph.routes, hearing, config)),
    }
