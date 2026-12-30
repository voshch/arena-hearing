"""Replay of a bearing log through several beliefs, scored after every call.

Between heard bearings every belief fades and each listener that was listening adds its silence. After the last
bearing of a call, a belief hits when the rooms of all logged callers are its rooms of largest mass.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence

import attrs

from arena_hearing.team_belief.belief import Belief
from arena_hearing.team_belief.graph import WALL, DoorwayGraph
from arena_hearing.team_belief.log import BearingLog, Listen


@attrs.frozen
class CallScore:
    """Openings the call was heard at and, per belief, its rooms of largest mass after the call and, with caller truth, whether they hold every caller."""

    call: int
    t_s: float
    openings: int
    best: dict[str, tuple[int, ...]]
    hits: dict[str, bool]


def _silence(beliefs: Mapping[str, Belief], listens: Sequence[Listen], start_s: float, end_s: float) -> None:
    """Steps from one start or end of a listen to the next, so that each listen lasts a whole step."""
    edges = {edge for listen in listens for edge in (listen.start_s, listen.end_s) if start_s < edge < end_s}
    for before, after in itertools.pairwise(sorted({start_s, end_s} | edges)):
        listening = [listen for listen in listens if listen.start_s <= before and after <= listen.end_s]
        for belief in beliefs.values():
            belief.fade(after - before)
            for listen in listening:
                belief.silence(listen.listener, (listen.x, listen.y), after - before)


def replay(log: BearingLog, graph: DoorwayGraph, beliefs: Mapping[str, Belief]) -> tuple[CallScore, ...]:
    """Feeds every belief the same log in time order; the beliefs must be fresh. Raises ValueError for a caller in no room."""
    truth = {graph.room_at((caller.x, caller.y)) for caller in log.callers}
    if WALL in truth:
        raise ValueError("a caller of the log lies in no room of the map")
    count = max(len(truth), 1)
    calls = log.calls()
    remaining = {call: len(bearings) for call, bearings in calls}
    by_call = dict(calls)
    clock = min((listen.start_s for listen in log.listens), default=0.0)
    scores: list[CallScore] = []
    for bearing in sorted(log.bearings, key=lambda b: b.t_s):
        _silence(beliefs, log.listens, clock, bearing.t_s)
        clock = max(clock, bearing.t_s)
        listen = log.listen_of(bearing)
        for belief in beliefs.values():
            belief.hear(bearing.listener, (listen.x, listen.y), bearing.bearing_rad, bearing.t_s)
        remaining[bearing.call] -= 1
        if remaining[bearing.call]:
            continue
        heard_at = {graph.opening_at((heard.x, heard.y)) for heard in map(log.listen_of, by_call[bearing.call])} - {None}
        best = {name: belief.best_rooms(count) for name, belief in beliefs.items()}
        hits = {name: truth <= set(rooms) for name, rooms in best.items()} if truth else {}
        scores.append(CallScore(call=bearing.call, t_s=bearing.t_s, openings=len(heard_at), best=best, hits=hits))
    return tuple(scores)


def share(scores: Sequence[CallScore], name: str, *, min_openings: int = 2) -> float:
    """Share of calls heard at min_openings or more different openings after which the belief named hit, nan without any."""
    counted = [score.hits[name] for score in scores if score.openings >= min_openings and name in score.hits]
    return sum(counted) / len(counted) if counted else math.nan
