from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from arena_rclpy_mixins.params import configure

from arena_hearing.params import HearingModelGroup, TeamBeliefGroup
from arena_hearing.search.frontiers import MapGrid
from arena_hearing.team_belief.belief import TeamBelief, TeamBeliefConfig, contestants
from arena_hearing.team_belief.graph import DoorwayGraph
from arena_hearing.team_belief.hearing import HearingModel
from arena_hearing.team_belief.log import BearingLog, Caller, HeardBearing, Listen
from arena_hearing.team_belief.replay import CallScore, replay, share

type Graph = Callable[[MapGrid], DoorwayGraph]
type Doors = dict[str, tuple[float, float]]

L1 = (5.0, 1.0)
L2 = (9.0, 7.0)
CALLER_B = (1.5, 5.0)
CALLS = 10


def _toward(src: tuple[float, float], dst: tuple[float, float]) -> float:
    return math.atan2(dst[1] - src[1], dst[0] - src[0])


def _log(grid: MapGrid, doors: Doors, *, l2_hears: bool = True) -> BearingLog:
    bearings: list[HeardBearing] = []
    for call in range(CALLS):
        t = 10.0 * call + 2.0
        bearings.append(HeardBearing(listener="l1", call=call, caller="b", t_s=t, bearing_rad=_toward(L1, doors["b"])))
        if l2_hears:
            bearings.append(HeardBearing(listener="l2", call=call, caller="b", t_s=t + 0.01, bearing_rad=_toward(L2, doors["bc"])))
    listens = (Listen(listener="l1", start_s=0.0, end_s=10.0 * CALLS, x=L1[0], y=L1[1]), Listen(listener="l2", start_s=0.0, end_s=10.0 * CALLS, x=L2[0], y=L2[1]))
    return BearingLog(grid=grid, listens=listens, bearings=tuple(bearings), callers=(Caller(caller="b", x=CALLER_B[0], y=CALLER_B[1]),))


def _replay(log: BearingLog, graph: DoorwayGraph) -> tuple[CallScore, ...]:
    return replay(log, graph, contestants(graph, configure(HearingModel, HearingModelGroup), configure(TeamBeliefConfig, TeamBeliefGroup)))


def test_a_replayed_log_scores_every_call_once(tmp_path: Path, building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    _log(building(), doors).write(tmp_path)
    log = BearingLog.read(tmp_path)
    scores = _replay(log, doorway_graph(log.grid))
    assert [s.call for s in scores] == list(range(CALLS))
    assert all(s.openings == 2 for s in scores)


def test_the_doorway_graph_finds_the_room_after_every_call_heard_at_two_openings(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    log = _log(building(), doors)
    scores = _replay(log, doorway_graph(log.grid))
    assert share(scores, "doorway_graph") == 1.0


def test_free_space_rays_miss_the_room_the_doorway_graph_finds(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    log = _log(building(), doors)
    scores = _replay(log, doorway_graph(log.grid))
    assert share(scores, "free_space") < share(scores, "doorway_graph")


def test_a_replay_is_deterministic(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    log = _log(building(), doors)
    graph = doorway_graph(log.grid)
    assert _replay(log, graph) == _replay(log, graph)


def test_calls_heard_at_one_opening_do_not_count(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    log = _log(building(), doors, l2_hears=False)
    scores = _replay(log, doorway_graph(log.grid))
    assert math.isnan(share(scores, "doorway_graph"))
    assert share(scores, "doorway_graph", min_openings=1) >= 0.0


def test_a_log_without_callers_scores_no_hits(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    full = _log(building(), doors)
    log = BearingLog(grid=full.grid, listens=full.listens, bearings=full.bearings, callers=())
    scores = _replay(log, doorway_graph(log.grid))
    assert all(not s.hits for s in scores)
    assert math.isnan(share(scores, "doorway_graph"))


def _single(log: BearingLog, graph: DoorwayGraph) -> TeamBelief:
    belief = TeamBelief(graph, graph.routes, configure(HearingModel, HearingModelGroup), configure(TeamBeliefConfig, TeamBeliefGroup))
    replay(log, graph, {"team": belief})
    return belief


def test_two_listeners_at_one_door_hear_a_call_at_one_opening(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    places = {"l1": (3.0, 1.0), "l2": (2.0, 1.0)}
    log = BearingLog(
        grid=building(),
        listens=tuple(Listen(listener=name, start_s=0.0, end_s=10.0, x=x, y=y) for name, (x, y) in places.items()),
        bearings=tuple(HeardBearing(listener=name, call=0, caller="b", t_s=1.0, bearing_rad=_toward(xy, doors["b"])) for name, xy in places.items()),
        callers=(Caller(caller="b", x=CALLER_B[0], y=CALLER_B[1]),),
    )
    assert [s.openings for s in _replay(log, doorway_graph(log.grid))] == [1]


def test_a_replay_fades_and_adds_the_silence_of_each_listen_only_while_it_lasts(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    grid = building()
    graph = doorway_graph(grid)
    bearings = tuple(HeardBearing(listener="l1", call=call, caller="b", t_s=t, bearing_rad=_toward(L1, doors["b"])) for call, t in enumerate((0.0, 50.0)))
    listens = (Listen(listener="l1", start_s=0.0, end_s=50.0, x=L1[0], y=L1[1]), Listen(listener="l2", start_s=10.0, end_s=30.0, x=L2[0], y=L2[1]))
    replayed = _single(BearingLog(grid=grid, listens=listens, bearings=bearings, callers=()), graph)

    by_hand = TeamBelief(graph, graph.routes, configure(HearingModel, HearingModelGroup), configure(TeamBeliefConfig, TeamBeliefGroup))
    by_hand.hear("l1", L1, bearings[0].bearing_rad, 0.0)
    for second in range(50):
        by_hand.fade(1.0)
        by_hand.silence("l1", L1, 1.0)
        if 10 <= second < 30:
            by_hand.silence("l2", L2, 1.0)
    by_hand.hear("l1", L1, bearings[1].bearing_rad, 50.0)
    np.testing.assert_allclose(replayed.intensity(), by_hand.intensity(), rtol=1e-6)


@pytest.mark.parametrize(("other", "rooms", "hit"), [((4.0, 7.0), 1, True), ((11.0, 1.0), 2, False)], ids=["same room", "corridor nobody called from"])
def test_a_hit_needs_the_room_of_every_caller(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors, other: tuple[float, float], rooms: int, hit: bool) -> None:
    heard = _log(building(), doors)
    log = BearingLog(grid=heard.grid, listens=heard.listens, bearings=heard.bearings, callers=(*heard.callers, Caller(caller="b2", x=other[0], y=other[1])))
    last = _replay(log, doorway_graph(log.grid))[-1]
    assert len(last.best["doorway_graph"]) == rooms
    assert last.hits["doorway_graph"] is hit


def test_a_caller_on_a_wall_is_refused(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    log = _log(building(), doors)
    walled = BearingLog(grid=log.grid, listens=log.listens, bearings=log.bearings, callers=(Caller(caller="b", x=6.05, y=6.0),))
    with pytest.raises(ValueError, match="no room"):
        _replay(walled, doorway_graph(log.grid))
