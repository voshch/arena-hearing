from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest
from arena_rclpy_mixins.params import configure

from arena_hearing.params import HearingModelGroup, TeamBeliefGroup
from arena_hearing.search.frontiers import MapGrid
from arena_hearing.team_belief.belief import CallPeriod, PerRobotBelief, TeamBelief, TeamBeliefConfig, contestants
from arena_hearing.team_belief.graph import DoorwayGraph, free_space_routes
from arena_hearing.team_belief.hearing import HearingModel, Worker

L1 = (5.0, 1.0)
L2 = (9.0, 7.0)
CALLER_B = (1.5, 5.0)
type Doors = dict[str, tuple[float, float]]

type Graph = Callable[[MapGrid], DoorwayGraph]


def _config(**given: float) -> TeamBeliefConfig:
    return configure(TeamBeliefConfig, TeamBeliefGroup, **given)


def _hearing() -> HearingModel:
    return configure(HearingModel, HearingModelGroup)


def _toward(src: tuple[float, float], dst: tuple[float, float]) -> float:
    return math.atan2(dst[1] - src[1], dst[0] - src[0])


def _doorway_belief(graph: DoorwayGraph, **given: float) -> TeamBelief:
    return TeamBelief(graph, graph.routes, _hearing(), _config(**given))


def _hear_caller_b(belief: TeamBelief | PerRobotBelief, calls: int, doors: Doors) -> None:
    for k in range(calls):
        belief.hear("l1", L1, _toward(L1, doors["b"]), 10.0 * k)
        belief.hear("l2", L2, _toward(L2, doors["bc"]), 10.0 * k)


def test_the_doorway_graph_puts_a_caller_behind_doors_in_its_room(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    graph = doorway_graph(building())
    belief = _doorway_belief(graph)
    _hear_caller_b(belief, 5, doors)
    assert belief.best_rooms(1) == (graph.room_at(CALLER_B),)


def test_free_space_rays_peak_where_they_cross_in_the_corridor(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    graph = doorway_graph(building())
    belief = TeamBelief(graph, lambda xy: free_space_routes(graph, xy), _hearing(), _config())
    _hear_caller_b(belief, 5, doors)
    row, col = np.unravel_index(int(np.argmax(belief.intensity())), graph.room.shape)
    assert graph.room[row, col] == graph.room_at(L1)


def test_the_intensity_sums_to_the_callers_not_yet_found(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    graph = doorway_graph(building())
    belief = _doorway_belief(graph, callers=2.0)
    _hear_caller_b(belief, 2, doors)
    assert float(belief.intensity().sum()) == pytest.approx(2.0)
    belief.find()
    assert float(belief.intensity().sum()) == pytest.approx(1.0)
    belief.find()
    assert float(belief.intensity().sum()) == pytest.approx(TeamBeliefGroup.MIN_CALLERS.default)


def test_walls_carry_no_belief(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    graph = doorway_graph(building())
    belief = _doorway_belief(graph)
    _hear_caller_b(belief, 1, doors)
    assert float(belief.intensity()[~graph.cells].sum()) == 0.0


def test_the_belief_fades_back_to_its_uniform_prior(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    graph = doorway_graph(building())
    belief = _doorway_belief(graph)
    _hear_caller_b(belief, 3, doors)
    belief.fade(1e4 * TeamBeliefGroup.FADE_S.default)
    cells = belief.intensity()[graph.cells]
    assert float(cells.max()) == pytest.approx(float(cells.min()))


def test_silence_lowers_the_cells_a_listener_would_hear_best(building: Callable[[], MapGrid], doorway_graph: Graph) -> None:
    graph = doorway_graph(building())
    belief = _doorway_belief(graph)
    belief.silence("l1", L1, 30.0)
    near = belief.intensity()[graph.cell_of((5.5, 1.0))]
    far = belief.intensity()[graph.cell_of((1.0, 7.5))]
    assert near < far


def test_two_callers_heard_equally_often_keep_two_rooms(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    graph = doorway_graph(building())
    belief = _doorway_belief(graph, callers=2.0)
    caller_c = (10.5, 5.0)
    for k in range(4):
        belief.hear("l1", L1, _toward(L1, doors["b"]), 10.0 * k)
        belief.hear("l2", L2, _toward(L2, doors["bc"]), 10.0 * k)
        belief.hear("l1", L1, _toward(L1, doors["c"]), 10.0 * k + 5.0)
        belief.hear("l2", L2, _toward(L2, caller_c), 10.0 * k + 5.0)
    assert set(belief.best_rooms(2)) == {graph.room_at(CALLER_B), graph.room_at(caller_c)}


def test_a_robot_belief_hears_only_its_own_bearings(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    graph = doorway_graph(building())
    belief = PerRobotBelief(lambda: _doorway_belief(graph))
    belief.hear("l1", L1, _toward(L1, doors["b"]), 0.0)
    belief.silence("l2", L2, 1.0)
    l2 = belief.beliefs["l2"].intensity()
    assert float(belief.beliefs["l1"].intensity().max()) > float(l2[graph.cells].max())


def test_a_belief_per_robot_takes_the_room_of_its_most_confident_robot(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    graph = doorway_graph(building())
    belief = PerRobotBelief(lambda: _doorway_belief(graph))
    _hear_caller_b(belief, 5, doors)
    masses = np.stack([robot.room_mass() for robot in belief.beliefs.values()])
    np.testing.assert_allclose(belief.room_mass(), masses.max(axis=0))


def test_the_three_contestants_share_the_graph(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    graph = doorway_graph(building())
    named = contestants(graph, _hearing(), _config())
    assert set(named) == {"doorway_graph", "free_space", "per_robot"}
    for belief in named.values():
        _hear_caller_b(belief, 2, doors)
        assert belief.room_mass().shape == (graph.n_rooms,)


def test_the_call_period_becomes_the_mean_gap_between_heard_calls() -> None:
    period = CallPeriod(prior_s=15.0, same_call_s=1.0)
    assert period.value == 15.0
    for t in (0.0, 0.2, 10.0, 10.3, 20.0):
        period.heard(t)
    assert period.value == pytest.approx(10.0)


def test_one_long_silence_equals_many_short_ones(building: Callable[[], MapGrid], doorway_graph: Graph) -> None:
    graph = doorway_graph(building())
    once, often = _doorway_belief(graph), _doorway_belief(graph)
    once.fade(600.0)
    once.silence("l1", L1, 600.0)
    for _ in range(600):
        often.fade(1.0)
        often.silence("l1", L1, 1.0)
    np.testing.assert_allclose(once.intensity(), often.intensity(), rtol=1e-6)


def test_the_bearing_decides_between_two_rooms_heard_equally_well(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    graph = doorway_graph(building())
    middle = (6.0, 1.0)
    for door, caller in (("b", CALLER_B), ("c", (10.5, 5.0))):
        belief = _doorway_belief(graph)
        belief.hear("l1", middle, _toward(middle, doors[door]), 0.0)
        assert belief.best_rooms(1) == (graph.room_at(caller),)


def test_a_bearing_just_past_west_matches_a_cell_just_before_it(building: Callable[[], MapGrid], doorway_graph: Graph) -> None:
    graph = doorway_graph(building())
    belief = _doorway_belief(graph)
    belief.hear("l1", L1, math.radians(-179.0), 0.0)
    intensity = belief.intensity()
    assert intensity[graph.cell_of((1.0, 1.05))] > 5.0 * intensity[graph.cell_of((9.0, 1.05))]


def test_silence_beside_a_loud_worker_lowers_the_belief_less(building: Callable[[], MapGrid], doorway_graph: Graph) -> None:
    graph = doorway_graph(building())
    near = graph.cell_of((5.5, 1.0))
    quiet, masked = _doorway_belief(graph), _doorway_belief(graph)
    quiet.silence("l1", L1, 30.0)
    masked.silence("l1", L1, 30.0, workers=(Worker(xy=(6.0, 1.0), level_db=90.0),))
    assert quiet.intensity()[near] < masked.intensity()[near]


def test_silence_weighs_more_once_calls_are_heard_to_come_often(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    graph = doorway_graph(building())
    drops = []
    for gap in (5.0, 50.0):
        belief = _doorway_belief(graph)
        for t in (0.0, gap):
            belief.hear("l1", L1, _toward(L1, doors["b"]), t)
        near, far = graph.cell_of((5.5, 1.0)), graph.cell_of((1.0, 7.5))
        before = belief.intensity()
        belief.silence("l1", L1, 10.0)
        after = belief.intensity()
        drops.append((after[near] / after[far]) / (before[near] / before[far]))
    assert drops[0] < drops[1]


def test_a_robot_that_reports_after_a_find_starts_with_the_callers_left(building: Callable[[], MapGrid], doorway_graph: Graph) -> None:
    graph = doorway_graph(building())
    belief = PerRobotBelief(lambda: _doorway_belief(graph, callers=2.0))
    belief.silence("l1", L1, 1.0)
    belief.find()
    belief.silence("l2", L2, 1.0)
    assert [float(robot.intensity().sum()) for robot in belief.beliefs.values()] == pytest.approx([1.0, 1.0])


def test_a_belief_per_robot_without_reports_is_the_uniform_prior(building: Callable[[], MapGrid], doorway_graph: Graph) -> None:
    graph = doorway_graph(building())
    np.testing.assert_allclose(PerRobotBelief(lambda: _doorway_belief(graph)).room_mass(), _doorway_belief(graph).room_mass())


def test_the_belief_of_a_lone_robot_equals_the_team_belief(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    graph = doorway_graph(building())
    team, robots = _doorway_belief(graph), PerRobotBelief(lambda: _doorway_belief(graph))
    for belief in (team, robots):
        belief.hear("l1", L1, _toward(L1, doors["b"]), 0.0)
        belief.fade(30.0)
        belief.silence("l1", L1, 30.0)
    np.testing.assert_allclose(robots.room_mass(), team.room_mass())


def test_by_default_late_onsets_of_one_call_do_not_shorten_the_call_period() -> None:
    period = CallPeriod(prior_s=15.0, same_call_s=TeamBeliefGroup.SAME_CALL_S.default)
    for start in (0.0, 10.0, 20.0):
        for onset in (0.3, 1.7):
            period.heard(start + onset)
    assert period.value == pytest.approx(10.0)
