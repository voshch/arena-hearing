from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest
from arena_rclpy_mixins.params import configure

from arena_hearing.params import HearingModelGroup, TeamBeliefGroup
from arena_hearing.team_belief.belief import TeamBeliefConfig, contestants
from arena_hearing.team_belief.graph import default_graph
from arena_hearing.team_belief.hearing import HearingModel
from arena_hearing.team_belief.pilot import read_pilot_log
from arena_hearing.team_belief.replay import replay, share

DOOR = (5.0, 3.0)
CALLER = (8.5, 5.0)
LISTENERS = {"west": (2.0, 1.0), "east": (6.5, 1.5)}
ONSETS_S = {"west": 0.4, "east": 0.3}
CALLS = 4

# Two rooms of 4.8 x 5.8 m, joined by a door of 1 m.
WORLD = """\
format: arena-world/2
levels:
- id: '0'
  zones:
  - name: west
    polygon: [[0.1, 0.1], [4.9, 0.1], [4.9, 2.5], [5.0, 2.5], [5.0, 3.5], [4.9, 3.5], [4.9, 5.9], [0.1, 5.9]]
    ceiling: false
  - name: east
    polygon: [[5.1, 0.1], [9.9, 0.1], [9.9, 5.9], [5.1, 5.9], [5.1, 3.5], [5.0, 3.5], [5.0, 2.5], [5.1, 2.5]]
    ceiling: false
  walls:
  - path: [[0.1, 0.1], [4.9, 0.1], [4.9, 2.5], [5.1, 2.5], [5.1, 0.1], [9.9, 0.1], [9.9, 5.9], [5.1, 5.9], [5.1, 3.5], [4.9, 3.5], [4.9, 5.9], [0.1, 5.9]]
    closed: true
"""


def _rows() -> list[dict[str, str]]:
    """Every call at every listener: the west one hears it from the door, the east one from the caller."""
    rows: list[dict[str, str]] = []
    for call in range(CALLS):
        for name, (x, y) in LISTENERS.items():
            source = DOOR if name == "west" else CALLER
            bearing = math.degrees(math.atan2(source[1] - y, source[0] - x))
            scene = {"world": "two_rooms", "pos": "0", "noise": "quiet", "call_db": "60", "caller_x": str(CALLER[0]), "caller_y": str(CALLER[1])}
            rows.append({**scene, "call_idx": str(call), "listener": name, "lx": str(x), "ly": str(y), "detected": "1", "onset_delay_s": str(ONSETS_S[name]), "bearing_deg": str(bearing)})
    return rows


def _write(directory: Path, rows: list[dict[str, str]]) -> Path:
    (directory / "world.yaml").write_text(WORLD)
    path = directory / "log.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(_rows()[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_a_pilot_log_holds_every_heard_call_and_the_caller(tmp_path: Path) -> None:
    log = read_pilot_log(_write(tmp_path, _rows()))
    assert [(caller.x, caller.y) for caller in log.callers] == [CALLER]
    assert {listen.listener: (listen.x, listen.y) for listen in log.listens} == LISTENERS
    assert [len(bearings) for _, bearings in log.calls()] == [len(LISTENERS)] * CALLS


def test_the_map_of_a_pilot_log_is_the_world_beside_it(tmp_path: Path) -> None:
    graph = default_graph(read_pilot_log(_write(tmp_path, _rows())).grid)
    assert graph.room_at(LISTENERS["west"]) != graph.room_at(LISTENERS["east"]) == graph.room_at(CALLER)
    assert [doorway.xy for doorway in graph.doorways] == [pytest.approx(DOOR, abs=0.1)]


def test_the_doorway_graph_finds_the_callers_room_of_a_pilot_log(tmp_path: Path) -> None:
    log = read_pilot_log(_write(tmp_path, _rows()))
    graph = default_graph(log.grid)
    scores = replay(log, graph, contestants(graph, configure(HearingModel, HearingModelGroup), configure(TeamBeliefConfig, TeamBeliefGroup)))
    assert len(scores) == CALLS
    assert share(scores, "doorway_graph", min_openings=1) == 1.0


def test_a_call_a_listener_missed_gives_no_bearing(tmp_path: Path) -> None:
    rows = _rows()
    rows[-1]["detected"] = "0"
    log = read_pilot_log(_write(tmp_path, rows))
    assert [len(bearings) for _, bearings in log.calls()] == [2] * (CALLS - 1) + [1]


def test_a_pilot_log_of_two_scenes_is_refused(tmp_path: Path) -> None:
    rows = _rows()
    rows[-1]["pos"] = "1"
    with pytest.raises(ValueError, match="pos"):
        read_pilot_log(_write(tmp_path, rows))


def test_a_pilot_log_without_rows_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no rows"):
        read_pilot_log(_write(tmp_path, []))


def test_a_bearing_is_heard_its_onset_delay_after_its_call(tmp_path: Path) -> None:
    log = read_pilot_log(_write(tmp_path, _rows()), call_period_s=4.0)
    assert [(b.listener, b.t_s) for b in log.calls()[2][1]] == [("east", pytest.approx(8.3)), ("west", pytest.approx(8.4))]
    assert all(listen.end_s == 4.0 * CALLS for listen in log.listens)
