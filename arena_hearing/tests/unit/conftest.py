from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from arena_hearing.search.frontiers import FREE, OCCUPIED, UNKNOWN, MapGrid
from arena_hearing.team_belief.graph import DoorwayGraph, default_graph

DOORS = {"b": (2.5, 2.05), "c": (9.5, 2.05), "bc": (6.05, 3.0)}


def _building(unknown_from_col: int | None = None) -> MapGrid:
    """A 12 x 8 m corridor below rooms B (west) and C (east): door B and door C open onto the corridor, door BC joins B and C."""
    data = np.full((80, 120), FREE, dtype=np.int16)
    data[[0, -1], :] = OCCUPIED
    data[:, [0, -1]] = OCCUPIED
    data[20, :] = OCCUPIED
    data[20, 20:30] = FREE
    data[20, 90:100] = FREE
    data[20:, 60] = OCCUPIED
    data[25:35, 60] = FREE
    if unknown_from_col is not None:
        data[21:79, unknown_from_col:119] = UNKNOWN
    return MapGrid(data=data, origin=(0.0, 0.0), resolution=0.1, occupied_threshold=50)


@pytest.fixture
def doors() -> dict[str, tuple[float, float]]:
    return dict(DOORS)


@pytest.fixture
def building() -> Callable[..., MapGrid]:
    return _building


@pytest.fixture
def doorway_graph() -> Callable[[MapGrid], DoorwayGraph]:
    return default_graph
