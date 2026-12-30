"""Logged bearings of stopped listeners: listen intervals, heard bearings, optional caller truth and the map they were heard on.

A log directory holds listens.parquet, bearings.parquet, callers.parquet (truth, may be empty) and map.npz in the
OccupancySnapshot layout of tools/replay_belief.py plus occupied_threshold. Bearings are map-frame, CCW from +x.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from pathlib import Path

import attrs
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from arena_hearing.params import MapGroup
from arena_hearing.search.frontiers import MapGrid

LISTENS = "listens.parquet"
BEARINGS = "bearings.parquet"
CALLERS = "callers.parquet"
MAP = "map.npz"
_ARROW_TYPES = {"str": pa.string(), "int": pa.int64(), "float": pa.float64()}


@attrs.frozen
class Listen:
    """A listener standing at (x, y) from start_s to end_s."""

    listener: str
    start_s: float
    end_s: float
    x: float
    y: float

    def __attrs_post_init__(self) -> None:
        if not all(map(math.isfinite, (self.start_s, self.end_s, self.x, self.y))) or self.end_s < self.start_s:
            raise ValueError(f"{self} is no interval at a place")


@attrs.frozen
class HeardBearing:
    """One call heard by one listener; call (unique in a log) and caller label the played call and never reach a belief."""

    listener: str
    call: int
    caller: str
    t_s: float
    bearing_rad: float

    def __attrs_post_init__(self) -> None:
        if not math.isfinite(self.bearing_rad):
            raise ValueError(f"{self} has no bearing")


@attrs.frozen
class Caller:
    caller: str
    x: float
    y: float


def _rows[T](path: Path, cls: type[T]) -> tuple[T, ...]:
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing")
    names = [field.name for field in attrs.fields(cls)]
    return tuple(cls(**{name: row[name] for name in names}) for row in pq.read_table(path).to_pylist())


def _write(path: Path, rows: Sequence[object], cls: type) -> None:
    columns = {field.name: pa.array([getattr(row, field.name) for row in rows], type=_ARROW_TYPES[str(field.type)]) for field in attrs.fields(cls)}
    pq.write_table(pa.table(columns), path)


@attrs.frozen
class BearingLog:
    """Every heard bearing lies inside a listen of its own listener, a listener listens at one place at a time and a call has one caller."""

    grid: MapGrid
    listens: tuple[Listen, ...]
    bearings: tuple[HeardBearing, ...]
    callers: tuple[Caller, ...]

    def __attrs_post_init__(self) -> None:
        for before, after in itertools.pairwise(sorted(self.listens, key=lambda listen: (listen.listener, listen.start_s))):
            if before.listener == after.listener and after.start_s < before.end_s:
                raise ValueError(f"two listens of {after.listener} overlap at {after.start_s} s")
        caller_of: dict[int, str] = {}
        for bearing in self.bearings:
            self.listen_of(bearing)
            if caller_of.setdefault(bearing.call, bearing.caller) != bearing.caller:
                raise ValueError(f"call {bearing.call} has two callers, {caller_of[bearing.call]} and {bearing.caller}")

    def listen_of(self, bearing: HeardBearing) -> Listen:
        """Raises ValueError for a bearing outside every listen of its listener."""
        listen = next((listen for listen in self.listens if listen.listener == bearing.listener and listen.start_s <= bearing.t_s <= listen.end_s), None)
        if listen is None:
            raise ValueError(f"bearing of {bearing.listener} at {bearing.t_s} s lies outside every listen of {bearing.listener}")
        return listen

    def calls(self) -> list[tuple[int, tuple[HeardBearing, ...]]]:
        """Bearings grouped by call, calls by their first heard time, bearings in time order."""
        groups: dict[int, list[HeardBearing]] = {}
        for bearing in sorted(self.bearings, key=lambda b: b.t_s):
            groups.setdefault(bearing.call, []).append(bearing)
        return [(call, tuple(group)) for call, group in groups.items()]

    def write(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        _write(directory / LISTENS, self.listens, Listen)
        _write(directory / BEARINGS, self.bearings, HeardBearing)
        _write(directory / CALLERS, self.callers, Caller)
        np.savez(directory / MAP, occupancy=self.grid.data.astype(np.int8), resolution=self.grid.resolution, origin=np.asarray(self.grid.origin), frame_id=MapGroup.FRAME.parsed_default(), occupied_threshold=self.grid.occupied_threshold)

    @classmethod
    def read(cls, directory: Path) -> BearingLog:
        """Raises FileNotFoundError naming the first missing file."""
        listens = _rows(directory / LISTENS, Listen)
        bearings = _rows(directory / BEARINGS, HeardBearing)
        callers = _rows(directory / CALLERS, Caller)
        path = directory / MAP
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing")
        with np.load(path) as data:
            origin = np.asarray(data["origin"], dtype=np.float64)
            grid = MapGrid(data=np.asarray(data["occupancy"], dtype=np.int8), origin=(float(origin[0]), float(origin[1])), resolution=float(data["resolution"]), occupied_threshold=int(data["occupied_threshold"]))
        return cls(grid=grid, listens=listens, bearings=bearings, callers=callers)
