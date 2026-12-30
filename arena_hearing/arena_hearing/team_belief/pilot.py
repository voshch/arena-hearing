"""Reader for the CSV logs of the offline pilot renders: one row per call and listener, the world.yaml of the rendered world beside the file."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from arena_simulation_setup.tree.World import WorldView

from arena_hearing.params import MapGroup
from arena_hearing.search.frontiers import FREE, OCCUPIED, MapGrid
from arena_hearing.team_belief.log import BearingLog, Caller, HeardBearing, Listen

SCENE = ("world", "pos", "noise", "call_db", "caller_x", "caller_y")
CALLER = "caller"
CALL_PERIOD_S = 10.0  # callers call for 2 s on and 8 s off
RESOLUTION_M = 0.05


def world_grid(directory: Path) -> MapGrid:
    """The fully known occupancy map of the one-level world.yaml in a directory."""
    levels = WorldView(directory).load().levels
    if len(levels) != 1:
        raise ValueError(f"{directory} holds a world of {len(levels)} levels, a pilot log has one")
    image, origin = next(iter(levels.values())).render_grid(RESOLUTION_M)
    data = np.where(image > 0, FREE, OCCUPIED).astype(np.int8)[::-1]
    return MapGrid(data=data, origin=(float(origin[0]), float(origin[1])), resolution=RESOLUTION_M, occupied_threshold=MapGroup.OCCUPIED_THRESHOLD.parsed_default())


def read_pilot_log(path: Path, *, call_period_s: float = CALL_PERIOD_S) -> BearingLog:
    """One rendered scene; the file has no clock, so call k starts at k * call_period_s. Raises ValueError when the rows mix scenes."""
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{path} has no rows")
    for column in SCENE:
        if len(values := {row[column] for row in rows}) > 1:
            raise ValueError(f"{path} mixes scenes, {column} is {', '.join(sorted(values))}")
    end_s = (max(int(row["call_idx"]) for row in rows) + 1) * call_period_s
    places = {row["listener"]: (float(row["lx"]), float(row["ly"])) for row in rows}
    return BearingLog(
        grid=world_grid(path.parent),
        listens=tuple(Listen(listener=name, start_s=0.0, end_s=end_s, x=x, y=y) for name, (x, y) in places.items()),
        bearings=tuple(
            HeardBearing(
                listener=row["listener"],
                call=int(row["call_idx"]),
                caller=CALLER,
                t_s=int(row["call_idx"]) * call_period_s + float(row["onset_delay_s"]),
                bearing_rad=math.radians(float(row["bearing_deg"])),
            )
            for row in rows
            if row["detected"] == "1"
        ),
        callers=(Caller(caller=CALLER, x=float(rows[0]["caller_x"]), y=float(rows[0]["caller_y"])),),
    )
