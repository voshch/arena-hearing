"""Doorway graph of a map built during the search: rooms joined by openings, the frontier counting as an opening into unknown space.

Rooms are the 4-connected free cells once opening cells are cut out; opening cells then join their nearest room.
The unknown cells behind the frontiers form one more room. A route from a listener to a cell runs in straight lines
between doorway centres, so the call reaches the listener through the first doorway of that route seen from the
listener. A cell the listener sees over free cells is heard from where it is, even through a doorway.
"""

from __future__ import annotations

import heapq
import math
import typing
from collections.abc import Callable

import attrs
import numpy as np
from scipy import ndimage

from arena_hearing.params import DriverGroup
from arena_hearing.search.frontiers import MapGrid, find_frontiers, label_openings, opening_mask

WALL = -1
_CROSS = ndimage.generate_binary_structure(2, 1)


def _joined(mask: np.ndarray, beside: np.ndarray) -> np.ndarray:
    """The 4-connected parts of ``mask`` that touch a cell of ``beside``."""
    labels, n = typing.cast(tuple[np.ndarray, int], ndimage.label(mask, structure=_CROSS))
    touched = np.zeros(n + 1, dtype=bool)
    touched[labels[np.asarray(ndimage.binary_dilation(beside, structure=_CROSS), dtype=bool)]] = True
    touched[0] = False
    return touched[labels]


@attrs.frozen
class Doorway:
    xy: tuple[float, float]
    rooms: tuple[int, ...]
    frontier: bool


@attrs.frozen(eq=False)
class Routes:
    """Per cell, the route distance to the listener, the openings it passes and the point a heard bearing points at."""

    distance: np.ndarray
    openings: np.ndarray
    target_x: np.ndarray
    target_y: np.ndarray


type Directions = Callable[[tuple[float, float]], Routes]


@attrs.frozen(eq=False)
class DoorwayGraph:
    grid: MapGrid
    room: np.ndarray
    doorway: np.ndarray
    doorways: tuple[Doorway, ...]
    unknown_room: int
    xs: np.ndarray
    ys: np.ndarray

    @property
    def n_rooms(self) -> int:
        """Known rooms plus the unknown room."""
        return self.unknown_room + 1

    @property
    def cells(self) -> np.ndarray:
        """Cells a caller can be in: free, and unknown behind a frontier."""
        return self.room != WALL

    @classmethod
    def from_map(cls, grid: MapGrid, *, opening_min_width_m: float, opening_max_width_m: float, opening_depth_m: float, min_frontier_cells: int) -> DoorwayGraph:
        mask = opening_mask(grid, opening_min_width_m, opening_max_width_m, opening_depth_m)
        labels, n_known = typing.cast(tuple[np.ndarray, int], ndimage.label(grid.free & ~mask, structure=_CROSS))
        room = labels - 1
        if n_known and mask.any():
            near_rows, near_cols = np.asarray(ndimage.distance_transform_edt(labels == 0, return_distances=False, return_indices=True), dtype=np.intp)
            room[mask] = room[near_rows[mask], near_cols[mask]]
        room[grid.unknown] = n_known
        room[grid.occupied] = WALL
        openings, n_openings = label_openings(mask)
        doorway = np.full(room.shape, -1, dtype=np.int64)
        doorways: list[Doorway] = []
        for label in range(1, n_openings + 1):
            cells = openings == label
            rows, cols = np.nonzero(cells)
            x, y = grid.cells_to_world(rows, cols).mean(axis=0)
            touching = room[np.asarray(ndimage.binary_dilation(cells, structure=_CROSS), dtype=bool)]
            doorway[cells] = len(doorways)
            doorways.append(Doorway(xy=(float(x), float(y)), rooms=tuple(sorted({int(r) for r in touching if r != WALL})), frontier=False))
        frontier_cells = np.zeros(room.shape, dtype=bool)
        for frontier in find_frontiers(grid, min_frontier_cells):
            rows = np.floor((frontier.cells_xy[:, 1] - grid.origin[1]) / grid.resolution).astype(int)
            cols = np.floor((frontier.cells_xy[:, 0] - grid.origin[0]) / grid.resolution).astype(int)
            frontier_cells[rows, cols] = True
            doorways.append(Doorway(xy=frontier.goal_xy, rooms=tuple(sorted({int(r) for r in room[rows, cols]} | {n_known})), frontier=True))
        if n_known:
            room[grid.unknown & ~_joined(grid.unknown, frontier_cells)] = WALL
        height, width = room.shape
        xs = grid.origin[0] + (np.arange(width) + 0.5) * grid.resolution
        ys = grid.origin[1] + (np.arange(height) + 0.5) * grid.resolution
        return cls(grid=grid, room=room, doorway=doorway, doorways=tuple(doorways), unknown_room=n_known, xs=xs, ys=ys)

    def cell_of(self, xy: tuple[float, float]) -> tuple[int, int]:
        """Raises ValueError for a point outside the map."""
        row = math.floor((xy[1] - self.grid.origin[1]) / self.grid.resolution)
        col = math.floor((xy[0] - self.grid.origin[0]) / self.grid.resolution)
        if not (0 <= row < self.room.shape[0] and 0 <= col < self.room.shape[1]):
            raise ValueError(f"{xy} lies outside the map")
        return row, col

    def room_at(self, xy: tuple[float, float]) -> int:
        return int(self.room[self.cell_of(xy)])

    def _standing(self, xy: tuple[float, float]) -> tuple[set[int], int]:
        """Rooms a listener at ``xy`` stands in and the doorway it stands in, -1 for none; raises ValueError where nobody can stand."""
        cell = self.cell_of(xy)
        if self.room[cell] == WALL:
            raise ValueError(f"{xy} lies in no room")
        own_doorway = int(self.doorway[cell])
        return {int(self.room[cell])} | (set(self.doorways[own_doorway].rooms) if own_doorway >= 0 else set()), own_doorway

    def opening_at(self, xy: tuple[float, float]) -> int | None:
        """Doorway a listener at ``xy`` listens at: the nearest one of its room, None in a room without any."""
        own_rooms, own_doorway = self._standing(xy)
        if own_doorway >= 0:
            return own_doorway
        return min((i for i, d in enumerate(self.doorways) if own_rooms & set(d.rooms)), key=lambda i: math.dist(xy, self.doorways[i].xy), default=None)

    def seen_from(self, xy: tuple[float, float]) -> np.ndarray:
        """Free cells whose straight line to ``xy`` runs over free cells only."""
        free, step = self.grid.free, 0.5 * self.grid.resolution
        distance = np.hypot(self.xs[None, :] - xy[0], self.ys[:, None] - xy[1])
        n_rays = math.ceil(2.0 * math.pi * float(distance.max()) / self.grid.resolution)
        angles = 2.0 * math.pi * np.arange(n_rays) / n_rays
        sight = np.zeros(n_rays)
        going = np.arange(n_rays)
        while going.size:
            rows = np.floor((xy[1] + np.sin(angles[going]) * sight[going] - self.grid.origin[1]) / self.grid.resolution).astype(int)
            cols = np.floor((xy[0] + np.cos(angles[going]) * sight[going] - self.grid.origin[0]) / self.grid.resolution).astype(int)
            inside = (rows >= 0) & (rows < free.shape[0]) & (cols >= 0) & (cols < free.shape[1])
            going, rows, cols = going[inside], rows[inside], cols[inside]
            going = going[free[rows, cols]]
            sight[going] += step
        bearing = np.arctan2(self.ys[:, None] - xy[1], self.xs[None, :] - xy[0])
        return free & (distance < sight[np.rint(bearing / (2.0 * math.pi) * n_rays).astype(int) % n_rays])

    def routes(self, xy: tuple[float, float]) -> Routes:
        """Routes from every cell to a listener at ``xy``; a listener inside a doorway hears the rooms it joins directly."""
        own_rooms, own_doorway = self._standing(xy)
        reach = self._reach(xy, own_rooms, own_doorway)
        gx, gy = np.meshgrid(self.xs, self.ys)
        distance = np.full(self.room.shape, np.inf)
        openings = np.zeros(self.room.shape, dtype=np.int64)
        target_x, target_y = gx.copy(), gy.copy()
        for room in range(self.n_rooms):
            cells = self.room == room
            if not cells.any():
                continue
            if room in own_rooms:
                distance[cells] = np.hypot(gx[cells] - xy[0], gy[cells] - xy[1])
                continue
            entries = [(i, reach[i]) for i, d in enumerate(self.doorways) if room in d.rooms and i in reach]
            if not entries:
                continue
            totals = np.stack([cost + np.hypot(gx[cells] - self.doorways[i].xy[0], gy[cells] - self.doorways[i].xy[1]) for i, (cost, _, _) in entries])
            best = np.argmin(totals, axis=0)
            distance[cells] = totals[best, np.arange(best.size)]
            openings[cells] = np.array([hops for _, (_, hops, _) in entries])[best]
            first = np.array([self.doorways[first].xy for _, (_, _, first) in entries])[best]
            target_x[cells], target_y[cells] = first[:, 0], first[:, 1]
        seen = self.seen_from(xy)
        distance[seen] = np.hypot(gx[seen] - xy[0], gy[seen] - xy[1])
        target_x[seen], target_y[seen] = gx[seen], gy[seen]
        return Routes(distance=distance, openings=openings, target_x=target_x, target_y=target_y)

    def _reach(self, xy: tuple[float, float], own_rooms: set[int], own_doorway: int) -> dict[int, tuple[float, int, int]]:
        """Per reachable doorway: route distance from the listener, doorways passed including it, first doorway passed."""
        queue = [(math.dist(xy, d.xy), 1, i, i) for i, d in enumerate(self.doorways) if i != own_doorway and own_rooms & set(d.rooms)]
        heapq.heapify(queue)
        reach: dict[int, tuple[float, int, int]] = {}
        while queue:
            cost, hops, i, first = heapq.heappop(queue)
            if i in reach:
                continue
            reach[i] = (cost, hops, first)
            for j, other in enumerate(self.doorways):
                if j not in reach and j != own_doorway and set(other.rooms) & set(self.doorways[i].rooms):
                    heapq.heappush(queue, (cost + math.dist(self.doorways[i].xy, other.xy), hops + 1, j, first))
        return reach


def default_graph(grid: MapGrid) -> DoorwayGraph:
    """The doorway graph with the openings and frontiers the search driver detects by default."""
    return DoorwayGraph.from_map(
        grid,
        opening_min_width_m=DriverGroup.OPENING_MIN_WIDTH_M.parsed_default(),
        opening_max_width_m=DriverGroup.OPENING_MAX_WIDTH_M.parsed_default(),
        opening_depth_m=DriverGroup.OPENING_DEPTH_M.parsed_default(),
        min_frontier_cells=DriverGroup.MIN_FRONTIER_CELLS.parsed_default(),
    )


def free_space_routes(graph: DoorwayGraph, xy: tuple[float, float]) -> Routes:
    """Rays in free space: every cell is heard directly over its straight-line distance."""
    graph.cell_of(xy)
    gx, gy = np.meshgrid(graph.xs, graph.ys)
    return Routes(distance=np.hypot(gx - xy[0], gy - xy[1]), openings=np.zeros(graph.room.shape, dtype=np.int64), target_x=gx, target_y=gy)
