"""Replay of one bearing log through the doorway graph, free-space triangulation and a belief per robot, run from a source checkout: python3 arena_hearing/tools/replay_team_belief.py LOG.

Prints, per belief, the share of calls heard at two or more different openings after which the rooms of the logged callers
held the most belief, and with --out draws the final belief of each beside the map.
LOG is a log directory (layout in arena_hearing/team_belief/log.py) or a pilot render CSV with its world.yaml beside it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from arena_rclpy_mixins.params import configure

from arena_hearing.params import HearingModelGroup, TeamBeliefGroup
from arena_hearing.team_belief.belief import Belief, PerRobotBelief, TeamBelief, TeamBeliefConfig, contestants
from arena_hearing.team_belief.graph import DoorwayGraph, default_graph
from arena_hearing.team_belief.hearing import HearingModel
from arena_hearing.team_belief.log import BearingLog
from arena_hearing.team_belief.pilot import read_pilot_log
from arena_hearing.team_belief.replay import replay, share


def _intensity(belief: Belief) -> np.ndarray:
    if isinstance(belief, PerRobotBelief):
        return np.max(np.stack([robot.intensity() for robot in belief.beliefs.values()]), axis=0)
    if isinstance(belief, TeamBelief):
        return belief.intensity()
    raise TypeError(f"{type(belief).__name__} has no intensity")


def render(log: BearingLog, graph: DoorwayGraph, beliefs: dict[str, Belief], out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = log.grid
    extent = (grid.origin[0], grid.origin[0] + grid.data.shape[1] * grid.resolution, grid.origin[1], grid.origin[1] + grid.data.shape[0] * grid.resolution)
    fig, axes = plt.subplots(1, len(beliefs), figsize=(4.2 * len(beliefs), 4.0), squeeze=False)
    for ax, (name, belief) in zip(axes[0], beliefs.items(), strict=True):
        ax.imshow(np.ma.masked_where(~grid.occupied, np.ones(grid.data.shape)), extent=extent, origin="lower", cmap="Greys", vmin=0.0, vmax=1.5, interpolation="nearest")
        intensity = _intensity(belief)
        ax.imshow(np.ma.masked_where(intensity <= 0.0, intensity), extent=extent, origin="lower", cmap="Oranges", alpha=0.85, interpolation="nearest")
        for doorway in graph.doorways:
            ax.plot(*doorway.xy, "o", ms=5, mfc="white", mec="black")
        for listen in log.listens:
            ax.plot(listen.x, listen.y, "s", ms=7, color="tab:cyan", mec="black")
        for caller in log.callers:
            ax.plot(caller.x, caller.y, "o", ms=8, color="tab:purple", mec="black")
        ax.set_title(name.replace("_", " "))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path, metavar="LOG", help="directory of a bearing log, or a pilot render CSV")
    parser.add_argument("--min-openings", type=int, default=2, help="different openings a call must be heard at to count")
    parser.add_argument("--out", type=Path, default=None, help="figure path, no figure without it")
    args = parser.parse_args(argv)

    log = BearingLog.read(args.log) if args.log.is_dir() else read_pilot_log(args.log)
    graph = default_graph(log.grid)
    beliefs = dict(contestants(graph, configure(HearingModel, HearingModelGroup), configure(TeamBeliefConfig, TeamBeliefGroup)))
    scores = replay(log, graph, beliefs)
    print(f"{len(log.bearings)} bearings, {len(scores)} calls, {sum(s.openings >= args.min_openings for s in scores)} heard at >= {args.min_openings} openings, {graph.n_rooms - 1} rooms, {len(graph.doorways)} doorways")
    for name in beliefs:
        print(f"  {name:14s} true room has the most belief after {share(scores, name, min_openings=args.min_openings):.2f} of those calls")
    if args.out is not None:
        print(f"wrote {render(log, graph, beliefs, args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
