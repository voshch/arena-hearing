"""Chance that a stopped or moving listener hears a call: logistic in the margin of the call over all noise at the listener."""

from __future__ import annotations

import math
from collections.abc import Sequence

import attrs
import numpy as np
from scipy import special


@attrs.frozen
class Worker:
    """A worker robot at work, level_db at 1 m."""

    xy: tuple[float, float]
    level_db: float


def _spread_db(distance: np.ndarray | float) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(distance, 1.0))


@attrs.frozen(kw_only=True)
class HearingModel:
    call_level_db: float
    opening_loss_db: float
    ambient_db: float
    drivetrain_db: float
    even_odds_margin_db: float
    width_db: float
    motion_shift_db: float

    def noise_db(self, listener_xy: tuple[float, float], *, workers: Sequence[Worker] = (), moving: bool = False) -> float:
        """Ambient, own drivetrain while moving, and every worker at work, summed in power."""
        levels = [self.ambient_db, *([self.drivetrain_db] if moving else []), *(w.level_db - float(_spread_db(math.dist(w.xy, listener_xy))) for w in workers)]
        return 10.0 * math.log10(sum(10.0 ** (level / 10.0) for level in levels))

    def margin(self, distance: np.ndarray, openings: np.ndarray, listener_xy: tuple[float, float], *, workers: Sequence[Worker] = (), moving: bool = False) -> np.ndarray:
        """Margin in dB per cell, -inf where the route distance is infinite."""
        return self.call_level_db - _spread_db(distance) - openings * self.opening_loss_db - self.noise_db(listener_xy, workers=workers, moving=moving)

    def chance(self, margin: np.ndarray, *, moving: bool = False) -> np.ndarray:
        """Logistic in the margin."""
        shift = self.even_odds_margin_db + (self.motion_shift_db if moving else 0.0)
        return special.expit((margin - shift) / self.width_db)
