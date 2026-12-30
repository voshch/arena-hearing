from __future__ import annotations

import math

import numpy as np
import pytest

from arena_hearing.team_belief.hearing import HearingModel, Worker


def _model() -> HearingModel:
    return HearingModel(call_level_db=60.0, opening_loss_db=12.0, ambient_db=30.0, drivetrain_db=50.0, even_odds_margin_db=6.0, width_db=3.0, motion_shift_db=4.0)


def _margin(model: HearingModel, distance: float, openings: int = 0, *, moving: bool = False, workers: tuple[Worker, ...] = ()) -> float:
    return float(model.margin(np.array([distance]), np.array([openings]), (0.0, 0.0), workers=workers, moving=moving)[0])


def test_a_call_at_one_metre_in_quiet_clears_the_ambient_by_its_level() -> None:
    assert _margin(_model(), 1.0) == pytest.approx(30.0)


def test_spreading_costs_six_decibels_per_doubled_distance() -> None:
    assert _margin(_model(), 4.0) == pytest.approx(30.0 - 20.0 * math.log10(4.0))


def test_a_call_closer_than_one_metre_counts_as_one_metre() -> None:
    assert _margin(_model(), 0.2) == pytest.approx(30.0)


def test_each_opening_on_the_route_costs_its_loss() -> None:
    assert _margin(_model(), 1.0, openings=2) == pytest.approx(6.0)


def test_noise_sources_add_in_power() -> None:
    worker = Worker(xy=(2.0, 0.0), level_db=30.0 + 20.0 * math.log10(2.0))
    assert _margin(_model(), 1.0, workers=(worker,)) == pytest.approx(30.0 - 10.0 * math.log10(2.0))


def test_the_drivetrain_is_heard_only_while_moving() -> None:
    assert _margin(_model(), 1.0, moving=True) == pytest.approx(60.0 - 10.0 * math.log10(10.0**3 + 10.0**5))


def test_half_of_the_calls_are_heard_at_the_even_odds_margin() -> None:
    assert float(_model().chance(np.array([6.0]))[0]) == pytest.approx(0.5)


def test_motion_raises_the_even_odds_margin_by_the_motion_shift() -> None:
    assert float(_model().chance(np.array([10.0]), moving=True)[0]) == pytest.approx(0.5)


def test_an_unreachable_cell_is_never_heard() -> None:
    model = _model()
    assert float(model.chance(model.margin(np.array([np.inf]), np.array([0]), (0.0, 0.0)))[0]) == 0.0
