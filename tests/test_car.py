"""Car physics + lap-timing invariants."""

import numpy as np

from car import Car
from track import Track


def test_fresh_car_has_no_lap():
    car = Car(Track())
    assert car.lap_time is None
    assert car.laps_done == 0
    assert car.cp_count == 0


def test_progress_index_never_retreats():
    """The coarse progress index only advances within a lap — this is what
    stops a car from farming reward by oscillating across a point on the spot.
    (It resets to 0 when a lap completes, hence the laps_done guard.)"""
    car = Car(Track())
    rng = np.random.default_rng(0)
    last_idx, last_laps = car.progress_idx, car.laps_done
    for _ in range(4000):
        car.step(rng.uniform(-1, 1), 1.0)
        if car.laps_done == last_laps:
            assert car.progress_idx >= last_idx
        last_idx, last_laps = car.progress_idx, car.laps_done


def test_total_progress_monotonic_within_one_segment():
    """Career progress is monotonic up to sub-segment interpolation wobble,
    which is bounded by a single centerline spacing."""
    track = Track()
    car = Car(track)
    rng = np.random.default_rng(0)
    last = car.total_progress
    for _ in range(4000):
        car.step(rng.uniform(-1, 1), 1.0)
        assert car.total_progress + track.spacing >= last
        last = car.total_progress


def test_wall_bounce_keeps_car_finite():
    """Full throttle straight into walls must bounce, never blow up."""
    car = Car(Track())
    for _ in range(3000):
        car.step(1.0, 1.0)
        assert np.all(np.isfinite(car.pos))


def test_lap_requires_completing_the_circuit():
    """A car that never passes the checkpoints can't register a lap, even
    though checkpoint 0 sits right on the finish line at the start."""
    car = Car(Track())
    for _ in range(200):
        car.step(0.0, 0.0)          # barely move; never go around
        assert car.lap_time is None
    assert car.laps_done == 0
