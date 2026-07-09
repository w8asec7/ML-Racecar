"""Track geometry invariants — these would have auto-caught the pinched
Bahrain drafts we found by eyeballing screenshots."""

import numpy as np
import pytest

from track import Track, TRACK_SPECS, segment_cross

ALL_TRACKS = list(TRACK_SPECS)


def _wall_self_crossings(wall):
    """Count near-neighbour segment pairs on one wall loop that intersect."""
    n = len(wall)
    bad = 0
    for i in range(n):
        for j in range(i + 2, min(i + 12, n if i > 0 else n - 1)):
            a, b = wall[i], wall[(i + 1) % n]
            c, d = wall[j % n], wall[(j + 1) % n]
            if segment_cross(a, b, c, d) is not None:
                bad += 1
    return bad


@pytest.mark.parametrize("tid", ALL_TRACKS)
def test_track_not_pinched(tid):
    """Opposite sides of the road never come closer than the road width."""
    t = Track(tid)
    assert t.validate() > 2 * t.half_width + 10


@pytest.mark.parametrize("tid", ALL_TRACKS)
def test_walls_do_not_self_intersect(tid):
    t = Track(tid)
    assert _wall_self_crossings(t.inner) == 0
    assert _wall_self_crossings(t.outer) == 0


@pytest.mark.parametrize("tid", ALL_TRACKS)
def test_track_basics(tid):
    t = Track(tid)
    assert t.n_checkpoints > 5
    assert t.cp_radius > t.half_width          # capture radius spans the road
    assert np.allclose(t.start_pos, t.center[0])
    assert np.hypot(*(t.finish_b - t.finish_a)) > t.half_width  # line spans road


def test_unknown_track_raises():
    with pytest.raises(KeyError):
        Track("monaco")
