"""Track geometry: circuits with walls, checkpoints, a real finish line, and
named corners. Multiple named tracks live in TRACK_SPECS so the AI can be
trained on one and evaluated on another (generalization)."""

import numpy as np

DEFAULT_TRACK = "nordschleife-mini"


def _chaikin(points, iterations=3):
    """Smooth a closed polygon by corner-cutting."""
    pts = np.asarray(points, dtype=float)
    for _ in range(iterations):
        rolled = np.roll(pts, -1, axis=0)
        q = pts * 0.75 + rolled * 0.25
        r = pts * 0.25 + rolled * 0.75
        pts = np.empty((len(pts) * 2, 2))
        pts[0::2] = q
        pts[1::2] = r
    return pts


def _signed_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def segment_cross(p0, p1, a, b):
    """If segment p0->p1 crosses segment a->b, return fraction t along p0->p1, else None."""
    d = p1 - p0
    e = b - a
    denom = d[0] * e[1] - d[1] * e[0]
    if abs(denom) < 1e-12:
        return None
    ap = a - p0
    t = (ap[0] * e[1] - ap[1] * e[0]) / denom
    s = (ap[0] * d[1] - ap[1] * d[0]) / denom
    if 0.0 <= t <= 1.0 and 0.0 <= s <= 1.0:
        return t
    return None


TRACK_SPECS = {
    # Compact, wide Nordschleife. Car starts on the long bottom straight
    # (Döttinger Höhe) heading west.
    "nordschleife-mini": {
        "name": "Nordschleife (mini)",
        "half_width": 45,
        "waypoints": [
            (880, 680),   # 0  start/finish
            (560, 690),   # 1  Döttinger Höhe
            (260, 670),   # 2
            (140, 560),   # 3  Tiergarten
            (165, 430),   # 4  Hatzenbach
            (115, 300),   # 5
            (200, 160),   # 6  Flugplatz
            (400, 110),   # 7  Schwedenkreuz
            (560, 170),   # 8  Aremberg
            (590, 310),   # 9  Fuchsröhre
            (500, 420),   # 10 Adenauer Forst
            (620, 500),   # 11
            (760, 440),   # 12 Kallenhard
            (780, 295),   # 13
            (715, 225),   # 14 Wehrseifen (arc traced with short segments
            (705, 155),   # 15  so the wide road fits the U-turn)
            (770, 110),   # 16
            (880, 125),   # 17 Hohe Acht
            (1010, 190),  # 18 Wippermann
            (1060, 330),  # 19 Brünnchen
            (960, 440),   # 20 Pflanzgarten
            (1090, 530),  # 21 Karussell
            (1060, 650),  # 22 exit onto the straight
        ],
        "corner_names": {
            1: "Döttinger Höhe", 3: "Tiergarten", 4: "Hatzenbach", 6: "Flugplatz",
            7: "Schwedenkreuz", 8: "Aremberg", 9: "Fuchsröhre", 10: "Adenauer Forst",
            12: "Kallenhard", 14: "Wehrseifen", 17: "Hohe Acht", 18: "Wippermann",
            19: "Brünnchen", 20: "Pflanzgarten", 21: "Karussell",
        },
    },
    # Bahrain (Sakhir) — held-out track for the generalization study. Long
    # straights + heavy-braking hairpins, a different corner vocabulary.
    "bahrain": {
        "name": "Bahrain (Sakhir)",
        "half_width": 45,
        "waypoints": [
            (430, 690),   # 0  start/finish (main straight)
            (720, 690),   # 1
            (900, 660),   # 2  braking zone
            (965, 560),   # 3  Turn 1 hairpin
            (900, 470),   # 4
            (905, 375),   # 5  Turn 2-3
            (990, 330),   # 6
            (1085, 345),  # 7  Turn 4
            (1130, 225),  # 8
            (1050, 130),  # 9  Turn 5-6 (top right sweeper)
            (910, 110),   # 10
            (800, 165),   # 11 Turn 7
            (700, 250),   # 12
            (600, 190),   # 13 Turn 8
            (500, 120),   # 14 Turn 9-10 (top esses)
            (380, 140),   # 15
            (300, 250),   # 16 Turn 11
            (240, 370),   # 17
            (180, 480),   # 18 Turn 12-14 (smooth left edge)
            (230, 590),   # 19
            (340, 660),   # 20 Turn 15 (long left onto straight)
        ],
        "corner_names": {
            3: "Turn 1", 5: "Turn 2-3", 7: "Turn 4", 9: "Turn 5-6",
            11: "Turn 7", 13: "Turn 8", 14: "Turn 9-10", 16: "Turn 11",
            18: "Turn 12-14", 20: "Turn 15",
        },
    },
}


class Track:
    def __init__(self, track_id=DEFAULT_TRACK):
        spec = TRACK_SPECS[track_id]
        self.id = track_id
        self.name = spec["name"]
        self.half_width = spec["half_width"]
        self.cp_radius = self.half_width + 15  # checkpoint capture radius
        waypoints = spec["waypoints"]
        hw = self.half_width
        center = _chaikin(waypoints, iterations=3)
        self.spacing = 16.0
        self.center = self._resample(center, spacing=self.spacing)
        self.n_center = len(self.center)
        self.length = self.n_center * self.spacing
        # Unit tangent at each centerline point (toward the next one),
        # used to measure continuous progress along the track
        fwd = np.roll(self.center, -1, axis=0) - self.center
        self.tangents = fwd / np.linalg.norm(fwd, axis=1, keepdims=True)

        normals = self._normals(self.center)
        off_a = self.center + normals * hw
        off_b = self.center - normals * hw
        # The true outer wall is whichever offset encloses more area
        if abs(_signed_area(off_a)) >= abs(_signed_area(off_b)):
            self.outer, self.inner = off_a, off_b
            self.out_normals = normals
        else:
            self.outer, self.inner = off_b, off_a
            self.out_normals = -normals

        # Wall segments (A -> B), both loops combined, as numpy arrays
        self.seg_a = np.vstack([self.outer, self.inner])
        self.seg_b = np.vstack([np.roll(self.outer, -1, axis=0),
                                np.roll(self.inner, -1, axis=0)])
        self.seg_d = self.seg_b - self.seg_a
        self._seg_len_sq = np.einsum('ij,ij->i', self.seg_d, self.seg_d)

        # Checkpoints: every Nth centerline point, in driving order
        step = 8
        self.checkpoints = self.center[::step]
        self.n_checkpoints = len(self.checkpoints)

        # Finish line: the full track width at centerline point 0
        self.finish_a = self.inner[0].copy()
        self.finish_b = self.outer[0].copy()

        self.start_pos = self.center[0].copy()
        d = self.center[1] - self.center[0]
        self.start_heading = np.arctan2(d[1], d[0])

        # Corner name labels, offset outward from the track
        self.labels = []
        for idx, name in spec["corner_names"].items():
            wp = np.array(waypoints[idx], dtype=float)
            i = np.argmin(np.einsum('ij,ij->i', self.center - wp, self.center - wp))
            pos = self.center[i] + self.out_normals[i] * (hw + 14)
            self.labels.append((name, pos))

    @staticmethod
    def _resample(pts, spacing):
        closed = np.vstack([pts, pts[:1]])
        deltas = np.diff(closed, axis=0)
        dists = np.hypot(deltas[:, 0], deltas[:, 1])
        cum = np.concatenate([[0], np.cumsum(dists)])
        total = cum[-1]
        n = int(total // spacing)
        targets = np.linspace(0, total, n, endpoint=False)
        out = np.empty((n, 2))
        out[:, 0] = np.interp(targets, cum, closed[:, 0])
        out[:, 1] = np.interp(targets, cum, closed[:, 1])
        return out

    @staticmethod
    def _normals(pts):
        tangents = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
        tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
        return np.column_stack([-tangents[:, 1], tangents[:, 0]])

    def nearest_wall(self, p):
        """Returns (distance, closest_point, normal_toward_p) for the nearest wall."""
        ap = p - self.seg_a
        t = np.clip(np.einsum('ij,ij->i', ap, self.seg_d) / self._seg_len_sq, 0, 1)
        closest = self.seg_a + t[:, None] * self.seg_d
        diff = p - closest
        d_sq = np.einsum('ij,ij->i', diff, diff)
        i = np.argmin(d_sq)
        dist = np.sqrt(d_sq[i])
        normal = diff[i] / dist if dist > 1e-9 else self.out_normals[0]
        return dist, closest[i], normal

    def raycast(self, origin, angles, max_dist=250.0):
        """Distance to the nearest wall along each angle. Returns array of len(angles)."""
        d = np.column_stack([np.cos(angles), np.sin(angles)])  # (R, 2)
        ao = self.seg_a - origin                               # (N, 2)
        denom = d[:, 0:1] * self.seg_d[:, 1] - d[:, 1:2] * self.seg_d[:, 0]   # (R, N)
        cross_ao_seg = ao[:, 0] * self.seg_d[:, 1] - ao[:, 1] * self.seg_d[:, 0]
        cross_ao_d = ao[:, 0] * d[:, 1:2] - ao[:, 1] * d[:, 0:1]
        safe = np.where(np.abs(denom) > 1e-9, denom, 1)
        t = cross_ao_seg / safe
        s = cross_ao_d / safe
        hit = (np.abs(denom) > 1e-9) & (t > 0) & (s >= 0) & (s <= 1)
        t = np.where(hit, t, max_dist)
        return t.min(axis=1)

    def validate(self):
        """Sanity checks: track must not pinch or self-intersect."""
        pts = self.center
        n = len(pts)
        min_gap = np.inf
        for i in range(n):
            diffs = pts - pts[i]
            d = np.hypot(diffs[:, 0], diffs[:, 1])
            idx_dist = np.abs(np.arange(n) - i)
            ring = np.minimum(idx_dist, n - idx_dist)  # distance along the loop
            far = ring > 8
            if far.any():
                min_gap = min(min_gap, d[far].min())
        return min_gap
