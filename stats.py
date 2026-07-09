"""Persistent stats: your benchmark plus a per-method scoreboard for the
empirical comparison table (attempts, laps, best lap, compute used)."""

import json
import os
import time

STATS_FILE = os.path.join(os.path.dirname(__file__), "stats.json")

METHOD_KEYS = ["baseline", "shaped", "antithetic", "reinforce"]

def _blank_method():
    return {"attempts": 0, "laps": 0, "best": None,
            "cpu_seconds": 0.0, "wall_seconds": 0.0}


class Stats:
    def __init__(self, track_id=None):
        self.data = {"track": track_id, "player_best": None,
                     "methods": {k: _blank_method() for k in METHOD_KEYS}}
        if os.path.exists(STATS_FILE):
            try:
                with open(STATS_FILE) as f:
                    old = json.load(f)
            except (json.JSONDecodeError, OSError):
                old = {}
            # Lap times from a different track are meaningless -> start fresh
            if old.get("track") == track_id:
                self.data["player_best"] = old.get("player_best")
                for k in METHOD_KEYS:
                    if k in old.get("methods", {}):
                        self.data["methods"][k].update(old["methods"][k])
        self._cpu_mark = time.process_time()
        self._wall_mark = time.perf_counter()

    def save(self):
        with open(STATS_FILE, "w") as f:
            json.dump(self.data, f, indent=2)

    def method(self, key):
        return self.data["methods"][key]

    def record_attempt(self, key, lap_time):
        """Log one finished attempt. Returns True if it set a new record."""
        m = self.method(key)
        m["attempts"] += 1
        is_record = False
        if lap_time is not None:
            m["laps"] += 1
            if m["best"] is None or lap_time < m["best"]:
                m["best"] = round(lap_time, 3)
                is_record = True
        self.tick(key)
        self.save()
        return is_record

    def tick(self, key):
        """Charge CPU/wall time elapsed since the last tick to this method."""
        now_cpu, now_wall = time.process_time(), time.perf_counter()
        m = self.method(key)
        m["cpu_seconds"] += now_cpu - self._cpu_mark
        m["wall_seconds"] += now_wall - self._wall_mark
        self._cpu_mark, self._wall_mark = now_cpu, now_wall

    def reset_marks(self):
        """Call when entering training so idle/menu time isn't counted."""
        self._cpu_mark = time.process_time()
        self._wall_mark = time.perf_counter()

    def best_overall(self):
        bests = [m["best"] for m in self.data["methods"].values() if m["best"]]
        return min(bests) if bests else None

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = value


def fmt_time(seconds):
    if seconds is None:
        return "--"
    return f"{seconds:.2f}s"


def fmt_duration(seconds):
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"
