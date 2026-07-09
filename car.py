"""Car physics with wall bouncing, raycast sensors, and precise lap timing."""

import numpy as np

from track import segment_cross

DT = 1.0 / 60.0          # fixed physics timestep -> deterministic lap times
MAX_SPEED = 320.0        # px/s
ACCEL = 300.0            # px/s^2
BRAKE = 500.0
DRAG = 0.6               # per second
TURN_RATE = 4.0          # rad/s at full steering
CAR_RADIUS = 9.0         # collision radius
BOUNCE_DAMPING = 0.35    # fraction of speed kept after hitting a wall
SENSOR_ANGLES = np.radians([-90, -45, 0, 45, 90])
SENSOR_RANGE = 250.0


class Car:
    def __init__(self, track):
        self.track = track
        self.pos = track.start_pos.copy()
        self.heading = track.start_heading
        self.speed = 0.0
        self.time = 0.0          # current lap timer
        self.next_cp = 1         # checkpoint 0 sits on the finish line
        self.cp_count = 0
        self.lap_time = None     # set for one step when a lap is completed
        self.laps_done = 0
        self.crashes = 0         # wall hits this lap
        self.last_lap_crashes = 0
        self.idle_time = 0.0     # seconds since last checkpoint
        self._crash_cooldown = 0.0
        # Continuous progress along the centerline (monotonic within a lap)
        self.progress_idx = 0    # furthest centerline point passed this lap
        self.progress_px = 0.0   # arc distance along this lap, in pixels
        self.total_progress = 0.0  # career distance: laps * length + progress_px

    def start_new_lap(self):
        """Reset lap bookkeeping but keep driving from where the car is."""
        self.time = 0.0
        self.next_cp = 1
        self.cp_count = 0
        self.lap_time = None
        self.crashes = 0
        self.idle_time = 0.0
        self.progress_idx = 0
        self.progress_px = 0.0

    def respawn(self):
        """Put the car back on the start line (used when hopelessly stuck)."""
        self.pos = self.track.start_pos.copy()
        self.heading = self.track.start_heading
        self.speed = 0.0
        self.start_new_lap()

    def sense(self):
        """Neural net inputs: 5 normalized ray distances + normalized speed."""
        rays = self.track.raycast(self.pos, self.heading + SENSOR_ANGLES, SENSOR_RANGE)
        return np.append(rays / SENSOR_RANGE, self.speed / MAX_SPEED)

    def step(self, steer, throttle):
        """Advance one timestep. steer, throttle in [-1, 1]."""
        self.lap_time = None

        if throttle >= 0:
            self.speed += throttle * ACCEL * DT
        else:
            self.speed += throttle * BRAKE * DT
        self.speed -= self.speed * DRAG * DT
        self.speed = float(np.clip(self.speed, 0.0, MAX_SPEED))

        # Steering authority grows with speed (can't turn a parked car)
        authority = 0.25 + 0.75 * (self.speed / MAX_SPEED)
        self.heading += steer * TURN_RATE * authority * DT

        prev = self.pos
        self.pos = self.pos + self.speed * DT * np.array(
            [np.cos(self.heading), np.sin(self.heading)])
        self.time += DT
        self.idle_time += DT
        self._crash_cooldown = max(0.0, self._crash_cooldown - DT)

        # Wall bounce: reflect velocity off the wall, lose most speed
        dist, closest, normal = self.track.nearest_wall(self.pos)
        if dist < CAR_RADIUS:
            self.pos = closest + normal * (CAR_RADIUS + 0.5)
            v = self.speed * np.array([np.cos(self.heading), np.sin(self.heading)])
            vn = v @ normal
            if vn < 0:
                v = v - 2.0 * vn * normal
            v *= BOUNCE_DAMPING
            self.speed = float(np.hypot(*v))
            if self.speed > 1.0:
                self.heading = float(np.arctan2(v[1], v[0]))
            if self._crash_cooldown == 0.0:
                self.crashes += 1
                self._crash_cooldown = 0.5

        # Continuous progress: project position onto the centerline, only
        # ever advancing (so wiggling back and forth can't farm progress)
        trk = self.track
        for _ in range(8):
            i = self.progress_idx % trk.n_center
            if (self.pos - trk.center[i]) @ trk.tangents[i] > trk.spacing:
                self.progress_idx += 1
            else:
                break
        i = self.progress_idx % trk.n_center
        along = float(np.clip((self.pos - trk.center[i]) @ trk.tangents[i],
                              0.0, trk.spacing))
        self.progress_px = self.progress_idx * trk.spacing + along
        self.total_progress = self.laps_done * trk.length + self.progress_px

        # Checkpoint progress (sequential, by proximity)
        cp = self.track.checkpoints[self.next_cp % self.track.n_checkpoints]
        if np.hypot(*(self.pos - cp)) < self.track.cp_radius:
            self.next_cp += 1
            self.cp_count += 1
            self.idle_time = 0.0

        # Lap completes only when the car actually crosses the finish line
        # after passing every checkpoint. Interpolate for an exact time.
        if self.cp_count >= self.track.n_checkpoints - 1:
            frac = segment_cross(prev, self.pos, self.track.finish_a, self.track.finish_b)
            if frac is not None:
                completed = self.time - DT + frac * DT
                self.laps_done += 1
                self.last_lap_crashes = self.crashes
                self.start_new_lap()
                self.time = DT * (1.0 - frac)   # sliver of this step past the line
                self.lap_time = completed        # visible to the caller for one step
