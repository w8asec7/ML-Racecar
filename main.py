"""AI Race Car — drive a benchmark lap, then train the AI with one of four
learning methods and compare them on the menu's empirical table.

Usage:
    python main.py                          # menu: [D]rive, [1-4] train
    python main.py --headless --method shaped
    python main.py --target 25              # override the benchmark time
"""

import argparse
import collections
import os
import sys

import numpy as np
import pygame

from car import Car, DT, SENSOR_ANGLES, SENSOR_RANGE
from methods import METHODS, METHOD_ORDER
from stats import Stats, fmt_time, fmt_duration
from track import Track, DEFAULT_TRACK, TRACK_SPECS

WIDTH, HEIGHT = 1240, 780
FAST_LEVELS = [1, 10, 40, 200]   # physics steps per frame, cycled with F
DEFAULT_TARGET = 30.0            # used only if you haven't driven a lap yet

# Colors
GRASS = (30, 52, 32)
ASPHALT = (52, 54, 58)
KERB = (210, 210, 215)
CHECKPOINT = (68, 78, 88)
START_LINE = (235, 225, 100)
CAR_AI = (250, 200, 60)
CAR_PLAYER = (240, 80, 80)
TRAIL = (250, 200, 60)
TEXT = (235, 235, 235)
DIM = (150, 150, 155)
LABEL = (120, 140, 122)
GOOD = (110, 220, 130)


# ---------------------------------------------------------------- rendering

def make_car_sprite(color):
    """A little top-down race car pointing +x."""
    surf = pygame.Surface((34, 22), pygame.SRCALPHA)
    dark = tuple(max(0, c - 90) for c in color)
    for x, y in [(4, 1), (22, 1), (4, 17), (22, 17)]:
        pygame.draw.rect(surf, (25, 25, 28), (x, y, 8, 4), border_radius=2)
    pygame.draw.rect(surf, color, (2, 4, 30, 14), border_radius=6)
    pygame.draw.rect(surf, tuple(min(255, c + 40) for c in color), (26, 6, 6, 10), border_radius=3)
    pygame.draw.rect(surf, dark, (14, 7, 9, 8), border_radius=3)
    pygame.draw.rect(surf, (25, 25, 28), (1, 3, 3, 16), border_radius=1)
    return surf


def draw_car(screen, car, sprite, show_sensors=False):
    if show_sensors:
        dists = car.track.raycast(car.pos, car.heading + SENSOR_ANGLES, SENSOR_RANGE)
        for ang, dist in zip(car.heading + SENSOR_ANGLES, dists):
            end = car.pos + dist * np.array([np.cos(ang), np.sin(ang)])
            pygame.draw.line(screen, (86, 100, 88), car.pos, end, 1)
    rotated = pygame.transform.rotate(sprite, -np.degrees(car.heading))
    screen.blit(rotated, rotated.get_rect(center=car.pos).topleft)


class Renderer:
    def __init__(self, screen, track):
        self.screen = screen
        self.track = track
        self.font = pygame.font.SysFont("menlo", 15)
        self.small = pygame.font.SysFont("menlo", 11)
        self.big = pygame.font.SysFont("menlo", 28, bold=True)
        self.background = pygame.Surface((WIDTH, HEIGHT))
        self._draw_track(self.background)

    def _draw_track(self, surf):
        t = self.track
        surf.fill(GRASS)
        pygame.draw.polygon(surf, ASPHALT, t.outer)
        pygame.draw.polygon(surf, GRASS, t.inner)
        for cp in t.checkpoints:
            pygame.draw.circle(surf, CHECKPOINT, cp, 3)
        pygame.draw.line(surf, START_LINE, t.finish_a, t.finish_b, 5)
        pygame.draw.lines(surf, KERB, True, t.outer, 2)
        pygame.draw.lines(surf, KERB, True, t.inner, 2)
        for name, pos in t.labels:
            text = self.small.render(name, True, LABEL)
            surf.blit(text, text.get_rect(center=pos).topleft)

    def frame(self):
        self.screen.blit(self.background, (0, 0))

    def line(self, text, x, y, color=TEXT):
        self.screen.blit(self.font.render(text, True, color), (x, y))

    def banner(self, text, color=GOOD):
        surf = self.big.render(text, True, color)
        self.screen.blit(surf, (WIDTH // 2 - surf.get_width() // 2, 14))

    def trail(self, points):
        for i, p in enumerate(points):
            if i % 2 == 0:
                pygame.draw.circle(self.screen, TRAIL, p, 1)

    def panel(self, x, y, w, h):
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        surf.fill((12, 20, 14, 215))
        self.screen.blit(surf, (x, y))


def method_table_rows(stats):
    """The empirical comparison table, one row per training method."""
    header = f"{'method':<52}{'attempts':>9}{'laps':>6}{'best lap':>10}{'cpu':>10}"
    rows = [(header, DIM)]
    best_overall = stats.best_overall()
    for i, key in enumerate(METHOD_ORDER):
        m = stats.method(key)
        label = f"[{i + 1}] {METHODS[key].label}"
        row = (f"{label:<52}{m['attempts']:>9}{m['laps']:>6}"
               f"{fmt_time(m['best']):>10}{fmt_duration(m['cpu_seconds']):>10}")
        is_best = m["best"] is not None and m["best"] == best_overall
        rows.append((row, CAR_AI if is_best else TEXT))
    return rows


# ---------------------------------------------------------------- drive mode

def drive_mode(screen, clock, track, stats, rend):
    car = Car(track)
    sprite = make_car_sprite(CAR_PLAYER)
    message, message_timer = "", 0.0

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return "quit"
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return "menu"
                if event.key == pygame.K_r:
                    car.respawn()

        keys = pygame.key.get_pressed()
        steer = (keys[pygame.K_RIGHT] or keys[pygame.K_d]) - (keys[pygame.K_LEFT] or keys[pygame.K_a])
        throttle = (keys[pygame.K_UP] or keys[pygame.K_w]) - (keys[pygame.K_DOWN] or keys[pygame.K_s])
        car.step(steer, throttle)

        if car.lap_time is not None:
            if stats["player_best"] is None or car.lap_time < stats["player_best"]:
                stats["player_best"] = round(car.lap_time, 3)
                stats.save()
                message = f"NEW BENCHMARK: {fmt_time(car.lap_time)}"
            else:
                message = f"Lap: {fmt_time(car.lap_time)}  (best {fmt_time(stats['player_best'])})"
            message_timer = 3.0

        rend.frame()
        draw_car(screen, car, sprite)
        rend.line("DRIVE MODE — arrows/WASD, R back to start, ESC menu", 15, 12)
        rend.line(f"lap time: {car.time:5.2f}s   your best: {fmt_time(stats['player_best'])}", 15, 32)
        rend.line(f"checkpoints: {car.cp_count}/{track.n_checkpoints - 1}   wall hits: {car.crashes}", 15, 52)
        if message_timer > 0:
            rend.banner(message)
            message_timer -= DT

        pygame.display.flip()
        clock.tick(60)


# ---------------------------------------------------------------- training

def train_mode(screen, clock, track, stats, rend, target, method_key):
    trainer = METHODS[method_key](track, stats)
    sprite = make_car_sprite(CAR_AI)
    trail = collections.deque(maxlen=700)
    stats.reset_marks()
    fast_i = 0

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                stats.tick(method_key); stats.save()
                return "quit"
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    stats.tick(method_key); stats.save()
                    return "menu"
                if event.key == pygame.K_f:
                    fast_i = (fast_i + 1) % len(FAST_LEVELS)

        for _ in range(FAST_LEVELS[fast_i]):
            result = trainer.step()
            trail.append(trainer.car.pos.copy())
            if result == "stuck":
                trail.clear()

        m = stats.method(method_key)
        beaten = m["best"] is not None and m["best"] <= target
        car = trainer.car

        rend.frame()
        rend.trail(trail)
        draw_car(screen, car, sprite, show_sensors=True)

        rend.line(f"TRAINING: {trainer.label}   [F] speed x{FAST_LEVELS[fast_i]}   ESC menu", 15, 12)
        rend.line(f"attempt {m['attempts'] + 1}   lap timer {car.time:5.1f}s"
                  f"   checkpoints {car.cp_count}/{track.n_checkpoints - 1}"
                  f"   wall hits {car.crashes}", 15, 32)
        rend.line(f"best: {fmt_time(m['best'])}   benchmark: {fmt_time(target)}"
                  f"   last attempt: {fmt_time(trainer.last_lap)}"
                  f"{'  (kept)' if trainer.last_kept else ''}", 15, 52)
        rend.line(trainer.hud_info(), 15, 72, DIM)
        rend.line(f"method totals — laps {m['laps']}   cpu {fmt_duration(m['cpu_seconds'])}"
                  f"   wall {fmt_duration(m['wall_seconds'])}", 15, 92, DIM)
        if beaten:
            rend.banner(f"BENCHMARK BEATEN!  AI {fmt_time(m['best'])} vs you {fmt_time(target)}")

        pygame.display.flip()
        clock.tick(60)


# ---------------------------------------------------------------- headless

def train_headless(track, stats, target, method_key, max_attempts=3000):
    trainer = METHODS[method_key](track, stats)
    stats.reset_marks()
    m = stats.method(method_key)
    start_attempts = m["attempts"]

    print(f"method: {trainer.label}")
    while m["attempts"] - start_attempts < max_attempts:
        result = trainer.step()
        if result is None:
            continue
        n = m["attempts"]
        if result == "lap" or n % 25 == 0:
            print(f"attempt {n:4d}  cp {trainer.last_cp:2d}"
                  f"  last_lap {fmt_time(trainer.last_lap):>8}"
                  f"  record {fmt_time(m['best']):>8}"
                  f"  score {trainer.last_score:7.0f}"
                  f"  {trainer.hud_info()}")
        if m["best"] is not None and m["best"] <= target:
            print(f"\nBenchmark {fmt_time(target)} beaten after {n} attempts!")
            break

    print(f"\n[{method_key}] totals: {m['attempts']} attempts, {m['laps']} laps, "
          f"best {fmt_time(m['best'])}, cpu {fmt_duration(m['cpu_seconds'])}")


# ---------------------------------------------------------------- menu

def menu(screen, clock, stats, rend, target):
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return "quit"
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return "quit"
                if event.key == pygame.K_d:
                    return "drive"
                for i, key in enumerate(METHOD_ORDER):
                    if event.key == getattr(pygame, f"K_{i + 1}"):
                        return f"train:{key}"

        rend.frame()
        rend.banner(f"AI RACE CAR — {rend.track.name.upper()}", TEXT)
        rend.panel(210, 160, 870, 320)
        y = 180
        rend.line("[D]  Drive — set the benchmark lap the AI must beat", 250, y)
        rend.line("[1-4]  Train — pick a learning method (compare them below)", 250, y + 26)
        rend.line(f"your best lap: {fmt_time(stats['player_best'])}    benchmark: {fmt_time(target)}"
                  + ("   (default — drive a lap to set your own!)" if stats["player_best"] is None else ""),
                  250, y + 62, CAR_PLAYER)

        y += 120
        for i, (text, color) in enumerate(method_table_rows(stats)):
            rend.line(text, 250, y + i * 24, color)

        pygame.display.flip()
        clock.tick(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="train without graphics")
    parser.add_argument("--method", choices=METHOD_ORDER, default="baseline",
                        help="training method (headless mode)")
    parser.add_argument("--target", type=float, default=None, help="override benchmark time (s)")
    parser.add_argument("--attempts", type=int, default=3000, help="max attempts (headless)")
    parser.add_argument("--track", default=DEFAULT_TRACK, choices=list(TRACK_SPECS),
                        help="which circuit to load")
    args = parser.parse_args()

    track = Track(args.track)
    stats = Stats(track.id)
    target = args.target or stats["player_best"] or DEFAULT_TARGET

    if args.headless:
        train_headless(track, stats, target, args.method, args.attempts)
        return

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption(f"AI Race Car — {track.name}")
    clock = pygame.time.Clock()
    rend = Renderer(screen, track)

    state = "menu"
    while state != "quit":
        target = args.target or stats["player_best"] or DEFAULT_TARGET
        if state == "menu":
            state = menu(screen, clock, stats, rend, target)
        elif state == "drive":
            state = drive_mode(screen, clock, track, stats, rend)
        elif state.startswith("train:"):
            state = train_mode(screen, clock, track, stats, rend, target,
                               state.split(":", 1)[1])

    stats.save()
    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
