"""Render recorded simulation episodes to MP4 with a tactical map and HUD."""

from __future__ import annotations

import math
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..core.concepts import TacticalConcepts, extract_concepts
from ..core.geometry import body_axes, wrap_angle
from ..core.state import AircraftState
from .recorder import ReplayEpisode, ReplaySegment

BG = (7, 14, 26)
PANEL = (13, 25, 43)
PANEL_ALT = (17, 32, 54)
BORDER = (38, 63, 94)
GRID = (25, 43, 67)
TEXT = (231, 241, 255)
MUTED = (132, 153, 181)
BLUE = (56, 189, 248)
RED = (251, 113, 133)
GREEN = (52, 211, 153)
YELLOW = (251, 191, 36)
WHITE = (255, 255, 255)

FONT_CANDIDATES = {
    "regular": [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    "bold": [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    "mono": [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Monaco.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ],
}


@lru_cache(maxsize=None)
def _font(size: int, style: str = "regular") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES.get(style, FONT_CANDIDATES["regular"]):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _blend(color_a: tuple[int, int, int], color_b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(color_a, color_b))


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: int) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if draw.textlength(candidate, font=font) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _interpolate_state(start: AircraftState, end: AircraftState, u: float) -> AircraftState:
    state = start.copy()
    state.position_ned_m = start.position_ned_m * (1.0 - u) + end.position_ned_m * u
    state.velocity_ned_mps = start.velocity_ned_mps * (1.0 - u) + end.velocity_ned_mps * u
    state.roll_rad = start.roll_rad * (1.0 - u) + end.roll_rad * u
    state.pitch_rad = start.pitch_rad * (1.0 - u) + end.pitch_rad * u
    state.yaw_rad = wrap_angle(
        start.yaw_rad + wrap_angle(end.yaw_rad - start.yaw_rad) * u
    )
    state.fuel_fraction = start.fuel_fraction * (1.0 - u) + end.fuel_fraction * u
    state.alive = start.alive if u < 0.999 else end.alive
    return state


def _format_time(seconds: float) -> str:
    minutes = int(seconds // 60)
    remainder = seconds - minutes * 60
    return f"{minutes:02d}:{remainder:04.1f}"


ALTITUDE_EXAGGERATION = 2.5


def _enu_position(state: AircraftState) -> np.ndarray:
    """Convert NED state position to render coordinates: east, north, altitude."""
    return np.array(
        [
            float(state.position_ned_m[1]),
            float(state.position_ned_m[0]),
            float(state.altitude_m),
        ],
        dtype=float,
    )


def _enu_forward(state: AircraftState) -> np.ndarray:
    ned = state.forward()
    return np.array([float(ned[1]), float(ned[0]), float(-ned[2])], dtype=float)


def _enu_right(state: AircraftState) -> np.ndarray:
    _, right_ned, _ = body_axes(state.roll_rad, state.pitch_rad, state.yaw_rad)
    return np.array(
        [float(right_ned[1]), float(right_ned[0]), float(-right_ned[2])],
        dtype=float,
    )


class _Scene3D:
    """Perspective camera and projected tactical volume."""

    def __init__(self, episode: ReplayEpisode, map_rect: tuple[int, int, int, int]) -> None:
        positions: list[np.ndarray] = []
        for segment in episode.segments:
            for state in (
                segment.start_own,
                segment.end_own,
                segment.start_target,
                segment.end_target,
            ):
                enu = _enu_position(state)
                positions.append(
                    np.array(
                        [enu[0], enu[1], enu[2] * ALTITUDE_EXAGGERATION],
                        dtype=float,
                    )
                )
        stack = np.stack(positions)
        min_xyz = stack.min(axis=0)
        max_xyz = stack.max(axis=0)
        horizontal_pad = max(700.0, 0.20 * max(max_xyz[0] - min_xyz[0], max_xyz[1] - min_xyz[1]))
        vertical_pad = max(250.0, 0.20 * max(max_xyz[2] - min_xyz[2], 1.0))
        min_xyz[0] -= horizontal_pad
        max_xyz[0] += horizontal_pad
        min_xyz[1] -= horizontal_pad
        max_xyz[1] += horizontal_pad
        min_xyz[2] -= vertical_pad
        max_xyz[2] += vertical_pad

        self.min_scaled = min_xyz
        self.max_scaled = max_xyz
        self.center = (min_xyz + max_xyz) / 2.0
        self.radius = max(float(np.linalg.norm(max_xyz - min_xyz) / 2.0), 2500.0)
        camera_direction = np.array([1.15, -1.55, 0.95], dtype=float)
        camera_direction /= np.linalg.norm(camera_direction)
        self.camera_position = self.center + camera_direction * (self.radius * 2.35)
        self.forward = self.center - self.camera_position
        self.forward /= np.linalg.norm(self.forward)
        world_up = np.array([0.0, 0.0, 1.0], dtype=float)
        self.right = np.cross(self.forward, world_up)
        self.right /= np.linalg.norm(self.right)
        self.up = np.cross(self.right, self.forward)
        self.up /= np.linalg.norm(self.up)

        self.map_rect = map_rect
        x0, y0, x1, y1 = map_rect
        self.width = x1 - x0
        self.height = y1 - y0
        self.cx = self.width / 2.0
        self.cy = self.height / 2.0 + 8.0
        self.focal = 0.92 * min(self.width, self.height)
        self.span_e = max_xyz[0] - min_xyz[0]
        self.span_n = max_xyz[1] - min_xyz[1]
        self.grid_step = 1000.0
        for step in (500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0, 50000.0):
            self.grid_step = step
            if max(self.span_e, self.span_n) / step <= 6.0:
                break

    def project(self, enu_m: np.ndarray) -> tuple[float, float, float] | None:
        point = np.array(
            [enu_m[0], enu_m[1], enu_m[2] * ALTITUDE_EXAGGERATION],
            dtype=float,
        )
        relative = point - self.camera_position
        depth = float(np.dot(relative, self.forward))
        if depth <= 80.0:
            return None
        camera_x = float(np.dot(relative, self.right))
        camera_y = float(np.dot(relative, self.up))
        u = self.cx + self.focal * camera_x / depth
        v = self.cy - self.focal * camera_y / depth
        return u, v, depth

    def screen_direction(self, scaled_vector: np.ndarray) -> tuple[float, float]:
        x = float(np.dot(scaled_vector, self.right))
        y = float(np.dot(scaled_vector, self.up))
        norm = math.hypot(x, y)
        if norm < 1e-6:
            return 0.0, -1.0
        return x / norm, -y / norm


def _draw_segment_3d(
    draw: ImageDraw.ImageDraw,
    scene: _Scene3D,
    start_enu: np.ndarray,
    end_enu: np.ndarray,
    color: tuple[int, int, int],
    width: int = 1,
) -> None:
    start = scene.project(start_enu)
    end = scene.project(end_enu)
    if start is None or end is None:
        return
    draw.line([(start[0], start[1]), (end[0], end[1])], fill=color, width=width)


def _draw_trail(
    draw: ImageDraw.ImageDraw,
    scene: _Scene3D,
    points_enu: list[np.ndarray],
    color: tuple[int, int, int],
    max_points: int = 180,
) -> None:
    visible = points_enu[-max_points:]
    for index in range(1, len(visible)):
        age = index / max(len(visible), 1)
        segment_color = _blend(PANEL, color, 0.18 + 0.82 * age)
        _draw_segment_3d(
            draw,
            scene,
            visible[index - 1],
            visible[index],
            segment_color,
            width=2,
        )


def _draw_aircraft(
    draw: ImageDraw.ImageDraw,
    scene: _Scene3D,
    state: AircraftState,
    color: tuple[int, int, int],
    label: str,
) -> None:
    enu = _enu_position(state)
    projected = scene.project(enu)
    if projected is None:
        return
    x, y, _ = projected
    def screen_direction(vector_enu: np.ndarray) -> tuple[float, float]:
        ahead = scene.project(enu + vector_enu * 300.0)
        if ahead is None:
            return 0.0, -1.0
        dx = ahead[0] - x
        dy = ahead[1] - y
        norm = math.hypot(dx, dy)
        if norm < 1e-6:
            return 0.0, -1.0
        return dx / norm, dy / norm

    forward_x, forward_y = screen_direction(_enu_forward(state))
    right_x, right_y = screen_direction(_enu_right(state))
    if math.hypot(right_x, right_y) < 1e-6:
        right_x, right_y = -forward_y, forward_x
    tip = (x + forward_x * 16.0, y + forward_y * 16.0)
    tail = (x - forward_x * 9.0, y - forward_y * 9.0)
    left = (
        tail[0] - right_x * 11.0,
        tail[1] - right_y * 11.0,
    )
    right = (
        tail[0] + right_x * 11.0,
        tail[1] + right_y * 11.0,
    )
    draw.polygon([tip, right, tail, left], fill=color, outline=WHITE)
    draw.line([tip, tail], fill=WHITE, width=1)
    draw.text(
        (x + 14.0, y - 18.0),
        f"{label} {state.altitude_m / 1000.0:.1f}km",
        font=_font(11, "bold"),
        fill=color,
    )


def _draw_envelope_sphere(
    draw: ImageDraw.ImageDraw,
    scene: _Scene3D,
    own: AircraftState,
    radius_m: float,
) -> None:
    enu = _enu_position(own)
    ring_points: list[tuple[float, float]] = []
    # Horizontal ring at own altitude.
    for theta in np.linspace(0.0, 2.0 * math.pi, 49):
        point = np.array(
            [
                enu[0] + radius_m * math.cos(theta),
                enu[1] + radius_m * math.sin(theta),
                enu[2],
            ]
        )
        projected = scene.project(point)
        if projected is not None:
            ring_points.append((projected[0], projected[1]))
    if len(ring_points) >= 2:
        draw.line(ring_points, fill=BLUE, width=2)

    # Two vertical cross-section rings give a 3D sphere cue.
    for plane in (0, 1):
        points: list[tuple[float, float]] = []
        for theta in np.linspace(0.0, 2.0 * math.pi, 33):
            offset_h = radius_m * math.cos(theta)
            offset_z = radius_m * math.sin(theta)
            if plane == 0:
                point = np.array([enu[0] + offset_h, enu[1], enu[2] + offset_z])
            else:
                point = np.array([enu[0], enu[1] + offset_h, enu[2] + offset_z])
            projected = scene.project(point)
            if projected is not None:
                points.append((projected[0], projected[1]))
        if len(points) >= 2:
            draw.line(points, fill=_blend(PANEL, BLUE, 0.55), width=1)


def _draw_volume_grid(
    draw: ImageDraw.ImageDraw,
    scene: _Scene3D,
) -> None:
    min_x, min_y, min_z = scene.min_scaled
    max_x, max_y, max_z = scene.max_scaled
    floor_alt = float(min_z / ALTITUDE_EXAGGERATION)
    top_alt = float(max_z / ALTITUDE_EXAGGERATION)

    step = scene.grid_step
    east_start = math.ceil(min_x / step) * step
    north_start = math.ceil(min_y / step) * step
    for east in np.arange(east_start, max_x + step * 0.5, step):
        _draw_segment_3d(
            draw,
            scene,
            np.array([east, min_y, floor_alt]),
            np.array([east, max_y, floor_alt]),
            GRID,
        )
    for north in np.arange(north_start, max_y + step * 0.5, step):
        _draw_segment_3d(
            draw,
            scene,
            np.array([min_x, north, floor_alt]),
            np.array([max_x, north, floor_alt]),
            GRID,
        )

    corners = [
        (min_x, min_y),
        (min_x, max_y),
        (max_x, min_y),
        (max_x, max_y),
    ]
    for east, north in corners:
        _draw_segment_3d(
            draw,
            scene,
            np.array([east, north, floor_alt]),
            np.array([east, north, top_alt]),
            BORDER,
        )

    # Altitude tick labels on one rear vertical edge.
    label_east, label_north = min_x, max_y
    for altitude in np.linspace(floor_alt, top_alt, 3):
        projected = scene.project(np.array([label_east, label_north, altitude]))
        if projected is None:
            continue
        x, y, _ = projected
        draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=MUTED)
        draw.text(
            (x - 8, y),
            f"{altitude / 1000.0:.1f}km",
            font=_font(10, "mono"),
            fill=MUTED,
            anchor="rm",
        )


def _draw_aircraft_stalks(
    draw: ImageDraw.ImageDraw,
    scene: _Scene3D,
    own: AircraftState,
    target: AircraftState,
) -> None:
    floor_alt = float(scene.min_scaled[2] / ALTITUDE_EXAGGERATION)
    for state, color in ((own, BLUE), (target, RED)):
        enu = _enu_position(state)
        ground = np.array([enu[0], enu[1], floor_alt])
        _draw_segment_3d(draw, scene, ground, enu, _blend(PANEL, color, 0.45), width=1)
        projected = scene.project(ground)
        if projected is not None:
            x, y, _ = projected
            draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=_blend(PANEL, color, 0.55))


def _draw_axes(
    draw: ImageDraw.ImageDraw,
    scene: _Scene3D,
) -> None:
    origin_x, origin_y = 58.0, scene.height - 58.0
    axes = [
        ("E", np.array([1.0, 0.0, 0.0]), GREEN),
        ("N", np.array([0.0, 1.0, 0.0]), RED),
        ("ALT", np.array([0.0, 0.0, ALTITUDE_EXAGGERATION]), BLUE),
    ]
    for label, vector, color in axes:
        dx, dy = scene.screen_direction(vector)
        length = 28.0
        tip = (origin_x + dx * length, origin_y + dy * length)
        draw.line([(origin_x, origin_y), tip], fill=color, width=2)
        draw.text(
            (tip[0] + dx * 7.0, tip[1] + dy * 7.0),
            label,
            font=_font(10, "bold"),
            fill=color,
            anchor="mm",
        )
    draw.ellipse([origin_x - 4, origin_y - 4, origin_x + 4, origin_y + 4], fill=WHITE)


def _draw_scene_3d(
    episode: ReplayEpisode,
    segment: ReplaySegment,
    own: AircraftState,
    target: AircraftState,
    concepts: TacticalConcepts,
    geometry: _Scene3D,
    own_trail: list[np.ndarray],
    target_trail: list[np.ndarray],
    progress: float,
    show_terminal: bool,
) -> Image.Image:
    image = Image.new("RGB", (geometry.width, geometry.height), PANEL)
    draw = ImageDraw.Draw(image)

    _draw_volume_grid(draw, geometry)
    _draw_aircraft_stalks(draw, geometry, own, target)
    _draw_envelope_sphere(
        draw,
        geometry,
        own,
        episode.tactical_config.gun_range_km * 1000.0,
    )
    _draw_trail(draw, geometry, own_trail, BLUE)
    _draw_trail(draw, geometry, target_trail, RED)
    if segment.gun_event:
        if segment.gun_event.get("blue_fired"):
            own_enu = _enu_position(own)
            _draw_segment_3d(
                draw,
                geometry,
                own_enu,
                own_enu + _enu_forward(own) * 1300.0,
                YELLOW,
                width=2,
            )
        if segment.gun_event.get("red_fired"):
            target_enu = _enu_position(target)
            _draw_segment_3d(
                draw,
                geometry,
                target_enu,
                target_enu + _enu_forward(target) * 1300.0,
                YELLOW,
                width=2,
            )
    _draw_aircraft(draw, geometry, target, RED, "RED-1")
    _draw_aircraft(draw, geometry, own, BLUE, "BLUE-1")
    _draw_axes(draw, geometry)

    draw.text(
        (18, 14),
        f"TACTICAL 3D VIEW  ·  ALT ×{ALTITUDE_EXAGGERATION:.1f}",
        font=_font(12, "bold"),
        fill=MUTED,
    )
    phase_label = "ENGAGED" if concepts.engagement_active else "HEAD-ON MERGE"
    draw.text(
        (geometry.width - 18, 14),
        phase_label,
        font=_font(11, "bold"),
        fill=GREEN if concepts.engagement_active else YELLOW,
        anchor="ra",
    )

    bar_x0, bar_x1, bar_y = 26, geometry.width - 26, geometry.height - 22
    draw.rounded_rectangle(
        [bar_x0, bar_y - 3, bar_x1, bar_y + 3],
        radius=3,
        fill=BORDER,
    )
    knob_x = bar_x0 + (bar_x1 - bar_x0) * max(0.0, min(1.0, progress))
    draw.rounded_rectangle(
        [bar_x0, bar_y - 3, knob_x, bar_y + 3],
        radius=3,
        fill=BLUE,
    )
    draw.ellipse([knob_x - 5, bar_y - 5, knob_x + 5, bar_y + 5], fill=WHITE)

    if show_terminal and episode.termination_reason:
        labels = {
            "gun_hit": ("GUN HIT", GREEN),
            "gun_envelope_reached": ("GUN ENVELOPE REACHED", GREEN),
            "blue_shot_down": ("BLUE SHOT DOWN", RED),
            "mutual_gun_hit": ("MUTUAL GUN HIT", YELLOW),
            "mutual_gun_solution": ("MUTUAL GUN SOLUTION", YELLOW),
            "timeout": ("EPISODE TIMEOUT", YELLOW),
            "own_altitude_loss": ("OWN AIRCRAFT LOST", RED),
            "target_altitude_loss": ("TARGET ALTITUDE LOSS", YELLOW),
        }
        label, color = labels.get(
            episode.termination_reason,
            (episode.termination_reason.upper(), YELLOW),
        )
        box_w = draw.textlength(label, font=_font(18, "bold")) + 44
        box_x0 = (geometry.width - box_w) / 2.0
        draw.rounded_rectangle(
            [box_x0, 48, box_x0 + box_w, 86],
            radius=10,
            fill=PANEL_ALT,
            outline=color,
            width=2,
        )
        draw.text(
            (geometry.width / 2.0, 67),
            label,
            font=_font(18, "bold"),
            fill=color,
            anchor="mm",
        )
    return image


def _draw_card(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
) -> None:
    draw.rounded_rectangle(box, radius=10, fill=PANEL, outline=BORDER, width=1)
    draw.text(
        (box[0] + 14, box[1] + 10),
        title,
        font=_font(11, "bold"),
        fill=MUTED,
    )


def _draw_hud(
    canvas: Image.Image,
    episode: ReplayEpisode,
    segment: ReplaySegment,
    own: AircraftState,
    target: AircraftState,
    concepts: TacticalConcepts,
    time_s: float,
) -> None:
    draw = ImageDraw.Draw(canvas)
    x0, x1 = 780, 1248
    width = x1 - x0

    # Mission card
    _draw_card(draw, (x0, 88, x1, 208), "MISSION")
    draw.text((x0 + 14, 112), f"T+ {_format_time(time_s)}", font=_font(26, "mono"), fill=TEXT)
    policy_badge = episode.policy_name.upper()
    badge_width = draw.textlength(policy_badge, font=_font(11, "bold")) + 20
    draw.rounded_rectangle(
        [x1 - badge_width - 12, 111, x1 - 12, 135],
        radius=8,
        fill=PANEL_ALT,
        outline=BLUE,
        width=1,
    )
    draw.text(
        (x1 - 12 - badge_width / 2.0, 123),
        policy_badge,
        font=_font(11, "bold"),
        fill=BLUE,
        anchor="mm",
    )
    phase_label = "ENGAGED" if concepts.engagement_active else "HEAD-ON MERGE"
    draw.text(
        (x0 + 14, 156),
        f"PHASE  {phase_label}",
        font=_font(12, "bold"),
        fill=GREEN if concepts.engagement_active else YELLOW,
    )
    backend_label = episode.backend.upper()
    draw.text(
        (x0 + 14, 176),
        f"BACKEND  {backend_label}",
        font=_font(11, "mono"),
        fill=TEXT,
    )
    draw.text(
        (x0 + 14, 190),
        f"SCENARIO  {episode.scenario_name}",
        font=_font(10),
        fill=MUTED,
    )

    # Concepts card
    y0, y1 = 218, 408
    _draw_card(draw, (x0, y0, x1, y1), "TACTICAL CONCEPTS")
    rows = [
        ("RANGE", f"{concepts.range_km:5.2f} km", "ANGLE-OFF", f"{concepts.angle_off_deg:5.1f}°"),
        ("ASPECT", f"{concepts.target_aspect_deg:5.1f}°", "CLOSURE", f"{concepts.closure_mps:+6.0f} m/s"),
        ("ENERGY ADV", f"{concepts.energy_advantage_m:+6.0f} m", "FUEL", f"{concepts.fuel_fraction * 100:5.1f}%"),
        (
            f"GUN LEAD {concepts.gun_lead_error_deg:4.1f}°",
            "YES" if concepts.gun_solution_ready else "NO",
            "ENEMY GUN",
            "YES" if concepts.enemy_gun_threat else "NO",
        ),
    ]
    row_y = y0 + 38
    for left_label, left_value, right_label, right_value in rows:
        draw.text((x0 + 14, row_y), left_label, font=_font(11, "bold"), fill=MUTED)
        left_color = (
            GREEN
            if left_label.startswith("GUN LEAD") and concepts.gun_solution_ready
            else TEXT
        )
        draw.text((x0 + 14, row_y + 16), left_value, font=_font(16, "mono"), fill=left_color)
        rx = x0 + width * 0.52
        draw.text((rx, row_y), right_label, font=_font(11, "bold"), fill=MUTED)
        value_color = (
            RED
            if right_label == "ENEMY GUN" and concepts.enemy_gun_threat
            else TEXT
        )
        draw.text((rx, row_y + 16), right_value, font=_font(16, "mono"), fill=value_color)
        row_y += 33

    # Aircraft card
    y0, y1 = 418, 550
    _draw_card(draw, (x0, y0, x1, y1), "AIRCRAFT")
    draw.text((x0 + 14, y0 + 40), "BLUE-1", font=_font(12, "bold"), fill=BLUE)
    draw.text(
        (x0 + 14, y0 + 60),
        f"ALT {own.altitude_m:6.0f} m   SPD {own.speed_mps:4.0f} m/s   HDG {math.degrees(own.yaw_rad) % 360:03.0f}°",
        font=_font(13, "mono"),
        fill=TEXT,
    )
    draw.text((x0 + 14, y0 + 84), "RED-1", font=_font(12, "bold"), fill=RED)
    draw.text(
        (x0 + 14, y0 + 104),
        f"ALT {target.altitude_m:6.0f} m   SPD {target.speed_mps:4.0f} m/s   HDG {math.degrees(target.yaw_rad) % 360:03.0f}°",
        font=_font(13, "mono"),
        fill=TEXT,
    )

    # Decision card
    y0, y1 = 560, 688
    _draw_card(draw, (x0, y0, x1, y1), "DECISION BASIS")
    target = segment.flight_target
    flight_path_angle = target.get("flight_path_angle_rad")
    bank_angle = target.get("bank_angle_rad")
    if bank_angle is not None and flight_path_angle is not None:
        action_line = (
            f"ACTION  BANK {math.degrees(bank_angle):+5.1f}°  "
            f"FPA {math.degrees(flight_path_angle):+5.1f}°  "
            f"SPD {target['speed_mps']:3.0f} m/s"
        )
    elif flight_path_angle is not None:
        action_line = (
            f"ACTION  HDG {math.degrees(target['heading_rad']) % 360:03.0f}°  "
            f"FPA {math.degrees(flight_path_angle):+5.1f}°  "
            f"SPD {target['speed_mps']:3.0f} m/s"
        )
    else:
        action_line = (
            f"ACTION  HDG {math.degrees(target['heading_rad']) % 360:03.0f}°  "
            f"ALT {target['altitude_m']:4.0f} m  SPD {target['speed_mps']:3.0f} m/s"
        )
    draw.text((x0 + 14, y0 + 38), action_line, font=_font(12, "mono"), fill=TEXT)

    if segment.decision:
        skill = segment.decision.get("selected_skill", "N/A")
        confidence = float(segment.decision.get("confidence", 0.0))
        draw.text(
            (x0 + 14, y0 + 60),
            f"SKILL  {skill}   CONF {confidence:.2f}",
            font=_font(12, "bold"),
            fill=GREEN,
        )
        rationale = segment.decision.get("rationale") or [segment.decision.get("explanation", "")]
        basis_text = " ".join(str(item) for item in rationale[:2])
        basis_y = y0 + 80
    else:
        draw.text(
            (x0 + 14, y0 + 60),
            "POLICY  learned actor (deterministic mean)",
            font=_font(12, "bold"),
            fill=GREEN,
        )
        basis_text = (
            "Actor outputs a physical flight-target increment; "
            "all constraints remain enforced by the flight-control layer."
        )
        basis_y = y0 + 80

    for line in _wrap_text(draw, basis_text, _font(11), width - 28)[:3]:
        draw.text((x0 + 14, basis_y), line, font=_font(11), fill=MUTED)
        basis_y += 16

    draw.text(
        (x0 + 14, y1 - 22),
        f"REWARD  {segment.reward:+.2f}   RANGE {concepts.range_km:.2f} km",
        font=_font(11, "mono"),
        fill=MUTED,
    )


def _draw_header(
    canvas: Image.Image,
    episode: ReplayEpisode,
) -> None:
    draw = ImageDraw.Draw(canvas)
    draw.text((32, 16), episode.title, font=_font(23, "bold"), fill=TEXT)
    draw.text(
        (1248, 26),
        "SKYWEAVE  ·  INTERPRETABLE AIR COMBAT PLATFORM",
        font=_font(11, "bold"),
        fill=MUTED,
        anchor="ra",
    )
    draw.line([(32, 68), (1248, 68)], fill=BORDER, width=1)


def _render_frame(
    episode: ReplayEpisode,
    segment: ReplaySegment,
    u: float,
    progress: float,
    width: int,
    height: int,
    geometry: _Scene3D,
    own_trail: list[np.ndarray],
    target_trail: list[np.ndarray],
    show_terminal: bool,
) -> Image.Image:
    own = _interpolate_state(segment.start_own, segment.end_own, u)
    target = _interpolate_state(segment.start_target, segment.end_target, u)
    engagement_active = bool(segment.end_concepts.get("engagement_active", True))
    concepts = extract_concepts(
        own,
        target,
        episode.tactical_config,
        engagement_active=engagement_active,
    )
    time_s = segment.start_time_s + (segment.end_time_s - segment.start_time_s) * u

    canvas = Image.new("RGB", (width, height), BG)
    _draw_header(canvas, episode)
    map_image = _draw_scene_3d(
        episode,
        segment,
        own,
        target,
        concepts,
        geometry,
        own_trail,
        target_trail,
        progress,
        show_terminal,
    )
    canvas.paste(map_image, (geometry.map_rect[0], geometry.map_rect[1]))
    ImageDraw.Draw(canvas).rounded_rectangle(
        [
            geometry.map_rect[0] - 1,
            geometry.map_rect[1] - 1,
            geometry.map_rect[2] + 1,
            geometry.map_rect[3] + 1,
        ],
        radius=10,
        outline=BORDER,
        width=1,
    )
    _draw_hud(canvas, episode, segment, own, target, concepts, time_s)
    return canvas


def render_replay(
    episode: ReplayEpisode,
    output_path: str | Path,
    *,
    poster_path: str | Path | None = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 20,
    hold_seconds: float = 1.5,
) -> dict[str, Any]:
    """Render a ReplayEpisode to MP4 with ffmpeg and optionally save a poster."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for MP4 replay rendering.")
    requested_width = int(width) - (int(width) % 2)
    requested_height = int(height) - (int(height) % 2)
    width = 1280
    height = 720
    fps = max(1, int(fps))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if poster_path is not None:
        Path(poster_path).parent.mkdir(parents=True, exist_ok=True)

    map_rect = (32, 88, 760, 688)
    geometry = _Scene3D(episode, map_rect)
    hold_frames = max(1, int(round(hold_seconds * fps)))
    frames_per_segment = [
        max(1, int(round((segment.end_time_s - segment.start_time_s) * fps)))
        for segment in episode.segments
    ]
    total_frames = sum(frames_per_segment) + hold_frames
    poster_target = (
        total_frames - hold_frames - 1
        if episode.termination_reason in {"gun_hit", "gun_envelope_reached"}
        else total_frames // 2
    )

    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{requested_width}x{requested_height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None

    own_trail: list[np.ndarray] = []
    target_trail: list[np.ndarray] = []
    total_duration = episode.segments[-1].end_time_s
    frame_index = 0
    poster_saved = False

    try:
        for segment_index, segment in enumerate(episode.segments):
            frame_count = frames_per_segment[segment_index]
            for sub_index in range(frame_count):
                u = sub_index / frame_count
                own = _interpolate_state(segment.start_own, segment.end_own, u)
                target = _interpolate_state(segment.start_target, segment.end_target, u)
                own_trail.append(_enu_position(own))
                target_trail.append(_enu_position(target))
                time_s = segment.start_time_s + (segment.end_time_s - segment.start_time_s) * u
                progress = time_s / max(total_duration, 1e-6)
                is_final_segment = segment_index == len(episode.segments) - 1
                show_terminal = bool(
                    is_final_segment
                    and segment.end_termination_reason is not None
                    and u >= 0.6
                )
                image = _render_frame(
                    episode,
                    segment,
                    u,
                    progress,
                    width,
                    height,
                    geometry,
                    own_trail,
                    target_trail,
                    show_terminal,
                )
                output_image = image
                if requested_width != width or requested_height != height:
                    output_image = image.resize(
                        (requested_width, requested_height),
                        Image.Resampling.LANCZOS,
                    )
                if (
                    poster_path is not None
                    and not poster_saved
                    and frame_index == poster_target
                ):
                    output_image.save(poster_path)
                    poster_saved = True
                process.stdin.write(output_image.tobytes())
                frame_index += 1

        final_segment = episode.segments[-1]
        final_image = _render_frame(
            episode,
            final_segment,
            1.0,
            1.0,
            width,
            height,
            geometry,
            own_trail,
            target_trail,
            show_terminal=episode.termination_reason is not None,
        )
        final_output_image = final_image
        if requested_width != width or requested_height != height:
            final_output_image = final_image.resize(
                (requested_width, requested_height),
                Image.Resampling.LANCZOS,
            )
        if poster_path is not None and not poster_saved:
            final_output_image.save(poster_path)
        for _ in range(hold_frames):
            process.stdin.write(final_output_image.tobytes())
            frame_index += 1
    finally:
        process.stdin.close()

    stderr = b""
    if process.stderr is not None:
        stderr = process.stderr.read()
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(
            f"ffmpeg failed with code {return_code}: {stderr.decode(errors='replace')}"
        )

    return {
        "output_path": str(output),
        "poster_path": str(poster_path) if poster_path is not None else None,
        "frames": frame_index,
        "duration_s": frame_index / fps,
        "width": requested_width,
        "height": requested_height,
        "fps": fps,
    }

