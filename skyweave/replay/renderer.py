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
from ..core.geometry import wrap_angle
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


class _MapGeometry:
    def __init__(self, episode: ReplayEpisode, map_rect: tuple[int, int, int, int]) -> None:
        positions = []
        for segment in episode.segments:
            positions.extend(
                [
                    segment.start_own.position_ned_m,
                    segment.end_own.position_ned_m,
                    segment.start_target.position_ned_m,
                    segment.end_target.position_ned_m,
                ]
            )
        stack = np.stack(positions)
        norths = stack[:, 0]
        easts = stack[:, 1]
        self.center_north = float((norths.min() + norths.max()) / 2.0)
        self.center_east = float((easts.min() + easts.max()) / 2.0)
        half_span = max(
            float((norths.max() - norths.min()) / 2.0),
            float((easts.max() - easts.min()) / 2.0),
            2500.0,
        )
        self.half_extent = half_span * 1.25
        self.map_rect = map_rect
        x0, y0, x1, y1 = map_rect
        self.width = x1 - x0
        self.height = y1 - y0
        self.cx = self.width / 2.0
        self.cy = self.height / 2.0 + 8.0
        inner_size = min(self.width, self.height) - 88.0
        self.scale = inner_size / (2.0 * self.half_extent)
        self.grid_step = 500.0
        for step in (500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0, 50000.0):
            self.grid_step = step
            if self.half_extent / step <= 6.0:
                break

    def to_pixel(self, position_ned_m: np.ndarray) -> tuple[float, float]:
        north = float(position_ned_m[0])
        east = float(position_ned_m[1])
        x = self.cx + (east - self.center_east) * self.scale
        y = self.cy - (north - self.center_north) * self.scale
        return x, y


def _draw_aircraft(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    yaw_rad: float,
    color: tuple[int, int, int],
    label: str,
) -> None:
    forward_x = math.sin(yaw_rad)
    forward_y = -math.cos(yaw_rad)
    perpendicular_x = -forward_y
    perpendicular_y = forward_x
    tip = (x + forward_x * 17.0, y + forward_y * 17.0)
    left = (
        x - forward_x * 10.0 - perpendicular_x * 8.0,
        y - forward_y * 10.0 - perpendicular_y * 8.0,
    )
    right = (
        x - forward_x * 10.0 + perpendicular_x * 8.0,
        y - forward_y * 10.0 + perpendicular_y * 8.0,
    )
    draw.polygon([tip, left, right], fill=color, outline=WHITE)
    draw.line([(x, y), (x + forward_x * 28.0, y + forward_y * 28.0)], fill=color, width=1)
    draw.text((x + 14.0, y - 20.0), label, font=_font(11, "bold"), fill=color)


def _draw_trail(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[float, float]],
    color: tuple[int, int, int],
    max_points: int = 180,
) -> None:
    visible = points[-max_points:]
    for index in range(1, len(visible)):
        age = index / max(len(visible), 1)
        segment_color = _blend(PANEL, color, 0.18 + 0.82 * age)
        draw.line([visible[index - 1], visible[index]], fill=segment_color, width=2)


def _draw_map(
    episode: ReplayEpisode,
    segment: ReplaySegment,
    own: AircraftState,
    target: AircraftState,
    concepts: TacticalConcepts,
    geometry: _MapGeometry,
    own_trail: list[tuple[float, float]],
    target_trail: list[tuple[float, float]],
    progress: float,
    show_terminal: bool,
) -> Image.Image:
    image = Image.new("RGB", (geometry.width, geometry.height), PANEL)
    draw = ImageDraw.Draw(image)

    # Grid
    grid_count = int(math.ceil(geometry.half_extent / geometry.grid_step))
    for k in range(-grid_count, grid_count + 1):
        north = geometry.center_north + k * geometry.grid_step
        east = geometry.center_east + k * geometry.grid_step
        _, y = geometry.to_pixel(np.array([north, geometry.center_east, 0.0]))
        x, _ = geometry.to_pixel(np.array([geometry.center_north, east, 0.0]))
        if 24 <= y <= geometry.height - 24:
            draw.line([(24, y), (geometry.width - 24, y)], fill=GRID, width=1)
        if 24 <= x <= geometry.width - 24:
            draw.line([(x, 24), (x, geometry.height - 24)], fill=GRID, width=1)

    own_x, own_y = geometry.to_pixel(own.position_ned_m)
    target_x, target_y = geometry.to_pixel(target.position_ned_m)
    gun_radius = episode.tactical_config.gun_range_km * 1000.0 * geometry.scale
    draw.ellipse(
        [
            own_x - gun_radius,
            own_y - gun_radius,
            own_x + gun_radius,
            own_y + gun_radius,
        ],
        fill=(10, 34, 48),
        outline=BLUE,
        width=2,
    )
    if gun_radius > 78:
        draw.text(
            (own_x - gun_radius + 8, own_y + gun_radius - 20),
            "GUN ENVELOPE",
            font=_font(10, "bold"),
            fill=BLUE,
        )

    _draw_trail(draw, own_trail, BLUE)
    _draw_trail(draw, target_trail, RED)
    _draw_aircraft(draw, target_x, target_y, target.yaw_rad, RED, "RED-1")
    _draw_aircraft(draw, own_x, own_y, own.yaw_rad, BLUE, "BLUE-1")

    # Compass and map labels
    draw.text((18, 14), "TACTICAL MAP  ·  N ↑", font=_font(12, "bold"), fill=MUTED)
    draw.text(
        (geometry.width - 18, 14),
        f"{geometry.half_extent / 1000.0:.1f} km radius",
        font=_font(11),
        fill=MUTED,
        anchor="ra",
    )

    # Timeline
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
            "gun_envelope_reached": ("GUN ENVELOPE REACHED", GREEN),
            "timeout": ("EPISODE TIMEOUT", YELLOW),
            "own_altitude_loss": ("OWN AIRCRAFT LOST", RED),
            "target_altitude_loss": ("TARGET ALTITUDE LOSS", YELLOW),
        }
        label, color = labels.get(episode.termination_reason, (episode.termination_reason.upper(), YELLOW))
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
    _draw_card(draw, (x0, 88, x1, 198), "MISSION")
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
    backend_label = episode.backend.upper()
    draw.text(
        (x0 + 14, 158),
        f"BACKEND  {backend_label}",
        font=_font(12, "mono"),
        fill=TEXT,
    )
    draw.text(
        (x0 + 14, 176),
        f"SCENARIO  {episode.scenario_name}",
        font=_font(11),
        fill=MUTED,
    )

    # Concepts card
    y0, y1 = 210, 400
    _draw_card(draw, (x0, y0, x1, y1), "TACTICAL CONCEPTS")
    rows = [
        ("RANGE", f"{concepts.range_km:5.2f} km", "ANGLE-OFF", f"{concepts.angle_off_deg:5.1f}°"),
        ("ASPECT", f"{concepts.target_aspect_deg:5.1f}°", "CLOSURE", f"{concepts.closure_mps:+6.0f} m/s"),
        ("ENERGY ADV", f"{concepts.energy_advantage_m:+6.0f} m", "FUEL", f"{concepts.fuel_fraction * 100:5.1f}%"),
        ("BVR ENV", "YES" if concepts.within_bvr_envelope else "NO", "GUN ENV", "YES" if concepts.within_gun_envelope else "NO"),
    ]
    row_y = y0 + 42
    for left_label, left_value, right_label, right_value in rows:
        draw.text((x0 + 14, row_y), left_label, font=_font(11, "bold"), fill=MUTED)
        draw.text((x0 + 14, row_y + 16), left_value, font=_font(16, "mono"), fill=TEXT)
        rx = x0 + width * 0.52
        draw.text((rx, row_y), right_label, font=_font(11, "bold"), fill=MUTED)
        value_color = GREEN if (right_label == "GUN ENV" and concepts.within_gun_envelope) else TEXT
        draw.text((rx, row_y + 16), right_value, font=_font(16, "mono"), fill=value_color)
        row_y += 34

    # Aircraft card
    y0, y1 = 412, 540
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
    y0, y1 = 552, 688
    _draw_card(draw, (x0, y0, x1, y1), "DECISION BASIS")
    target = segment.flight_target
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
    geometry: _MapGeometry,
    own_trail: list[tuple[float, float]],
    target_trail: list[tuple[float, float]],
    show_terminal: bool,
) -> Image.Image:
    own = _interpolate_state(segment.start_own, segment.end_own, u)
    target = _interpolate_state(segment.start_target, segment.end_target, u)
    concepts = extract_concepts(own, target, episode.tactical_config)
    time_s = segment.start_time_s + (segment.end_time_s - segment.start_time_s) * u

    canvas = Image.new("RGB", (width, height), BG)
    _draw_header(canvas, episode)
    map_image = _draw_map(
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
    geometry = _MapGeometry(episode, map_rect)
    hold_frames = max(1, int(round(hold_seconds * fps)))
    frames_per_segment = [
        max(1, int(round((segment.end_time_s - segment.start_time_s) * fps)))
        for segment in episode.segments
    ]
    total_frames = sum(frames_per_segment) + hold_frames
    poster_target = (
        total_frames - hold_frames - 1
        if episode.termination_reason == "gun_envelope_reached"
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

    own_trail: list[tuple[float, float]] = []
    target_trail: list[tuple[float, float]] = []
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
                own_trail.append(geometry.to_pixel(own.position_ned_m))
                target_trail.append(geometry.to_pixel(target.position_ned_m))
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

