"""Local simulator console and self-contained replay, with the same frame format."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from ..core.airman import Command
from ..core.sortie import Sortie


def page(report: dict, *, live: bool = False) -> str:
    template = Path(__file__).with_name("sortie.html").read_text(encoding="utf8")
    payload = json.dumps(dict(live=live, **report), allow_nan=False, separators=(",", ":"))
    return template.replace("/*REPORT*/", payload.replace("<", r"\u003c"))


def export(flight: Sortie, directory: Path):
    report = {"summary": flight.summary(), "frames": flight.frames}
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "flight.json").write_text(json.dumps(report, allow_nan=False), encoding="utf8")
    (directory / "replay.html").write_text(page(report), encoding="utf8")


def render_video(
    flight: Sortie,
    output: Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 6,
) -> dict:
    """Render a continuous Sortie directly to H.264 MP4 (no HTML)."""
    if width < 1280 or height < 700 or fps < 2 or fps % 2:
        raise ValueError("Expected width>=1280, height>=700 and an even fps>=2")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for MP4 sortie rendering")
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as error:  # pragma: no cover - optional dependency
        raise RuntimeError("Pillow is required for MP4 sortie rendering") from error

    report = {"summary": flight.summary(), "frames": flight.frames}
    frames = report["frames"]
    if not frames:
        raise ValueError("Sortie has no frames")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    bg, panel, border = (7, 14, 26), (13, 25, 43), (38, 63, 94)
    text, muted = (231, 241, 255), (132, 153, 181)
    blue, red = (56, 189, 248), (251, 113, 133)
    green, yellow = (52, 211, 153), (251, 191, 36)

    def font(size: int, bold: bool = False):
        candidates = (
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
            if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        )
        for candidate in candidates:
            if Path(candidate).exists():
                try:
                    return ImageFont.truetype(candidate, size)
                except OSError:
                    pass
        return ImageFont.load_default()

    fonts = {
        "title": font(24, True),
        "large": font(26, True),
        "medium": font(17, True),
        "body": font(16),
        "small": font(13),
        "tiny": font(11),
    }
    map_rect = (26, 92, 872, 650)
    all_east = [s["ned_m"][1] for f in frames for s in (f["blue"], f["red"])]
    all_north = [s["ned_m"][0] for f in frames for s in (f["blue"], f["red"])]
    min_e, max_e = min(all_east), max(all_east)
    min_n, max_n = min(all_north), max(all_north)
    span_e = max(max_e - min_e, 1500.0)
    span_n = max(max_n - min_n, 1500.0)
    map_w = map_rect[2] - map_rect[0]
    map_h = map_rect[3] - map_rect[1]
    # Keep map coordinates close to real kilometres, with room for labels.
    pad = 0.09
    scale = min(map_w * (1 - 2 * pad) / span_e, map_h * (1 - 2 * pad) / span_n)
    mid_e, mid_n = (min_e + max_e) / 2, (min_n + max_n) / 2

    def to_pixel(state: dict) -> tuple[float, float]:
        x = (map_rect[0] + map_rect[2]) / 2 + (state["ned_m"][1] - mid_e) * scale
        y = (map_rect[1] + map_rect[3]) / 2 - (state["ned_m"][0] - mid_n) * scale
        return x, y

    def fmt_time(seconds: float) -> str:
        return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"

    def draw_panel(draw, rect, title, lines, color):
        x0, y0, x1, y1 = rect
        draw.rounded_rectangle(rect, radius=12, fill=panel, outline=border, width=1)
        draw.text((x0 + 12, y0 + 9), title, font=fonts["medium"], fill=color)
        for i, line in enumerate(lines):
            draw.text((x0 + 12, y0 + 37 + i * 22), line, font=fonts["body"], fill=text)

    def image_bytes(index: int) -> bytes:
        frame = frames[index]
        decision = frame.get("decision", {})
        image = Image.new("RGB", (width, height), bg)
        draw = ImageDraw.Draw(image)
        # Header
        draw.rectangle((0, 0, width, 72), fill=(10, 23, 42))
        draw.text((26, 13), "SKYWEAVE  /  CONTINUOUS SORTIE", font=fonts["medium"], fill=blue)
        draw.text((26, 38), f"{report['summary']['blue']}  vs  {report['summary']['red']}", font=fonts["body"], fill=text)
        phase = frame["phase"].upper()
        phase_color = green if phase == "WVR" else yellow
        draw.rounded_rectangle((width - 320, 16, width - 26, 58), radius=9, fill=(17, 38, 61), outline=phase_color, width=1)
        draw.text((width - 300, 27), f"{phase}   T+{fmt_time(frame['time_s'])}", font=fonts["medium"], fill=phase_color)

        # Tactical map
        draw.rounded_rectangle(map_rect, radius=14, fill=(8, 19, 35), outline=border, width=1)
        for i in range(1, 6):
            gx = map_rect[0] + map_w * i / 6
            gy = map_rect[1] + map_h * i / 6
            draw.line((gx, map_rect[1], gx, map_rect[3]), fill=(21, 39, 61), width=1)
            draw.line((map_rect[0], gy, map_rect[2], gy), fill=(21, 39, 61), width=1)
        # Trails
        for side, color in (("blue", blue), ("red", red)):
            points = [to_pixel(frames[j][side]) for j in range(index + 1)]
            if len(points) > 1:
                for j in range(1, len(points)):
                    u = j / len(points)
                    c = tuple(int(bg[k] + (color[k] - bg[k]) * (0.18 + 0.82 * u)) for k in range(3))
                    draw.line((*points[j - 1], *points[j]), fill=c, width=2)
        blue_xy, red_xy = to_pixel(frame["blue"]), to_pixel(frame["red"])
        draw.line((*blue_xy, *red_xy), fill=(73, 96, 123), width=1)
        for xy, state, color, label in (
            (blue_xy, frame["blue"], blue, "BLUE"),
            (red_xy, frame["red"], red, "RED"),
        ):
            h = math.radians(state["heading_deg"])
            fx, fy = math.sin(h), -math.cos(h)
            rx, ry = math.cos(h), math.sin(h)
            pts = [
                (xy[0] + fx * 15, xy[1] + fy * 15),
                (xy[0] - fx * 9 - rx * 8, xy[1] - fy * 9 - ry * 8),
                (xy[0] - fx * 9 + rx * 8, xy[1] - fy * 9 + ry * 8),
            ]
            if state["alive"]:
                draw.polygon(pts, fill=color)
            else:
                draw.line((xy[0] - 9, xy[1] - 9, xy[0] + 9, xy[1] + 9), fill=color, width=3)
                draw.line((xy[0] - 9, xy[1] + 9, xy[0] + 9, xy[1] - 9), fill=color, width=3)
            draw.text((xy[0] + 14, xy[1] - 22), label, font=fonts["small"], fill=color)
        draw.text((41, map_rect[1] + 10), "TACTICAL MAP  /  NED -> EAST-NORTH", font=fonts["tiny"], fill=muted)
        draw.text((41, map_rect[3] - 25), f"RANGE  {frame['range_km']:.2f} km", font=fonts["medium"], fill=text)
        if report["summary"].get("handoff_s") is not None:
            hs = report["summary"]["handoff_s"]
            if frame["time_s"] >= hs:
                draw.text((260, map_rect[3] - 25), f"HANDOFF @ {fmt_time(hs)}", font=fonts["small"], fill=green)

        # Telemetry panels
        bx0 = 890
        draw_panel(draw, (bx0, 92, width - 26, 238), "BLUE / PILOT", [
            f"SPD {frame['blue']['speed_mps']:6.1f} m/s    ALT {frame['blue']['altitude_m']:7.0f} m",
            f"HDG {frame['blue']['heading_deg']:5.1f} deg    BANK {frame['blue']['bank_deg']:6.1f}",
            f"MISSILES {frame['blue']['missiles']}    AMMO {frame['blue']['ammo']:.2f}    HP {frame['blue']['health']:.2f}",
            f"ALIVE {frame['blue']['alive']}    FLARES {frame['blue']['flares']}",
        ], blue)
        draw_panel(draw, (bx0, 250, width - 26, 396), "RED / OPPONENT", [
            f"SPD {frame['red']['speed_mps']:6.1f} m/s    ALT {frame['red']['altitude_m']:7.0f} m",
            f"HDG {frame['red']['heading_deg']:5.1f} deg    BANK {frame['red']['bank_deg']:6.1f}",
            f"MISSILES {frame['red']['missiles']}    AMMO {frame['red']['ammo']:.2f}    HP {frame['red']['health']:.2f}",
            f"ALIVE {frame['red']['alive']}    FLARES {frame['red']['flares']}",
        ], red)
        # Decision / event panel
        target = decision.get("target")
        target_line = (
            f"VECTOR H {math.degrees(target['heading_rad']) % 360:.0f} A {target['altitude_m']:.0f} V {target['speed_mps']:.0f}"
            if target else "NO VECTOR"
        )
        events = ", ".join(decision.get("events", [])) or "none"
        draw_panel(draw, (bx0, 408, width - 26, 650), "DECISION / EVENTS", [
            f"MODE {decision.get('mode', 'initial'):8}  REQ {str(decision.get('requested', '-'))[:32]}",
            f"EXEC {str(decision.get('executed', '-'))[:38]}",
            f"OPP  {str(decision.get('opponent', '-'))[:38]}",
            f"VERSION {decision.get('version', 0)}    CONTACT {decision.get('contact', '-')}",
            f"WARNING {decision.get('warning', '-')}    WEAPON {decision.get('weapon', '-')}",
            target_line[:58],
            f"EVENTS {events[:46]}",
            f"RESULT {report['summary'].get('result') or 'IN FLIGHT'} / {report['summary'].get('reason') or '-'}",
        ], text)
        # Timeline
        max_time = max(float(frames[-1]["time_s"]), 1.0)
        progress = min(1.0, frame["time_s"] / max_time)
        draw.rectangle((26, height - 34, width - 26, height - 30), fill=(28, 47, 70))
        draw.rectangle((26, height - 34, 26 + int((width - 52) * progress), height - 30), fill=blue)
        draw.text((26, height - 24), f"FRAME {index + 1:04d}/{len(frames):04d}   TIME {fmt_time(frame['time_s'])}", font=fonts["tiny"], fill=muted)
        draw.text((width - 370, height - 24), "MP4 VALIDATION  /  SKYWEAVE", font=fonts["tiny"], fill=muted)
        return image.tobytes()

    cmd = [
        ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-crf", "23", str(output),
    ]
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert process.stdin is not None
    repeats = fps // 2  # one decision step is 0.5 simulated seconds
    try:
        for index in range(len(frames)):
            payload = image_bytes(index)
            for _ in range(repeats):
                process.stdin.write(payload)
        process.stdin.close()
        code = process.wait()
        if code != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {code}")
    finally:
        if process.poll() is None:
            process.kill()
    return {
        "output_path": str(output),
        "width": width,
        "height": height,
        "fps": fps,
        "frames": len(frames) * repeats,
        "duration_s": len(frames) * repeats / fps,
        "seed": report["summary"]["seed"],
        "start": report["summary"]["start"],
        "result": report["summary"]["result"],
        "reason": report["summary"]["reason"],
        "phase": report["summary"]["phase"],
        "handoff_s": report["summary"]["handoff_s"],
        "steps": report["summary"]["steps"],
    }


class Console:
    """Single clock. A paused command executes exactly one tick, including its receipt."""

    def __init__(self, flight: Sortie, orders: list[Command], output: Path):
        self.flight, self.orders, self.output = flight, orders, output
        self.reset()

    def reset(self):
        self.flight.reset()
        for order in self.orders:
            self.flight.submit(order)

    def update(self, message: dict) -> dict:
        flight = self.flight
        if message.get("step") != len(flight.frames) - 1:
            raise ValueError("飞行进度已改变，请刷新页面")
        if message.get("reset"):
            self.reset()
            frame = flight.frames[0]
        else:
            if "command" in message:
                now = flight.time_s
                order = Command(max(flight.blue.modes) + 1, now, now, **message["command"])
                flight.submit(order)
            frame = flight.step()
            if flight.result:
                export(flight, self.output)
        return dict(summary=flight.summary(), frame=frame)


def serve(console: Console, port: int):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_body(self, data, mime, status=200):
            payload = data.encode("utf8")
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path != "/" or self.headers.get("Host") != host:
                return self.send_error(404)
            f = console.flight
            self.send_body(page(dict(summary=f.summary(), frames=f.frames), live=True), "text/html")

        def do_POST(self):
            if (self.path != "/tick" or self.headers.get("Host") != host
                    or self.headers.get("Origin") != "http://" + host
                    or self.headers.get_content_type() != "application/json"):
                return self.send_error(403)
            try:
                size = int(self.headers["Content-Length"])
                if not 1 <= size <= 2048:
                    raise ValueError("Invalid message length")
                message = json.loads(self.rfile.read(size))
                if not isinstance(message, dict):
                    raise ValueError("Expected an object")
                result = console.update(message)
            except (RuntimeError, TypeError, ValueError, OverflowError) as exc:
                return self.send_body(str(exc), "text/plain", 400)
            self.send_body(json.dumps(result, allow_nan=False), "application/json")

    if not 0 <= port <= 65535:
        raise ValueError("Invalid port")
    with HTTPServer(("127.0.0.1", port), Handler) as server:
        host = f"127.0.0.1:{server.server_port}"
        print(f"Skyweave · http://{host}/  (Ctrl+C 结束)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            if len(console.flight.frames) > 1:
                export(console.flight, console.output)
