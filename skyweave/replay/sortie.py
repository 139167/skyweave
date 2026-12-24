"""Local simulator console and self-contained replay, with the same frame format."""

from __future__ import annotations

import json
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
