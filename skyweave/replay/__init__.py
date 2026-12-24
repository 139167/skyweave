"""Replay recording and video rendering.

Keep Torch/Pillow-heavy modules lazy so lightweight sortie recording and the
rules pilot can run without training dependencies.
"""

from __future__ import annotations

from importlib import import_module

_FFA = {
    "FFAReplayEpisode",
    "FFAReplayStep",
    "record_ffa_episode",
    "render_ffa_checkpoint_replay",
    "render_ffa_replay",
}
_RECORDER = {"ReplayEpisode", "ReplaySegment", "record_episode", "rule_decision"}
_RENDERER = {"render_replay"}
__all__ = sorted(_FFA | _RECORDER | _RENDERER)


def __getattr__(name: str):
    if name in _FFA:
        return getattr(import_module(".ffa", __name__), name)
    if name in _RECORDER:
        return getattr(import_module(".recorder", __name__), name)
    if name in _RENDERER:
        return getattr(import_module(".renderer", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
