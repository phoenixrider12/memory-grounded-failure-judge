"""Episodes and the causal window grid shared by every score.

A query at time t sees only the window (t - length, t]. Windows end on a fixed grid (every `stride_s`, starting at
`first_s`) and are shorter than `length_s` at the start of an episode. A window is labeled failing (y = 1) when its
end falls inside a failure span: for ViFailback and BotFails the single span from the failure onset to the end of the
episode, for AgiBot World and RoboVAD each annotated error segment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class WindowGrid:
    length_s: float = 2.0
    stride_s: float = 0.5
    first_s: float = 1.0

    def ends(self, num_frames: int, fps: float) -> np.ndarray:
        """Last frame index of every window that fits in the episode."""
        t = np.arange(self.first_s, (num_frames - 1) / fps + 1e-9, self.stride_s)
        return np.round(t * fps).astype(int)

    def start(self, end_frame: int, fps: float) -> int:
        return max(0, end_frame - round(self.length_s * fps) + 1)


@dataclass
class TaskEpisode:
    index: int  # unique within the dataset
    task: str
    success: bool
    fps: float
    num_frames: int
    avoid_frame: int | None  # episode-level failure onset (ViFailback, BotFails); None elsewhere
    correct_frame: int | None
    failure_type: str | None
    videos: dict[str, Path]
    signals: dict[str, np.ndarray] = field(repr=False)  # per-frame proprioception, see features/proprio.py
    grid: WindowGrid = WindowGrid()
    features: dict = field(default_factory=dict, repr=False)  # (encoder, camera) -> per-window array (bank)
    dataset: str = "vifailback"
    cameras: tuple = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    order: int | None = None  # recording order within the task (default: index)
    fail_spans: tuple | None = None  # ((start, end) frames, end exclusive); None = [avoid, end of episode)
    events: dict = field(default_factory=dict, repr=False)  # annotations: errors with causes, ignored intervals, ...

    @property
    def key(self) -> str:
        return f"{self.dataset}:{self.index}"

    @property
    def rec(self) -> int:
        return self.index if self.order is None else self.order

    @property
    def spans(self) -> tuple:
        if self.fail_spans is not None:
            return self.fail_spans
        return () if self.avoid_frame is None else ((self.avoid_frame, self.num_frames),)

    @property
    def avoid_s(self):
        return None if self.avoid_frame is None else self.avoid_frame / self.fps

    @cached_property
    def end_frames(self) -> np.ndarray:
        return self.grid.ends(self.num_frames, self.fps)

    @property
    def t(self) -> np.ndarray:
        """Query time (end of each window) in seconds."""
        return self.end_frames / self.fps

    @property
    def y(self) -> np.ndarray:
        """1 where the window end lies in a failure span."""
        f, y = self.end_frames, np.zeros(len(self.end_frames), int)
        for s, e in self.spans:
            y[(f >= s) & (f < e)] = 1
        return y

    @property
    def ttf(self) -> np.ndarray:
        """Seconds from the window end to the start of the current or next failure span (<= 0 inside a span, +inf if
        no failure follows)."""
        f, out = self.end_frames, np.full(len(self.end_frames), np.inf)
        for s, e in sorted(self.spans, reverse=True):  # earliest span wins
            hit = f < e
            out[hit] = (s - f[hit]) / self.fps
        return out

    def ignored(self) -> np.ndarray:
        """True for windows ending inside an ignored interval (AgiBot human takeovers, removed experience)."""
        f, out = self.end_frames, np.zeros(len(self.end_frames), bool)
        for a, b in self.events.get("ignore", []):
            out |= (f >= a) & (f < b)
        return out
