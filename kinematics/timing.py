"""Film-global device time (eng review F7).

device_time(f) = t0 + (1/fps) * integral_0^f time_scale(u) du

time_scale is piecewise: constant segments and smoothstep ramps. Both have
closed-form integrals with rational coefficients, so for a rational film time
(int or Fraction) device_time is an exact Fraction. Float input takes a float
path (used for dense motion-blur bakes), and numpy arrays are vectorized.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction

import numpy as np


def _q(v) -> Fraction:
    """Exact rational from a YAML number (0.002 -> 1/500, not the binary float)."""
    if isinstance(v, Fraction):
        return v
    if isinstance(v, int):
        return Fraction(v)
    return Fraction(str(v))


@dataclass(frozen=True)
class Segment:
    f0: Fraction
    f1: Fraction
    a: Fraction  # time_scale at f0
    b: Fraction  # time_scale at f1 (== a for constant segments)

    @property
    def is_constant(self) -> bool:
        return self.a == self.b

    @property
    def length(self) -> Fraction:
        return self.f1 - self.f0

    def scale(self, f):
        if self.is_constant:
            return self.a if not isinstance(f, (float, np.ndarray)) else float(self.a)
        x = (f - self.f0) / self.length
        s = x * x * (3 - 2 * x)
        if isinstance(f, (float, np.ndarray)):
            return float(self.a) + float(self.b - self.a) * s
        return self.a + (self.b - self.a) * s

    def integral(self, f):
        """integral_{f0}^{f} time_scale(u) du, in film frames."""
        if isinstance(f, (float, np.ndarray)):
            x = (f - float(self.f0)) / float(self.length)
            a, b, L = float(self.a), float(self.b), float(self.length)
        else:
            x = (f - self.f0) / self.length
            a, b, L = self.a, self.b, self.length
        if self.is_constant:
            return a * x * L
        return L * (a * x + (b - a) * (x ** 3 - x ** 4 / 2))

    @property
    def total(self) -> Fraction:
        if self.is_constant:
            return self.a * self.length
        return self.length * (self.a + self.b) / 2


class TimeCurve:
    def __init__(self, segments, t0, fps=30):
        segs = sorted(segments, key=lambda s: s.f0)
        if not segs or segs[0].f0 != 0:
            raise ValueError("time_scale must start at film frame 0")
        for p, n in zip(segs, segs[1:]):
            if p.f1 != n.f0:
                raise ValueError(f"time_scale gap or overlap at frame {p.f1} / {n.f0}")
            if p.b != n.a:
                raise ValueError(f"time_scale jumps at frame {n.f0}: {p.b} -> {n.a}")
        for s in segs:
            if s.a <= 0 or s.b <= 0:
                raise ValueError("time_scale must be positive")
        self.segments = segs
        self.t0 = _q(t0)
        self.fps = int(fps)
        self._starts = [s.f0 for s in segs]
        self._starts_f = np.array([float(s.f0) for s in segs])
        acc = [Fraction(0)]
        for s in segs:
            acc.append(acc[-1] + s.total)
        self._acc = acc  # integral up to each segment start (frames)
        self._acc_f = np.array([float(a) for a in acc])

    @classmethod
    def from_config(cls, cfg: dict) -> "TimeCurve":
        segs = []
        for row in cfg["time_scale"]:
            f0, f1 = _q(row["from"]), _q(row["to"])
            if "const" in row:
                v = _q(row["const"])
                segs.append(Segment(f0, f1, v, v))
            elif "ramp" in row:
                a, b = (_q(x) for x in row["ramp"])
                segs.append(Segment(f0, f1, a, b))
            else:
                raise ValueError(f"time_scale row needs const or ramp: {row}")
        return cls(segs, cfg["t0"], cfg.get("fps", 30))

    @property
    def end_frame(self) -> Fraction:
        return self.segments[-1].f1

    def _index(self, f) -> int:
        if f < 0 or f > self.end_frame:
            raise ValueError(f"film frame {f} outside [0, {self.end_frame}]")
        return max(0, min(bisect_right(self._starts, f) - 1, len(self.segments) - 1))

    def segment_at(self, f) -> Segment:
        return self.segments[self._index(f)]

    def time_scale(self, f):
        if isinstance(f, np.ndarray):
            out = np.empty_like(f, dtype=float)
            idx = self._indices(f)
            for i, s in enumerate(self.segments):
                m = idx == i
                if m.any():
                    out[m] = s.scale(f[m])
            return out
        return self.segment_at(f).scale(f)

    def _indices(self, f: np.ndarray) -> np.ndarray:
        if (f < 0).any() or (f > float(self.end_frame)).any():
            raise ValueError("film frames outside the curve")
        idx = np.searchsorted(self._starts_f, f, side="right") - 1
        return np.clip(idx, 0, len(self.segments) - 1)

    def device_time(self, f):
        """Device time (s) at film time f (frames). Exact Fraction for int/Fraction f."""
        if isinstance(f, np.ndarray):
            f = f.astype(float)
            out = np.empty_like(f)
            idx = self._indices(f)
            for i, s in enumerate(self.segments):
                m = idx == i
                if m.any():
                    out[m] = self._acc_f[i] + s.integral(f[m])
            return float(self.t0) + out / self.fps
        if isinstance(f, float):
            i = self._index(f)
            return float(self.t0) + (self._acc_f[i] + self.segments[i].integral(f)) / self.fps
        f = _q(f)
        i = self._index(f)
        return self.t0 + (self._acc[i] + self.segments[i].integral(f)) / self.fps

    def film_time(self, tau: float, lo: float = 0.0, hi: float | None = None) -> float:
        """Inverse of device_time (float), by bisection on [lo, hi] film frames."""
        hi = float(self.end_frame) if hi is None else hi
        a, b = lo, hi
        if not (self.device_time(float(a)) <= tau <= self.device_time(float(b))):
            raise ValueError(f"device time {tau} outside film range [{a}, {b}]")
        for _ in range(100):
            m = 0.5 * (a + b)
            if self.device_time(m) < tau:
                a = m
            else:
                b = m
            if b - a < 1e-10:
                break
        return 0.5 * (a + b)

    def constant_segment_containing(self, f0, f1):
        """The constant segment covering film interval [f0, f1], else None."""
        s = self.segment_at(f0)
        if s.is_constant and f1 <= s.f1:
            return s
        return None
