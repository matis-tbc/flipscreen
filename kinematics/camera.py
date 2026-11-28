"""Camera timing and projection: the single owner (eng review F2, F3, F10).

Everything about *when* a camera row sees the rig lives here: shutter S,
rolling duration d, camera_phase, phi_sync, per-row exposure windows, the
strobe flash list, per-row masks, and the screen-space STROBE border. Shot
building writes the result into a per-frame JSON sidecar; comp reads only that.

Timing model (F3, Cycles' rolling shutter): film frame f exposes film times
[f, f + a], a = shutter_deg / 360 (motion blur "Start on Frame"). Image line y
(0 = top row, read first; 1 = bottom) exposes the film-time fraction
[y(1-d), y(1-d) + d] of that interval. The rig is evaluated at

    tau(u) = device_time(u) + camera_phase(u) / 1000      (device seconds)

so a row's device window is [tau(f + a y (1-d)), tau(f + a (y (1-d) + d))).
The aperture strobe flashes at mid-hold, device times k / rate. Synced means
camera_phase = phi_sync: the flash sits at film time f + a/2, the center of
the window every row shares ((2d - 1) a of it).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .device import SPEC, DeviceSpec
from .timing import TimeCurve

SIDECAR_SCHEMA = 3
STROBE_SOURCE = re.compile(r"^strobe_\d\d$")
STATIC_SPAN_MS = 0.1  # a simple non-synced frame must be this close to an instant
BORDER_MARGIN = 0.10
SENSOR_WIDTH_MM = 36.0


def _interp(kind: str, x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    if kind == "linear":
        return x
    if kind == "smooth":
        return x * x * (3 - 2 * x)
    if kind == "quad_in":
        return x * x
    raise ValueError(f"unknown interp {kind!r}")


@dataclass
class Shot:
    id: str
    f0: int
    f1: int
    engine: str
    method: object
    phase_keys: list
    shutter_keys: list
    rolling_keys: list
    camera_keys: list
    name: str = ""

    def method_at(self, f: int) -> str:
        if isinstance(self.method, str):
            return self.method
        for m, (a, b) in self.method.items():
            if a <= f < b:
                return m
        raise ValueError(f"{self.id}: no method covers frame {f}")


class CameraTiming:
    def __init__(self, cfg: dict, curve: TimeCurve | None = None, spec: DeviceSpec = SPEC):
        self.cfg = cfg
        self.spec = spec
        self.curve = curve or TimeCurve.from_config(cfg)
        self.fps = int(cfg.get("fps", 30))
        self.width, self.height = cfg.get("resolution", [1920, 1080])
        self.P = float(spec.period_s)
        self.shots = []
        for s in cfg["shots"]:
            self.shots.append(Shot(
                id=s["id"], f0=s["frames"][0], f1=s["frames"][1], engine=s.get("engine", "CYCLES"),
                method=s.get("method", "simple"), phase_keys=s["phase"], shutter_keys=s["shutter"],
                rolling_keys=s["rolling"], camera_keys=s["camera"], name=s.get("name", "")))
        self.shots.sort(key=lambda x: x.f0)
        for a, b in zip(self.shots, self.shots[1:]):
            if a.f1 != b.f0:
                raise ValueError(f"shots {a.id}/{b.id} leave a gap or overlap")
        self._resolved = {sh.id: self._resolve_phase_keys(sh) for sh in self.shots}

    # ---- shots -------------------------------------------------------------
    @property
    def n_frames(self) -> int:
        return self.shots[-1].f1

    def shot_for(self, f: int) -> Shot:
        for sh in self.shots:
            if sh.f0 <= f < sh.f1:
                return sh
        raise ValueError(f"frame {f} is outside every shot")

    def method(self, f: int) -> str:
        return self.shot_for(f).method_at(f)

    # ---- keyed curves --------------------------------------------------------
    @staticmethod
    def _eval_keys(keys, u: float, value_of=float) -> float:
        ks = [(k[0], value_of(k), k[2] if len(k) > 2 else "linear") for k in keys]
        if u <= ks[0][0]:
            return ks[0][1]
        for (fa, va, _), (fb, vb, ib) in zip(ks, ks[1:]):
            if u <= fb:
                return va + (vb - va) * _interp(ib, (u - fa) / (fb - fa))
        return ks[-1][1]

    def shutter_deg(self, f: int, u: float | None = None) -> float:
        return float(self._eval_keys(self.shot_for(f).shutter_keys, f if u is None else u, lambda k: float(k[1])))

    def rolling(self, f: int, u: float | None = None) -> float:
        return float(self._eval_keys(self.shot_for(f).rolling_keys, f if u is None else u, lambda k: float(k[1])))

    def phi_sync_ms(self, f: float, shutter_deg: float | None = None) -> float:
        """Phase (ms) that puts a flash at the window center f + a/2, in [-P/2, P/2)."""
        a = (self.shutter_deg(int(f)) if shutter_deg is None else shutter_deg) / 360.0
        dt = self.curve.device_time(float(f) + a / 2.0)
        k = math.floor(dt / self.P + 0.5)
        return (k * self.P - dt) * 1000.0

    def _resolve_one(self, sh: Shot, key) -> float:
        f, v = key[0], key[1]
        if isinstance(v, (int, float)):
            return float(v)
        v = str(v)
        if v == "sync":
            return self.phi_sync_ms(f, self.shutter_deg(sh.f0, f))
        if v.startswith("sync+") or v.startswith("sync-"):
            return self.phi_sync_ms(f, self.shutter_deg(sh.f0, f)) + float(v[4:])
        if v.startswith("align:"):
            _, F, off = v.split(":")
            dt = float(self.curve.device_time(int(F)))
            target = dt - float(off) / 1000.0
            k = math.floor(target / self.P + 0.5)
            return (k * self.P - target) * 1000.0
        raise ValueError(f"{sh.id}: bad phase value {v!r}")

    def _resolve_phase_keys(self, sh: Shot) -> list:
        out = []
        for key in sh.phase_keys:
            val = self._resolve_one(sh, key)
            plain = isinstance(key[1], str) and (key[1] == "sync" or key[1].startswith("align:"))
            if out and plain:  # wrap to the nearest equivalent of the previous key
                prev = out[-1][1]
                Pm = self.P * 1000.0
                val += Pm * round((prev - val) / Pm)
            out.append([key[0], val] + list(key[2:]))
        return out

    def phase_ms(self, f: int, u: float | None = None) -> float:
        sh = self.shot_for(f)
        return float(self._eval_keys(self._resolved[sh.id], f if u is None else u, lambda k: float(k[1])))

    # ---- exposure ------------------------------------------------------------
    def tau(self, f: int, u):
        """Device time the rig shows at film time u, for the camera of frame f."""
        u = np.asarray(u, dtype=float)
        ph = np.vectorize(lambda x: self.phase_ms(f, float(x)))(u) if u.ndim else self.phase_ms(f, float(u))
        return self.curve.device_time(u if u.ndim else float(u)) + np.asarray(ph) / 1000.0

    def rows_y(self, H: int | None = None) -> np.ndarray:
        H = H or self.height
        return (np.arange(H) + 0.5) / H

    def row_film_windows(self, f: int, H: int | None = None):
        a = self.shutter_deg(f) / 360.0
        d = self.rolling(f)
        y = self.rows_y(H)
        lo = f + a * y * (1.0 - d)
        return lo, lo + a * d

    def row_windows(self, f: int, H: int | None = None):
        """Per-row device-time exposure windows [lo, hi), top row first."""
        lo_u, hi_u = self.row_film_windows(f, H)
        return self._tau_vec(f, lo_u), self._tau_vec(f, hi_u)

    def _tau_vec(self, f: int, u: np.ndarray) -> np.ndarray:
        # phase varies slowly: sample it at a few points and interpolate
        uu = np.linspace(u.min(), u.max(), 9) if u.size > 9 else u
        ph = np.array([self.phase_ms(f, float(x)) for x in uu])
        return self.curve.device_time(u) + np.interp(u, uu, ph) / 1000.0

    def frame_window(self, f: int):
        a = self.shutter_deg(f) / 360.0
        return float(self.tau(f, float(f))), float(self.tau(f, float(f) + a))

    def flashes(self, f: int, H: int | None = None) -> list:
        """Flashes seen by frame f. Composite frames treat each flash as an impulse
        (row mask 1 where lo <= t_k < hi). Simple frames weight rows by the
        overlap of the row window with the 0.5 ms flash, normalized so a fully
        caught flash (or a window fully inside one) weighs 1."""
        H = H or self.height
        lo, hi = self.row_windows(f, H)
        half = self.spec.strobe_flash_ms / 2000.0
        simple = self.method(f) == "simple"
        pad = half if simple else 0.0
        k0 = math.floor((lo.min() - pad) / self.P) - 1
        k1 = math.ceil((hi.max() + pad) / self.P) + 1
        out = []
        for k in range(k0, k1 + 1):
            t = k * self.P
            if simple:
                ov = np.clip(np.minimum(hi, t + half) - np.maximum(lo, t - half), 0.0, None)
                w = ov / np.minimum(2 * half, hi - lo)
                w = np.where(w > 1e-6, np.minimum(w, 1.0), 0.0)
                w = np.where(w > 1.0 - 1e-6, 1.0, w)  # a fully caught flash weighs exactly 1
            else:
                w = ((lo <= t) & (t < hi)).astype(float)
            if w.any():
                out.append({"k": k, "t": t, "weights": w})
        return out

    @staticmethod
    def runs(w: np.ndarray) -> list:
        """Compress per-row weights into [r0, r1, weight] runs of equal weight."""
        out = []
        r = 0
        n = len(w)
        while r < n:
            if w[r] == 0:
                r += 1
                continue
            r1 = r + 1
            while r1 < n and abs(w[r1] - w[r]) < 1e-9:
                r1 += 1
            out.append([r, r1, round(float(w[r]), 6)])
            r = r1
        return out

    @staticmethod
    def expand_runs(runs: list, H: int) -> np.ndarray:
        w = np.zeros(H)
        for r0, r1, v in runs:
            w[r0:r1] = v
        return w

    def is_synced(self, f: int) -> bool:
        """camera_phase equals phi_sync (or a whole period off it)."""
        dp = (self.phase_ms(f) - self.phi_sync_ms(f)) / (self.P * 1000)
        return abs(dp - round(dp)) < 1e-6

    def flash_film_time(self, f: int, t: float) -> float:
        """Film time within frame f's shutter at which the rig shows device time t.

        Solves tau(f, u) = t with the camera phase evaluated at u (the same phase
        the row masks use), so an animated phase cannot shift the instant. A flash
        outside the shutter is an error, never clamped."""
        a = self.shutter_deg(f) / 360.0
        g = lambda u: self.curve.device_time(u) + self.phase_ms(f, u) / 1000.0  # noqa: E731
        lo, hi = float(f), float(f) + a
        glo, ghi = g(lo), g(hi)
        if not (glo - 1e-9 <= t <= ghi + 1e-9):
            raise ValueError(f"frame {f}: device time {t} outside its shutter [{glo}, {ghi}]")
        for _ in range(80):
            m = 0.5 * (lo + hi)
            if g(m) < t:
                lo = m
            else:
                hi = m
        return 0.5 * (lo + hi)

    def simple_is_valid(self, f: int) -> tuple:
        """A simple frame is one render: synced (every row holds the flash at its
        center), or so short in device time the rig is effectively an instant."""
        lo, hi = self.frame_window(f)
        fl = self.flashes(f)
        if self.is_synced(f):
            ok = len(fl) == 1 and bool((fl[0]["weights"] == 1.0).all())
            return ok, "synced"
        span_ms = (hi - lo) * 1000.0
        ok = span_ms <= STATIC_SPAN_MS and len(fl) <= 1
        return ok, f"static span {span_ms:.4f} ms"

    # ---- camera pose and projection ---------------------------------------
    def camera_pose(self, f: float):
        """(position, target, lens_mm) at film time f, from the shot's keys."""
        sh = self.shot_for(int(f))
        ks = sh.camera_keys
        if f <= ks[0]["frame"] or len(ks) == 1:
            k = ks[0]
            return np.array(k["pos"], float), np.array(k["target"], float), float(k["lens"])
        for ka, kb in zip(ks, ks[1:]):
            if f <= kb["frame"]:
                x = _interp(kb.get("interp", "linear"), (f - ka["frame"]) / (kb["frame"] - ka["frame"]))
                lerp = lambda p, q: np.array(p, float) + (np.array(q, float) - np.array(p, float)) * x
                return lerp(ka["pos"], kb["pos"]), lerp(ka["target"], kb["target"]), \
                    float(ka["lens"] + (kb["lens"] - ka["lens"]) * x)
        k = ks[-1]
        return np.array(k["pos"], float), np.array(k["target"], float), float(k["lens"])

    @staticmethod
    def look_at(pos, target):
        """World-from-camera rotation (columns: right, up, back), camera looks down -Z."""
        fwd = np.asarray(target, float) - np.asarray(pos, float)
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        if np.linalg.norm(right) < 1e-9:
            right = np.array([1.0, 0.0, 0.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        return np.stack([right, up, -fwd], axis=1)

    def project(self, f: float, pts) -> tuple:
        """Project world points: (u, v) in Blender border space (0..1, v up) and depth."""
        pos, target, lens = self.camera_pose(f)
        R = self.look_at(pos, target)
        pc = (np.asarray(pts, float) - pos) @ R
        depth = -pc[:, 2]
        k = lens / SENSOR_WIDTH_MM
        aspect = self.width / self.height
        with np.errstate(divide="ignore", invalid="ignore"):
            u = 0.5 + k * pc[:, 0] / depth
            v = 0.5 + k * aspect * pc[:, 1] / depth
        return u, v, depth

    def strobe_border(self, f: float, near: float = 0.05):
        """Screen-space border (min_x, max_x, min_y, max_y; Blender, y up) of the
        strobe-lit volume plus a 10% margin each side, or None if it is off screen.
        The box is clipped to the near plane (convex hull of the corners in front
        plus the edge crossings), so partly-behind volumes project correctly."""
        (x0, y0, z0), (x1, y1, z1) = self.spec.strobe_lit_box()
        pos, target, lens = self.camera_pose(f)
        if x0 <= pos[0] <= x1 and y0 <= pos[1] <= y1 and z0 <= pos[2] <= z1:
            return [0.0, 1.0, 0.0, 1.0]
        corners = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
        R = self.look_at(pos, target)
        pc = (corners - pos) @ R
        depth = -pc[:, 2]
        pts = [pc[i] for i in range(8) if depth[i] >= near]
        for i in range(8):
            for j in range(i + 1, 8):
                if np.count_nonzero(corners[i] != corners[j]) != 1:
                    continue
                di, dj = depth[i], depth[j]
                if (di - near) * (dj - near) < 0:
                    t = (near - di) / (dj - di)
                    pts.append(pc[i] + t * (pc[j] - pc[i]))
        if not pts:
            return None
        pts = np.array(pts)
        k = lens / SENSOR_WIDTH_MM
        d = -pts[:, 2]
        u = 0.5 + k * pts[:, 0] / d
        v = 0.5 + k * (self.width / self.height) * pts[:, 1] / d
        mx, Mx, my, My = u.min(), u.max(), v.min(), v.max()
        if Mx < 0 or mx > 1 or My < 0 or my > 1:
            return None
        dx, dy = (Mx - mx) * BORDER_MARGIN, (My - my) * BORDER_MARGIN
        b = [max(0.0, mx - dx), min(1.0, Mx + dx), max(0.0, my - dy), min(1.0, My + dy)]
        return [round(float(x), 6) for x in b]

    def border_rows(self, border, H: int | None = None) -> tuple:
        """Image rows [r0, r1) (top first) covered by a Blender border."""
        H = H or self.height
        return int(math.floor((1.0 - border[3]) * H)), int(math.ceil((1.0 - border[2]) * H))

    # ---- sidecar ------------------------------------------------------------
    def sidecar(self, f: int) -> dict:
        sh = self.shot_for(f)
        method = sh.method_at(f)
        dt = self.curve.device_time(f)
        lo, hi = self.frame_window(f)
        strobes = []
        for fl in self.flashes(f):
            entry = {"k": fl["k"], "t": fl["t"], "runs": self.runs(fl["weights"])}
            if method == "composite":
                u_k = self.flash_film_time(f, fl["t"])
                entry.update({"source": f"strobe_{len(strobes):02d}", "film_time": u_k,
                              "border": self.strobe_border(u_k)})
            else:
                entry.update({"source": "inline", "film_time": None, "border": None})
            strobes.append(entry)
        if method == "composite":
            strobes = [s for s in strobes if s["border"] is not None]
        # Synced single-render frames are rendered as one instant at the flash
        # (motion blur off): a synced camera sees a frozen machine. Stated
        # idealization (design doc R2-11), chosen in review D2.
        instant = None
        if method == "simple" and self.is_synced(f) and len(strobes) == 1:
            instant = self.flash_film_time(f, strobes[0]["t"])
        # A shutter holding a whole snap needs 17 motion samples (steps 4), else 9.
        steps = 4 if (hi - lo) * 1000.0 >= self.spec.snap_ms else 3
        return {
            "schema": SIDECAR_SCHEMA,
            "shot": sh.id,
            "frame": f,
            "engine": sh.engine,
            "method": method,
            "resolution": [self.width, self.height],
            "device_time": str(dt) if isinstance(dt, Fraction) else repr(dt),
            "time_scale": float(self.curve.time_scale(f)),
            "phase_ms": self.phase_ms(f),
            "shutter_deg": self.shutter_deg(f),
            "rolling": self.rolling(f),
            "exposure_device": [lo, hi],
            "instant_film_time": instant,
            "motion_steps": steps,
            "strobes": strobes,
        }


REQUIRED_KEYS = {"schema", "shot", "frame", "engine", "method", "resolution", "shutter_deg",
                 "rolling", "phase_ms", "strobes"}


class SidecarError(ValueError):
    pass


def dump_sidecar(sc: dict) -> str:
    return json.dumps(sc, indent=1, sort_keys=True)


def load_sidecar(text: str, frame: int | None = None) -> dict:
    """Parse and validate a sidecar; raise SidecarError on anything off."""
    try:
        sc = json.loads(text)
    except (json.JSONDecodeError, TypeError) as e:
        raise SidecarError(f"corrupt sidecar: {e}") from e
    if not isinstance(sc, dict):
        raise SidecarError("sidecar is not an object")
    missing = REQUIRED_KEYS - set(sc)
    if missing:
        raise SidecarError(f"sidecar missing {sorted(missing)}")
    if sc["schema"] != SIDECAR_SCHEMA:
        raise SidecarError(f"sidecar schema {sc['schema']} != {SIDECAR_SCHEMA}")
    if frame is not None and sc["frame"] != frame:
        raise SidecarError(f"sidecar is for frame {sc['frame']}, not {frame}")
    if sc["method"] not in ("simple", "composite"):
        raise SidecarError(f"bad method {sc['method']!r}")
    res = sc["resolution"]
    if not (isinstance(res, list) and len(res) == 2 and all(isinstance(x, int) and x > 0 for x in res)):
        raise SidecarError(f"bad resolution {res!r}")
    H = res[1]
    if not isinstance(sc["strobes"], list):
        raise SidecarError("strobes is not a list")
    for s in sc["strobes"]:
        try:
            for r0, r1, w in s["runs"]:
                if not (0 <= r0 < r1 <= H) or not (0 < w <= 1):
                    raise SidecarError(f"bad strobe run {[r0, r1, w]}")
            src = s["source"]
            if sc["method"] == "composite":
                if not STROBE_SOURCE.match(str(src)):
                    raise SidecarError(f"bad strobe source {src!r}")
                b = s["border"]
                if not (len(b) == 4 and all(0.0 <= x <= 1.0 for x in b) and b[0] < b[1] and b[2] < b[3]):
                    raise SidecarError(f"bad strobe border {b!r}")
                float(s["film_time"])
            elif src != "inline":
                raise SidecarError(f"simple frame with strobe source {src!r}")
        except (KeyError, TypeError, ValueError) as e:
            raise SidecarError(f"malformed strobe entry: {e}") from e
    inst = sc.get("instant_film_time")
    if inst is not None and not (sc["frame"] <= inst <= sc["frame"] + 1):
        raise SidecarError(f"instant {inst} outside frame {sc['frame']}")
    return sc
