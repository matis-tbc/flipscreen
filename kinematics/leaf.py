"""Leaf kinematics: lean angle, bend, ink and content for every leaf.

Every leaf follows the same per-revolution profile, shifted by one pitch, so
the state of leaf i at device time t depends only on its travel angle

    alpha_i(t) = deg_per_s * t - pitch * i          (degrees, unwrapped)

Leaf i sits at mid-hold at the aperture when alpha_i = 0 mod 360, i.e. at
device frame n = t * rate with n = i mod leaf_count. The phase origin
(t mod period = 0) is mid-hold at the aperture, as in the design doc.

Per revolution (travel degrees): for each gate G in (aperture 0, wipe 90,
print 180): pinned hold over [G - h, G + h), snap over [G + h, G + h + s), then
the downstream pack (+lean). A re-cock rail between gates sweeps the leaf from
+lean back to -lean (the upstream pack), ready for the next catch.

Sign conventions: lean psi > 0 = tip forward (downstream). bow and whip are
normalized tip deflections, positive = tip lagging (toward -n, the leaf's back).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .device import SPEC, DeviceSpec

# bend_state codes
PACKED, HELD, SNAPPING, RELEASED, RECOCK = 0, 1, 2, 3, 4
BEND_STATES = ("packed", "held", "snapping", "released", "recock")
# ink_state codes
BLANK, WET, DRY, WIPING = 0, 1, 2, 3
INK_STATES = ("blank", "wet", "dry", "wiping")

RAIL_BLEND = 0.1     # trapezoid-velocity blend fraction at each rail end
RAIL_BOW = 0.3       # drag bow on a rail (normalized)
BOW_RAMP_MS = 2.0    # pin load builds / releases over this
WHIP_ONSET_MS = 1.0  # release force onset
RELEASE_PERIOD_MS = 26.0


def snap_curve(u):
    """Snap angle fraction: spring-released ease-in, f(0)=0, f(1)=1, f'(0)=0."""
    return 2.0 * u * u - u ** 3


def rail_progress(v):
    """Trapezoid-velocity 0->1 profile with bounded slope (neighbor non-crossing)."""
    b = RAIL_BLEND
    k = 1.0 / (2.0 * b * (1.0 - b))
    return np.where(
        v < b, k * v * v,
        np.where(v > 1.0 - b, 1.0 - k * (1.0 - v) ** 2, (v - b / 2.0) / (1.0 - b)))


@dataclass(frozen=True)
class Profile:
    """Vectorized leaf profile over travel angles (all arrays, same shape)."""

    alpha: np.ndarray       # travel angle mod 360
    lean: np.ndarray        # psi, deg
    bow: np.ndarray
    whip: np.ndarray
    bend_state: np.ndarray  # int codes
    station: np.ndarray     # object: gate/rail name or ""
    ink: np.ndarray         # int codes
    wetness: np.ndarray     # 1 wet .. 0 dry
    print_progress: np.ndarray  # 0..1 through the jet burst
    wipe_progress: np.ndarray   # 0..1 through the wiping snap


def _mod(x):
    return np.mod(x, 360.0)


def profile(alpha_deg, spec: DeviceSpec = SPEC) -> Profile:
    a = _mod(np.asarray(alpha_deg, dtype=float))
    L = spec.pack_lean_deg
    h = spec.hold_half_deg
    s = spec.snap_deg
    ms_per_deg = 1000.0 / float(spec.deg_per_s)

    lean = np.full(a.shape, np.nan)
    bow = np.zeros(a.shape)
    whip = np.zeros(a.shape)
    state = np.full(a.shape, PACKED, dtype=int)
    station = np.full(a.shape, "", dtype=object)

    # distance (deg) since the most recent snap end and rail end
    since_snap = np.full(a.shape, np.inf)
    since_rail = np.full(a.shape, np.inf)

    for name, G in spec.gate_alpha_deg:
        rel = _mod(a - (G - h))
        hold = rel < 2 * h
        snap = (rel >= 2 * h) & (rel < 2 * h + s)
        # pinned: world direction frozen at contact, so lean falls with alpha
        lean = np.where(hold, -L - rel, lean)
        bow = np.where(hold, np.minimum(1.0, rel * ms_per_deg / BOW_RAMP_MS), bow)
        state = np.where(hold, HELD, state)
        station = np.where(hold | snap, name, station)

        u = np.clip((rel - 2 * h) / s, 0.0, 1.0)
        start = -L - 2 * h
        lean = np.where(snap, start + (L - start) * snap_curve(u), lean)
        t_ms = (rel - 2 * h) * ms_per_deg
        bow = np.where(snap, np.maximum(0.0, 1.0 - t_ms / BOW_RAMP_MS), bow)
        whip = np.where(snap, (1.0 - 1.5 * u) * np.minimum(1.0, t_ms / WHIP_ONSET_MS), whip)
        state = np.where(snap, SNAPPING, state)
        since_snap = np.minimum(since_snap, np.where(rel >= 2 * h + s, rel - (2 * h + s), np.inf))

    for name, C, span in spec.rails:
        rel = _mod(a - (C - span / 2.0))
        on = rel < span
        v = np.clip(rel / span, 0.0, 1.0)
        lean = np.where(on, L - 2 * L * rail_progress(v), lean)
        bow = np.where(on, RAIL_BOW * np.sin(np.pi * v), bow)
        state = np.where(on, RECOCK, state)
        station = np.where(on, name, station)
        since_rail = np.minimum(since_rail, np.where(rel >= span, rel - span, np.inf))

    free = np.isnan(lean)
    after_snap = since_snap < since_rail
    lean = np.where(free, np.where(after_snap, L, -L), lean)
    rel_ms = since_snap * ms_per_deg
    released = free & after_snap & (rel_ms < spec.release_decay_ms)
    tt = np.where(released, rel_ms, 0.0)
    ring = -0.5 * (1.0 - tt / spec.release_decay_ms) ** 2 * np.cos(2 * np.pi * tt / RELEASE_PERIOD_MS)
    whip = np.where(released, ring, whip)
    state = np.where(released, RELEASED, state)

    ink, wet, pprog, wprog = _ink(a, spec)
    return Profile(a, lean, bow, whip, state, station, ink, wet, pprog, wprog)


def _ink(a, spec: DeviceSpec):
    h, s = spec.hold_half_deg, spec.snap_deg
    P, W = spec.gate_alpha("print"), spec.gate_alpha("wipe")
    jh = spec.ms_to_deg(spec.jet_ms / 2.0)
    jet0 = P - jh
    wet_end = P + h + s           # IR bar dries it during the snap away
    wipe0, wipe1 = W + h, W + h + s

    ink = np.full(a.shape, DRY, dtype=int)
    rp = _mod(a - jet0)
    wet = rp < (wet_end - jet0)
    ink = np.where(wet, WET, ink)
    rw = _mod(a - wipe0)
    wiping = rw < (wipe1 - wipe0)
    ink = np.where(wiping, WIPING, ink)
    blank = (rw >= (wipe1 - wipe0)) & (rw < _mod(jet0 - wipe0))
    ink = np.where(blank, BLANK, ink)

    release = P + h
    wetness = np.where(wet, np.where(a < release, 1.0, 1.0 - np.clip((a - release) / s, 0, 1)), 0.0)
    pprog = np.where(wet, np.clip(rp / (2 * jh), 0.0, 1.0), np.where(ink == BLANK, 0.0, 1.0))
    wprog = np.where(wiping, snap_curve(np.clip(rw / s, 0, 1)), np.where(ink == BLANK, 1.0, 0.0))
    return ink, wetness, pprog, wprog


# ---- per-leaf, per-time ---------------------------------------------------

def travel_alpha(t, leaf_id, spec: DeviceSpec = SPEC):
    """Unwrapped travel angle (deg). Exact Fraction if t is rational."""
    if isinstance(t, (int, Fraction)):
        return spec.deg_per_s * Fraction(t) - spec.pitch_deg * leaf_id
    return float(spec.deg_per_s) * np.asarray(t, dtype=float) - float(spec.pitch_deg) * np.asarray(leaf_id)


def last_print_frame(t, leaf_id, spec: DeviceSpec = SPEC):
    """Device frame index K of this leaf's most recent print pass (integer math).

    Leaf i is at print mid-hold at device frame K = i + P/pitch (mod N). It
    counts as printed once its jets start, jet_ms/2 before mid-hold.
    """
    N = spec.leaf_count
    Pp = round(spec.gate_alpha("print") / float(spec.pitch_deg))
    jh = Fraction(str(spec.jet_ms)) / 2 * spec.display_rate_hz / 1000
    if isinstance(t, (int, Fraction)):
        n = Fraction(t) * spec.display_rate_hz
        m = math.floor((n + jh - (leaf_id + Pp)) / N)
        return leaf_id + Pp + m * N
    n = np.asarray(t, dtype=float) * spec.display_rate_hz
    m = np.floor((n + float(jh) - (np.asarray(leaf_id) + Pp)) / N)
    return (np.asarray(leaf_id) + Pp + m * N).astype(int)


def content_frame(t, leaf_id, spec: DeviceSpec = SPEC):
    """Content frame shown on the leaf, or -1 when blank. Prints from before
    device time 0 clamp to content frame 0."""
    K = last_print_frame(t, leaf_id, spec)
    ink = profile(np.asarray(travel_alpha(t, leaf_id, spec), dtype=float), spec).ink
    out = np.where(ink == BLANK, -1, np.maximum(K, 0))
    return int(out) if np.ndim(out) == 0 else out


@dataclass(frozen=True)
class LeafState:
    leaf_id: int
    alpha: float          # travel angle mod 360
    lean_deg: float
    world_dir_deg: float  # unwrapped world direction of the leaf (root to tip)
    bend_state: str
    bow: float
    whip: float
    station: str
    content_frame: int
    ink_state: str
    wetness: float
    print_progress: float
    wipe_progress: float


def leaf_state(t, leaf_id: int, spec: DeviceSpec = SPEC) -> LeafState:
    A = travel_alpha(t, leaf_id, spec)
    p = profile(np.array([float(A)]), spec)
    return LeafState(
        leaf_id=leaf_id,
        alpha=float(p.alpha[0]),
        lean_deg=float(p.lean[0]),
        world_dir_deg=spec.aperture_world_deg + float(A) + float(p.lean[0]),
        bend_state=BEND_STATES[int(p.bend_state[0])],
        bow=float(p.bow[0]),
        whip=float(p.whip[0]),
        station=str(p.station[0]),
        content_frame=content_frame(t, leaf_id, spec),
        ink_state=INK_STATES[int(p.ink[0])],
        wetness=float(p.wetness[0]),
        print_progress=float(p.print_progress[0]),
        wipe_progress=float(p.wipe_progress[0]),
    )


def leaf_at_aperture(t, spec: DeviceSpec = SPEC):
    """Id of the leaf pinned at the aperture at device time t, or None."""
    n = Fraction(t) * spec.display_rate_hz if isinstance(t, (int, Fraction)) else t * spec.display_rate_hz
    k = round(n)
    i = k % spec.leaf_count
    st = leaf_state(t, i, spec)
    return i if (st.bend_state == "held" and st.station == "aperture") else None


# ---- 2D geometry (YZ cross-section) for clearance checks --------------------

def centerline_yz(alpha_unwrapped, prof: Profile, spec: DeviceSpec = SPEC, n_pts: int = 24):
    """Leaf centerlines in the YZ plane: array (..., n_pts, 2)."""
    phi = np.radians(spec.aperture_world_deg + np.asarray(alpha_unwrapped, dtype=float))
    D = phi + np.radians(prof.lean)
    root = np.stack([spec.hub_radius_m * np.cos(phi), spec.drum_center_z_m + spec.hub_radius_m * np.sin(phi)], -1)
    d = np.stack([np.cos(D), np.sin(D)], -1)
    n = np.stack([-np.sin(D), np.cos(D)], -1)
    s = np.linspace(0.0, spec.leaf_height_m, n_pts)
    x = s / spec.leaf_height_m
    back = prof.bow[..., None] * spec.bow_tip_m * x ** 2 + prof.whip[..., None] * spec.whip_tip_m * x ** 3
    return root[..., None, :] + s[:, None] * d[..., None, :] - back[..., None] * n[..., None, :]


# ---- content source mapping ------------------------------------------------

def source_frame(content_frame_idx: int, playlist):
    """Map a content frame to (clip_index, local_frame) over a playlist of
    {"path", "frames"} entries concatenated in order. Past the end it holds the
    last frame and reports overrun=True."""
    if content_frame_idx < 0:
        raise ValueError("blank leaves have no source frame")
    c = content_frame_idx
    for k, clip in enumerate(playlist):
        if c < clip["frames"]:
            return k, c, False
        c -= clip["frames"]
    last = len(playlist) - 1
    return last, playlist[last]["frames"] - 1, True


def playlist_length(playlist) -> int:
    return sum(c["frames"] for c in playlist)
