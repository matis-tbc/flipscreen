from fractions import Fraction

import numpy as np
import pytest

from kinematics import leaf as L
from kinematics.device import SPEC
from kinematics.leaf import (BLANK, DRY, HELD, PACKED, WET, content_frame, leaf_at_aperture,
                             leaf_state, playlist_length, profile, source_frame)


def _one_rev_alpha(step_ms=1.0):
    n = int(round(1000.0 / float(SPEC.rev_per_s) / step_ms))
    return np.arange(n) * SPEC.ms_to_deg(step_ms)


# ---- segment distance helpers ----------------------------------------------

def _pt_seg(p, a, b):
    ab = b - a
    t = np.clip(np.sum((p - a) * ab, -1) / np.maximum(np.sum(ab * ab, -1), 1e-18), 0, 1)
    return np.linalg.norm(a + t[..., None] * ab - p, axis=-1)


def _cross(o, a, b):
    return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])


def seg_seg_dist(a0, a1, b0, b1):
    d = np.minimum.reduce([_pt_seg(a0, b0, b1), _pt_seg(a1, b0, b1), _pt_seg(b0, a0, a1), _pt_seg(b1, a0, a1)])
    d1, d2 = _cross(b0, b1, a0), _cross(b0, b1, a1)
    d3, d4 = _cross(a0, a1, b0), _cross(a0, a1, b1)
    hit = (d1 * d2 < 0) & (d3 * d4 < 0)
    return np.where(hit, 0.0, d)


def polyline_min_dist(P, Q):
    """P: (n, k, 2), Q: (n, m, 2) or (m, 2). Min distance per sample n."""
    a0, a1 = P[:, :-1, None, :], P[:, 1:, None, :]
    if Q.ndim == 2:
        Q = np.broadcast_to(Q, (P.shape[0],) + Q.shape)
    b0, b1 = Q[:, None, :-1, :], Q[:, None, 1:, :]
    return seg_seg_dist(a0, a1, b0, b1).reshape(P.shape[0], -1).min(-1)


# ---- tests -----------------------------------------------------------------

def test_lag_aperture_shows_print_from_two_seconds_earlier(curve):
    # every mid-hold over the film's device span
    n0 = int(curve.device_time(0) * 30)
    n1 = int(curve.device_time(2250) * 30)
    for n in range(n0, n1 + 1):
        t = Fraction(n, 30)
        i = leaf_at_aperture(t)
        assert i == n % SPEC.leaf_count
        c = content_frame(t, i)
        assert c == (t - 2) * 30  # floor((t - 2.0) * 30), exact
        assert c >= 15


def test_content_frame_vectorized_matches_scalar():
    t = np.linspace(2.5, 52.3, 500)
    ids = np.arange(500) % 120
    vec = content_frame(t, ids)
    for k in range(0, 500, 37):
        assert vec[k] == content_frame(float(t[k]), int(ids[k]))


def test_prints_before_time_zero_clamp_to_frame_zero():
    # at t = 0.1 s, leaves past the print gate were printed at negative device time
    cs = [content_frame(Fraction(1, 10), i) for i in range(120)]
    assert min(c for c in cs if c >= 0) == 0


def test_gates_in_order_and_recocked_before_each():
    a = np.arange(0, 360, 0.005)
    p = profile(a)
    held = [(round(x, 1), s) for x, s, st in zip(a, p.station, p.bend_state) if st == HELD]
    order = []
    for _, s in held:
        if not order or order[-1] != s:
            order.append(s)
    assert order == ["aperture", "wipe", "print", "aperture"]
    # just before each catch: upstream pack lean, reached by a rail
    for G in (0.0, 90.0, 180.0):
        pre = profile(np.array([G - SPEC.hold_half_deg - 0.01]))
        assert pre.lean[0] == -SPEC.pack_lean_deg and pre.bend_state[0] == PACKED
    # exactly one recock between consecutive gates
    rails = [s for s in dict.fromkeys(s for s in p.station if s.startswith("rail"))]
    assert rails == ["rail45", "rail135", "rail270"]


def test_ink_states():
    a = np.arange(0, 360, 0.005)
    p = profile(a)
    ap = (p.station == "aperture") & (p.bend_state == HELD)
    assert (p.ink[ap] == DRY).all()
    wet_a = a[p.ink == WET]
    jh = SPEC.ms_to_deg(SPEC.jet_ms / 2)
    assert wet_a.min() >= 180 - jh - 0.01 and wet_a.max() <= 180 + SPEC.hold_half_deg + SPEC.snap_deg
    blank_a = a[p.ink == BLANK]
    assert blank_a.min() > 90 and blank_a.max() < 180
    # wet only inside the print gate window
    assert set(p.station[p.ink == WET]) == {"print"}


def test_bend_bounded_and_zero_when_packed():
    p = profile(_one_rev_alpha(0.1))
    assert np.abs(p.bow).max() <= 1.0
    assert np.abs(p.whip).max() <= 1.0
    packed = p.bend_state == PACKED
    assert (p.bow[packed] == 0).all() and (p.whip[packed] == 0).all()


def test_neighbors_never_cross():
    """Leaf i and leaf i+1 (pitch behind), cyclic, at 1 ms over one revolution."""
    a = _one_rev_alpha(1.0)
    pitch = float(SPEC.pitch_deg)
    pa, pb = profile(a), profile(a - pitch)
    A = L.centerline_yz(a, pa, n_pts=16)
    B = L.centerline_yz(a - pitch, pb, n_pts=16)
    d = polyline_min_dist(A, B)
    worst = int(np.argmin(d))
    assert d.min() >= SPEC.leaf_thickness_m + 0.001, (
        f"min gap {d.min()*1000:.2f} mm at alpha {a[worst]:.2f}")


def test_no_leaf_enters_fixture_clearance():
    a = _one_rev_alpha(1.0)
    p = profile(a)
    C = L.centerline_yz(a, p, n_pts=16)
    wipe_snap = (p.station == "wipe") & (p.bend_state == L.SNAPPING)
    touched_blade = False
    for fx in SPEC.fixtures():
        lo, hi = fx.x_extent
        if hi < -SPEC.leaf_width_m / 2 or lo > SPEC.leaf_width_m / 2:
            continue
        clear = SPEC.leaf_thickness_m / 2 + fx.half_thickness + 0.005
        for seg in fx.segments:
            Q = np.array(seg, dtype=float)
            d = polyline_min_dist(C, Q)
            bad = d < clear
            if fx.contact == "wipe_snap":
                touched_blade |= bool((bad & wipe_snap).any())
                bad &= ~wipe_snap
            assert not bad.any(), f"{fx.name}: {d.min()*1000:.1f} mm at alpha {a[np.argmax(bad)]:.2f}"
    # the tip crosses the blade in well under 1 ms: check contact densely
    h, sn = SPEC.hold_half_deg, SPEC.snap_deg
    af = np.linspace(90 + h, 90 + h + sn, 2000)
    pf = profile(af)
    blade = next(f for f in SPEC.fixtures() if f.name == "wipe_blade")
    d = polyline_min_dist(L.centerline_yz(af, pf, n_pts=64), np.array(blade.segments[0]))
    assert touched_blade or d.min() < blade.half_thickness + SPEC.leaf_thickness_m / 2, (
        f"the wipe snap must drag the leaf across the blade (closest {d.min()*1000:.1f} mm)")


def test_leaf_state_fields():
    st = leaf_state(Fraction(5, 2), 75)
    assert st.bend_state == "held" and st.station == "aperture"
    assert st.ink_state == "dry" and st.content_frame == 15
    assert abs(st.world_dir_deg % 360 - (90 - SPEC.hold_half_deg)) < 1e-6


def test_source_frame_playlist():
    pl = [{"path": "a", "frames": 10}, {"path": "b", "frames": 5}]
    assert source_frame(0, pl) == (0, 0, False)
    assert source_frame(12, pl) == (1, 2, False)
    assert source_frame(15, pl) == (1, 4, True)
    assert playlist_length(pl) == 15
    with pytest.raises(ValueError):
        source_frame(-1, pl)


def test_content_span_stays_inside_source(curve, film_cfg):
    """Max content_frame over the whole film (any leaf, incl. the print gate)
    stays below the source length, with camera phase offsets of up to a period."""
    t_end = float(curve.device_time(2250)) + 1 / 30
    K = content_frame(np.array([t_end] * 120), np.arange(120))
    assert K.max() < playlist_length(film_cfg["content"]["playlist"])
