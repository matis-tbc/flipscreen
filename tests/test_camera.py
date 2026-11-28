import json

import numpy as np
import pytest

from kinematics.camera import CameraTiming, SidecarError, dump_sidecar, load_sidecar
from kinematics.device import SPEC
from kinematics.leaf import leaf_at_aperture

H = 1080


@pytest.fixture(scope="module")
def cam(film_cfg, curve):
    return CameraTiming(film_cfg, curve)


def _frames(cam, pred, step=1):
    return [f for f in range(0, cam.n_frames, step) if pred(f)]


def test_row_windows_follow_cycles_formula(cam):
    f = 300
    S = cam.shutter_deg(f) / 360.0
    d = cam.rolling(f)
    lo_u, hi_u = cam.row_film_windows(f, H)
    y = (np.arange(H) + 0.5) / H
    assert np.allclose(lo_u, f + y * (1 - d) * S)
    assert np.allclose(hi_u - lo_u, d * S)
    # readout (1-d)S: first row starts at f, last row starts (1-d)S later
    assert lo_u[0] == pytest.approx(f + 0.5 / H * (1 - d) * S)
    # shared window of all rows is (2d - 1) S long: 5.0 ms at 180 deg, d 0.65
    shared = hi_u.min() - lo_u.max()
    assert shared / 30 * 1000 == pytest.approx(5.0, abs=0.02)


def test_synced_constant_speed_frames_hold_one_flash_per_row(cam, curve):
    """Shots 1, 2, 7 and shot 6 after the re-lock: every row window holds exactly
    one mid-hold flash, and exactly one leaf is pinned at the aperture then."""
    frames = [f for f in range(cam.n_frames)
              if cam.is_synced(f) and float(curve.time_scale(f)) == 1.0
              and cam.shutter_deg(f) == 180.0 and cam.rolling(f) == 0.65]
    assert set(range(0, 540)) <= set(frames)
    assert set(range(1834, 2250)) <= set(frames)
    for f in frames:
        lo, hi = cam.row_windows(f, H)
        k = np.round(lo * 30)
        t = k / 30
        # every row contains one flash, and only one (window << period)
        inside = (lo <= t + 1e-12) & (t < hi)
        if not inside.all():
            t2 = (np.floor(lo * 30) + 1) / 30
            inside = inside | ((lo <= t2) & (t2 < hi))
        assert inside.all(), f"frame {f}"
        assert (hi - lo).max() < float(SPEC.period_s)
        fl = cam.flashes(f, H)
        assert len(fl) == 1 and (fl[0]["weights"] == 1).all(), f"frame {f}"
        assert leaf_at_aperture(fl[0]["t"]) is not None


def test_phi_sync_is_constant_within_constant_segments(cam):
    assert len({round(cam.phi_sync_ms(f), 9) for f in range(0, 540)}) == 1
    assert len({round(cam.phi_sync_ms(f), 9) for f in range(1860, 2250)}) == 1
    # 180 deg shutter: flash at window center = 8.33 ms after shutter open
    assert cam.phi_sync_ms(0) == pytest.approx(-1000 / 120, abs=1e-9)


def test_relock_lands_after_ramp(cam):
    # shot 6 ramp leaves an arbitrary period phase; phi_sync re-aligns it
    assert cam.is_synced(1834) and cam.is_synced(2249)
    assert not cam.is_synced(1700)


def test_flash_masks_match_brute_force(cam):
    composite = _frames(cam, lambda f: cam.method(f) == "composite")
    assert len(composite) == 240 + 45 + 394
    for f in composite[::7] + [composite[-1]]:
        lo, hi = cam.row_windows(f, H)
        fl = cam.flashes(f, H)
        brute = {}
        k0, k1 = int(np.floor(lo.min() * 30)) - 2, int(np.ceil(hi.max() * 30)) + 2
        for k in range(k0, k1 + 1):
            t = k / 30
            m = (lo <= t) & (t < hi)
            if m.any():
                brute[k] = m.astype(float)
        assert sorted(brute) == [x["k"] for x in fl], f"frame {f}"
        for x in fl:
            assert np.array_equal(x["weights"], brute[x["k"]])


def test_360_frames_have_exactly_one_flash_per_row(cam):
    frames = [f for f in range(1680, 1831) if cam.shutter_deg(f) == 360.0]
    assert len(frames) == 151  # through 61 s (frame 1830): no frame of the 360 deg run goes dark
    for f in frames:
        total = sum(x["weights"] for x in cam.flashes(f, H))
        assert (total == 1).all(), f"frame {f}"


def test_drift_produces_a_band(cam):
    # shot 3: starts clean, later frames have rows that miss every flash
    def lit(f):
        return sum((x["weights"] for x in cam.flashes(f, H)), np.zeros(H)) > 0
    assert lit(540).all()
    dark = [f for f in range(600, 780) if not lit(f).all()]
    assert len(dark) > 100
    # the band moves: the lit-row pattern changes over the shot
    pats = {tuple(np.flatnonzero(np.diff(lit(f).astype(int)))) for f in range(600, 780, 5)}
    assert len(pats) > 10


def test_lightning_beat_lands_at_32s(cam, curve):
    """First slow-mo flash after the shot 4 ramp is centered at 32 s +- 2 frames."""
    first = None
    for f in range(825, 1140):
        if cam.flashes(f, H):
            first = f
            break
    assert first is not None
    hits = [f for f in range(825, 1140) if cam.flashes(f, H)]
    center = (hits[0] + max(h for h in hits if h - hits[0] < 20)) / 2
    assert abs(center - 960) <= 2, f"flash centered at {center}"


def test_simple_frames_are_valid(cam):
    bad = []
    for f in range(cam.n_frames):
        if cam.method(f) == "simple":
            ok, why = cam.simple_is_valid(f)
            if not ok:
                bad.append((f, why))
    assert not bad, bad[:5]


def test_shot5_shows_the_print_cycle(cam, curve):
    from kinematics.leaf import leaf_state
    # leaf at the print gate during shot 5: jets fire, then it releases
    seen = set()
    for f in range(1140, 1440, 5):
        t = float(cam.tau(f, float(f)))
        n = round(t * 30)
        i = (n - 60) % 120
        st = leaf_state(t, i)
        seen.add((st.bend_state, st.ink_state))
    assert ("held", "blank") in seen and ("held", "wet") in seen and ("snapping", "wet") in seen


def test_strobe_border(cam):
    # shot 2: screen is in view, border is a proper sub-rectangle
    b = cam.strobe_border(400)
    assert b is not None and 0 <= b[0] < b[1] <= 1 and 0 <= b[2] < b[3] <= 1
    assert (b[1] - b[0]) * (b[3] - b[2]) < 1.0
    # the screen center projects inside it
    u, v, _ = cam.project(400, np.array([SPEC.screen_center()]))
    assert b[0] < u[0] < b[1] and b[2] < v[0] < b[3]
    # shot 5 macro looks at the print gate: no strobe volume on screen
    assert cam.strobe_border(1200) is None
    r0, r1 = cam.border_rows(b, H)
    assert 0 <= r0 < r1 <= H


def test_sidecar_round_trip(cam):
    for f in (100, 600, 800, 1700, 1831):
        sc = cam.sidecar(f)
        back = load_sidecar(dump_sidecar(sc), frame=f)
        assert back == json.loads(json.dumps(sc))
        if back["method"] == "composite":
            for s in back["strobes"]:
                assert s["source"].startswith("strobe_") and s["border"] is not None
                assert f <= s["film_time"] <= f + 1


def test_sidecar_rejects_bad_input(cam):
    good = dump_sidecar(cam.sidecar(600))
    with pytest.raises(SidecarError):
        load_sidecar("{not json")
    with pytest.raises(SidecarError):
        load_sidecar(good, frame=601)
    sc = json.loads(good)
    del sc["strobes"]
    with pytest.raises(SidecarError):
        load_sidecar(json.dumps(sc))
    sc = json.loads(good)
    sc["strobes"][0]["runs"] = [[0, 5000, 1.0]]
    with pytest.raises(SidecarError):
        load_sidecar(json.dumps(sc))


# ---- review fixes (2026-11-27) -------------------------------------------------

def test_strobe_instants_land_exactly_on_their_flash(cam):
    """Each instant's film time shows the rig at exactly the flash device time,
    with the camera phase evaluated where it is, not at frame start."""
    frames = [f for f in range(cam.n_frames) if cam.method(f) == "composite"][::5] + [1831, 1832]
    for f in frames:
        for s in cam.sidecar(f)["strobes"]:
            assert f <= s["film_time"] <= f + 1
            assert abs(float(cam.tau(f, s["film_time"])) - s["t"]) < 1e-7, (f, s["k"])


def test_flash_film_time_refuses_flashes_outside_the_shutter(cam):
    lo, hi = cam.frame_window(600)
    with pytest.raises(ValueError):
        cam.flash_film_time(600, hi + 0.01)


def test_synced_simple_frames_render_as_a_single_instant(cam):
    for f in list(range(0, 540, 7)) + list(range(1834, 2250, 7)):
        sc = cam.sidecar(f)
        u = sc["instant_film_time"]
        assert u is not None and f <= u <= f + 1
        assert abs(float(cam.tau(f, u)) - sc["strobes"][0]["t"]) < 1e-7
    # slow-mo simple frames keep the motion-blur path
    assert cam.sidecar(1000)["instant_film_time"] is None


def test_motion_steps_follow_the_shutter(cam):
    # a 360 deg full-speed frame holds a whole 18 ms snap: 17 samples (steps 4)
    assert cam.sidecar(1700)["motion_steps"] == 4
    assert cam.sidecar(600)["motion_steps"] == 3
    assert cam.sidecar(1000)["motion_steps"] == 3


def test_shot4_opens_on_a_lit_screen(cam):
    """The hard cut into shot 4 must not open on black frames."""
    for f in range(780, 785):
        lit = sum((x["weights"] for x in cam.flashes(f, H)), np.zeros(H)) > 0
        assert lit.mean() > 0.9, f


def test_sidecar_guards(cam):
    good = json.loads(dump_sidecar(cam.sidecar(600)))
    for mutate in (lambda s: s.update(schema=1),
                   lambda s: s.update(method="x"),
                   lambda s: s["strobes"][0].update(source="inline"),
                   lambda s: s["strobes"][0].update(source="../../x"),
                   lambda s: s["strobes"][0].update(border=[0.5, 0.2, 0, 1]),
                   lambda s: s["strobes"][0]["runs"][0].__setitem__(2, 0.0),
                   lambda s: s["strobes"][0]["runs"][0].__setitem__(2, 1.5),
                   lambda s: s.update(resolution=[0, 1080])):
        bad = json.loads(json.dumps(good))
        mutate(bad)
        with pytest.raises(SidecarError):
            load_sidecar(json.dumps(bad))


def test_camera_config_guards(film_cfg, curve):
    import copy
    cfg = copy.deepcopy(film_cfg)
    cfg["shots"][1]["frames"] = [250, 540]
    with pytest.raises(ValueError):
        CameraTiming(cfg, curve)
    cfg = copy.deepcopy(film_cfg)
    cfg["shots"][0]["phase"] = [[0, "nonsense"]]
    with pytest.raises(ValueError):
        CameraTiming(cfg, curve)
    cfg = copy.deepcopy(film_cfg)
    cfg["shots"][3]["method"] = {"composite": [780, 800], "simple": [825, 1140]}
    with pytest.raises(ValueError):
        CameraTiming(cfg, curve).method(810)


def test_relock_never_blacks_out_the_screen(cam):
    """Every frame from the 360 deg run through the re-lock shows the screen."""
    for f in range(1820, 1840):
        lit = sum((x["weights"] for x in cam.flashes(f, H)), np.zeros(H)) > 0
        assert lit.mean() > 0.5, f
