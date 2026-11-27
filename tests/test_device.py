import math
from fractions import Fraction

from kinematics.device import DeviceSpec, SPEC


def test_derived_values_come_from_base_parameters():
    s = SPEC
    assert s.rpm == 60 * s.display_rate_hz / s.leaf_count == 15.0
    assert s.pitch_deg == 3
    assert s.input_lag_s == Fraction(2)
    assert s.input_lag_leaves == 60
    expected_tip = (math.pi / 2) * s.leaf_height_m / (s.snap_ms / 1000)
    assert math.isclose(s.avg_tip_speed_mps, expected_tip)
    assert round(s.avg_tip_speed_kmh) == 424
    assert round(s.diagonal_in) == 108
    assert math.isclose(s.drum_diameter_m, 4.0)
    assert 33 < s.root_pitch_mm < 35
    assert math.isclose(s.hold_ms + s.snap_ms, s.period_ms)
    # hold + snap + hold spans exactly one leaf pitch of drum rotation
    assert math.isclose(2 * s.hold_half_deg + s.snap_deg, float(s.pitch_deg))


def test_ticker_reflects_spec():
    assert SPEC.ticker() == "30 fps / 120 leaves / 108 in / 424 km/h / 2 s lag / 0 pixels"


def test_ticker_follows_changes():
    s = DeviceSpec(leaf_count=100)
    assert "100 leaves" in s.ticker()
    assert s.rpm == 18.0
    # 180 deg = 50 leaves = 1.67 s at 30/s
    assert s.input_lag_s == Fraction(5, 3)
    assert "1.67 s lag" in s.ticker()


def test_aperture_screen_is_upright_and_faces_viewer():
    s = SPEC
    assert math.isclose(s.held_direction_deg("aperture") % 360, 90 - s.hold_half_deg, abs_tol=1e-9)
    cx, cy, cz = s.screen_center()
    assert cy < 0  # front half of the machine
    assert cz > s.drum_center_z_m
    assert s.proscenium_y_m < cy - s.leaf_height_m


def test_fixtures_are_named_and_in_the_hall():
    names = {f.name for f in SPEC.fixtures()}
    assert {"wipe_blade", "jet_array", "ir_bar", "proscenium_top", "proscenium_bottom"} <= names
    for f in SPEC.fixtures():
        for (y0, z0), (y1, z1) in f.segments:
            assert 0.0 < z0 < SPEC.frame_height_m and 0.0 < z1 < SPEC.frame_height_m
