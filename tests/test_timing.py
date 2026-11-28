from fractions import Fraction

import numpy as np
import pytest

from kinematics.timing import Segment, TimeCurve


def test_device_time_zero_is_t0_exactly(curve):
    assert curve.device_time(0) == Fraction(5, 2)
    assert isinstance(curve.device_time(0), Fraction)


def test_constant_segments_are_exact_device_frames(curve):
    # shots 1-3: every film frame adds exactly one device period
    for f in range(0, 781):
        dt = curve.device_time(f)
        assert isinstance(dt, Fraction)
        assert dt == Fraction(5, 2) + Fraction(f, 30)


def test_ramps_are_exact_rationals(curve):
    # smoothstep integral is a rational polynomial: exact at integer frames
    v = curve.device_time(800)
    assert isinstance(v, Fraction)
    # full ramp integral = mean of endpoints x length
    seg = curve.segment_at(780)
    assert seg.total == Fraction(45) * (1 + Fraction(1, 500)) / 2


def test_closed_form_ramp_matches_dense_numeric_reference(curve):
    for f0, f1 in [(780, 825), (1440, 1680)]:
        u = np.linspace(f0, f1, 200001)
        s = curve.time_scale(u)
        numeric = float(curve.device_time(f0)) + np.trapezoid(s, u) / 30
        assert abs(numeric - float(curve.device_time(f1))) < 1e-9
        for f in (f0 + 7.3, (f0 + f1) / 2, f1 - 0.01):
            uu = np.linspace(f0, f, 100001)
            ref = float(curve.device_time(f0)) + np.trapezoid(curve.time_scale(uu), uu) / 30
            assert abs(ref - curve.device_time(float(f))) < 1e-9


def test_monotone_and_continuous_at_subframes(curve):
    f = np.arange(0, 2250 * 16 + 1) / 16.0
    t = curve.device_time(f)
    d = np.diff(t)
    assert (d > 0).all()
    # continuity: no step bigger than 1/16 frame at full speed
    assert d.max() <= (1 / 16) / 30 + 1e-12


def test_shot_boundaries_are_continuous(curve, film_cfg):
    for shot in film_cfg["shots"]:
        a, b = shot["frames"]
        # last frame of shot N and first frame of shot N+1 are 1 frame apart
        step = curve.device_time(b) - curve.device_time(b - 1)
        assert 0 < step <= Fraction(1, 30)
        # float and exact paths agree at the boundary
        assert abs(curve.device_time(float(b)) - float(curve.device_time(b))) < 1e-12


def test_film_span_matches_design(curve):
    span = curve.device_time(2250) - curve.t0
    # design doc: about 49.8 s; exact value from the curve
    assert abs(float(span) - 49.8) < 0.01
    assert span == 26 + Fraction(45, 30) * Fraction(501, 1000) + Fraction(615, 30) * Fraction(1, 500) \
        + Fraction(240, 30) * Fraction(501, 1000) + 19


def test_float_and_fraction_paths_agree(curve):
    for f in [0, 13, 779, 790, 824, 900, 1500, 1679, 2000, 2250]:
        assert abs(float(curve.device_time(f)) - curve.device_time(float(f))) < 1e-12
        arr = curve.device_time(np.array([float(f)]))
        assert abs(arr[0] - float(curve.device_time(f))) < 1e-12


def test_film_time_inverts_device_time(curve):
    for f in [10.25, 800.5, 1000.0, 1500.75, 2100.0]:
        assert abs(curve.film_time(curve.device_time(f)) - f) < 1e-6


def test_rejects_bad_curves():
    with pytest.raises(ValueError):
        TimeCurve([Segment(Fraction(0), Fraction(10), Fraction(1), Fraction(1)),
                   Segment(Fraction(12), Fraction(20), Fraction(1), Fraction(1))], 0)
    with pytest.raises(ValueError):
        TimeCurve([Segment(Fraction(0), Fraction(10), Fraction(1), Fraction(1)),
                   Segment(Fraction(10), Fraction(20), Fraction(2), Fraction(2))], 0)


def test_rejects_frames_outside_film(curve):
    with pytest.raises(ValueError):
        curve.device_time(2251)
    with pytest.raises(ValueError):
        curve.device_time(-1)


def test_config_guards():
    with pytest.raises(ValueError):
        TimeCurve([Segment(Fraction(5), Fraction(10), Fraction(1), Fraction(1))], 0)
    with pytest.raises(ValueError):
        TimeCurve([Segment(Fraction(0), Fraction(10), Fraction(0), Fraction(0))], 0)
    with pytest.raises(ValueError):
        TimeCurve.from_config({"t0": 0, "time_scale": [{"from": 0, "to": 10}]})
