"""build_shots.py planning (bpy-free paths)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
import build_shots as bs  # noqa: E402
from fakes import fake_exe  # noqa: E402

from kinematics.device import SPEC  # noqa: E402


def _run(tmp_path, *extra):
    return bs.main(["--shots", "s03", "--frames", "700:704", "--out", str(tmp_path / "shots"),
                    "--meta", str(tmp_path / "meta"), "--resolution", "64x36", *extra])


def test_bake_keys_are_dense_and_hit_every_strobe_instant(tmp_path):
    _run(tmp_path, "--no-blender")
    plan = json.loads((tmp_path / "shots" / "s03.plan.json").read_text())
    tau = np.array(plan["key_tau"])
    u = np.array(plan["key_u"])
    assert (np.diff(u) > 0).all()
    assert np.diff(tau).max() * 1000 <= bs.MAX_KEY_GAP_MS + 1e-6
    for f in range(700, 704):
        sc = json.loads((tmp_path / "meta" / "s03" / f"{f:04d}.json").read_text())
        for s in sc["strobes"]:
            assert np.isclose(u, s["film_time"], atol=1e-9).any(), (f, s["film_time"])


def test_slow_motion_ramp_frames_get_enough_keys(tmp_path):
    bs.main(["--shots", "s04", "--frames", "815:825", "--out", str(tmp_path / "shots"),
             "--meta", str(tmp_path / "meta"), "--resolution", "64x36", "--no-blender"])
    tau = np.array(json.loads((tmp_path / "shots" / "s04.plan.json").read_text())["key_tau"])
    assert np.diff(tau).max() * 1000 <= bs.MAX_KEY_GAP_MS + 1e-6
    assert bs.MAX_KEY_GAP_MS <= SPEC.snap_ms / 8


def test_failed_bake_writes_no_sidecars_and_no_bake_record(tmp_path):
    fake = fake_exe(tmp_path / "fakeblender", [("echo", "Blender 5.3.0"), ("echo", "boom")], 1)
    asset = tmp_path / "asset.blend"
    asset.write_bytes(b"BLENDER")
    with pytest.raises(SystemExit, match="bake failed"):
        _run(tmp_path, "--blender", str(fake), "--asset", str(asset))
    assert not list((tmp_path / "meta").rglob("*.json"))
    assert not (tmp_path / "shots" / "s03.bake.json").exists()


# ---- re-review fixes (cycle 2) ---------------------------------------------------

def test_bake_inputs_cover_code_content_and_blender(tmp_path, monkeypatch):
    base = bs.bake_inputs_digest("Blender 5.3.0")
    assert bs.bake_inputs_digest("Blender 5.3.1") != base
    real = Path.read_bytes

    def tweaked(self):
        data = real(self)
        return data + b"#" if self.name == "leaf.py" else data
    monkeypatch.setattr(Path, "read_bytes", tweaked)
    assert bs.bake_inputs_digest("Blender 5.3.0") != base


def test_no_blender_replan_invalidates_the_bake_record(tmp_path):
    shots = tmp_path / "shots"
    shots.mkdir()
    (shots / "s03.bake.json").write_text('{"bake_id": "old", "shot": "s03", "frames": [700, 704]}')
    _run(tmp_path, "--no-blender")
    assert not (shots / "s03.bake.json").exists()


def test_sidecars_outside_the_shot_are_removed(tmp_path):
    meta = tmp_path / "meta" / "s03"
    meta.mkdir(parents=True)
    (meta / "0100.json").write_text("{}")   # left over from an older cut
    (meta / "0750.json").write_text("{}")   # inside the shot, outside --frames: kept
    _run(tmp_path, "--no-blender")
    assert not (meta / "0100.json").exists()
    assert (meta / "0750.json").exists()


def test_wrong_blender_version_is_refused(tmp_path):
    fake = fake_exe(tmp_path / "oldblender", [("echo", "Blender 4.2.0")], 0)
    with pytest.raises(SystemExit, match="5.3"):
        _run(tmp_path, "--blender", str(fake))


def test_missing_asset_is_refused_with_a_clear_message(tmp_path):
    fake = fake_exe(tmp_path / "fakeblender", [("echo", "Blender 5.3.0")], 0)
    with pytest.raises(SystemExit, match="build the asset first"):
        _run(tmp_path, "--blender", str(fake), "--asset", str(tmp_path / "nope.blend"))
