"""Headless Blender smoke test (eng review F8): pytest -m blender

A 3-leaf toy rig renders one simple frame (shot 2) and one composite frame
(shot 3, with STROBE instants) at 64x36 / 4 samples through
build_asset -> build_shots -> render_queue -> comp.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender"))

pytestmark = [pytest.mark.blender,
              pytest.mark.skipif(shutil.which("blender") is None, reason="blender not on PATH")]

FRAMES = {"s02": 400, "s03": 700}


def run(cmd, timeout=600):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    assert r.returncode == 0, (r.stdout[-3000:] + r.stderr[-3000:])
    return r.stdout


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    d = tmp_path_factory.mktemp("smoke")
    py = sys.executable
    asset = d / "toy.blend"
    out = run(["blender", "-b", "--factory-startup", "--python", "blender/build_asset.py", "--",
               "--out", str(asset), "--leaves", "3"])
    assert "ASSET_OK" in out
    for shot, f in FRAMES.items():
        out = run([py, "blender/build_shots.py", "--shots", shot, "--frames", f"{f}:{f + 1}",
                   "--asset", str(asset), "--leaves", "3", "--out", str(d / "shots"),
                   "--meta", str(d / "meta"), "--resolution", "64x36", "--samples", "4"])
        assert "BUILD_OK" in out
        out = run([py, "blender/render_queue.py", "--shot", shot, "--frames", f"{f}:{f + 1}",
                   "--blend", str(d / "shots" / f"{shot}.blend"), "--meta", str(d / "meta"),
                   "--out", str(d / "exr"), "--logs", str(d / "logs"), "--samples", "4",
                   "--device", "CPU", "--no-caffeinate"])
        assert "QUEUE_OK" in out
        out = run(["blender", "-b", "--factory-startup", "--python", "blender/comp.py", "--",
                   "--shot", shot, "--frames", f"{f}:{f + 1}", "--meta", str(d / "meta"),
                   "--exr", str(d / "exr"), "--out", str(d / "png")])
        assert "COMP_OK" in out
    return d


def test_sidecars_written(pipeline):
    from kinematics.camera import load_sidecar
    for shot, f in FRAMES.items():
        sc = load_sidecar((pipeline / "meta" / shot / f"{f:04d}.json").read_text(), frame=f)
        assert sc["resolution"] == [64, 36]
    assert load_sidecar((pipeline / "meta" / "s03" / "0700.json").read_text())["method"] == "composite"


def test_exr_layers(pipeline):
    import render_queue as rq
    from kinematics.camera import load_sidecar
    for shot, f in FRAMES.items():
        sc = load_sidecar((pipeline / "meta" / shot / f"{f:04d}.json").read_text())
        outs = rq.expected_outputs(sc, pipeline / "exr" / shot)
        for p, layers, _ in outs:
            assert rq.exr_is_valid(p, layers), p
        assert not list((pipeline / "exr" / shot).glob("*.part"))
    sc3 = load_sidecar((pipeline / "meta" / "s03" / "0700.json").read_text())
    assert len(rq.expected_outputs(sc3, pipeline / "exr" / "s03")) >= 2  # main + strobe instant


def test_resume_skips_complete_frames(pipeline):
    out = run([sys.executable, "blender/render_queue.py", "--shot", "s02", "--frames", "400:401",
               "--blend", str(pipeline / "shots" / "s02.blend"), "--meta", str(pipeline / "meta"),
               "--out", str(pipeline / "exr"), "--dry-run", "--no-caffeinate"])
    assert "1 complete, 0 to render" in out


def test_per_leaf_frame_offset(pipeline):
    """Each leaf's baked frame_offset loads the content frame the kinematics say."""
    from kinematics.leaf import content_frame
    plan = json.loads((pipeline / "shots" / "s02.plan.json").read_text())
    f = FRAMES["s02"]
    tau = plan["frame_tau"][0]
    expr = (
        "import bpy\n"
        f"bpy.context.scene.frame_set({f})\n"
        "for o in sorted((o for o in bpy.data.objects if o.name.startswith('Leaf.')), key=lambda o: o['leaf_id']):\n"
        "    nt=o.data.materials[0].node_tree\n"
        "    print('OFF', o['leaf_id'], nt.nodes['Content'].image_user.frame_offset, nt.nodes['Ink'].outputs[0].default_value)\n"
    )
    out = run(["blender", "-b", str(pipeline / "shots" / "s02.blend"), "--python-expr", expr])
    rows = [ln.split() for ln in out.splitlines() if ln.startswith("OFF ")]
    assert len(rows) == 3
    for _, i, off, ink in rows:
        c = content_frame(tau, int(i))
        if c >= 0:
            assert int(off) + f == c, (i, off, c)
            assert float(ink) > 0.99
        else:
            assert float(ink) < 0.01


def test_pngs_written(pipeline):
    import struct
    for shot, f in FRAMES.items():
        p = pipeline / "png" / shot / f"{f:04d}.png"
        b = p.read_bytes()
        assert b[:8] == b"\x89PNG\r\n\x1a\n"
        assert struct.unpack(">II", b[16:24]) == (64, 36)
