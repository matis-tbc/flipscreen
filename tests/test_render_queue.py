import sys
from pathlib import Path

import numpy as np
import OpenEXR
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
import render_queue as rq  # noqa: E402

from kinematics.camera import CameraTiming, dump_sidecar  # noqa: E402

H, W = 8, 16


def write_exr(path: Path, layers):
    chans = {}
    for name in layers:
        if "Normal" in name:
            for c in "XYZ":
                chans[f"{name}.{c}"] = np.zeros((H, W), "f")
        else:
            for c in "RGB":
                chans[f"{name}.{c}"] = np.ones((H, W), "f")
    OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, chans).write(str(path))


@pytest.fixture(scope="module")
def cam(film_cfg, curve):
    cfg = dict(film_cfg, resolution=[W, H])
    return CameraTiming(cfg, curve)


def test_expected_outputs(cam, tmp_path):
    simple = cam.sidecar(400)
    outs = rq.expected_outputs(simple, tmp_path)
    assert [o[2] for o in outs] == ["main"]
    comp = cam.sidecar(600)
    outs = rq.expected_outputs(comp, tmp_path)
    assert outs[0][2] == "main" and len(outs) == 1 + len(comp["strobes"])
    assert all(o[0].name.startswith("0600.") for o in outs)
    eevee = cam.sidecar(10)
    assert rq.expected_outputs(eevee, tmp_path)[0][1] == rq.MAIN_LAYERS_EEVEE


def test_valid_truncated_and_incomplete_exrs(tmp_path):
    good = tmp_path / "good.exr"
    write_exr(good, rq.MAIN_LAYERS_CYCLES)
    assert rq.exr_is_valid(good, rq.MAIN_LAYERS_CYCLES)
    trunc = tmp_path / "trunc.exr"
    b = good.read_bytes()
    trunc.write_bytes(b[: len(b) // 2])
    assert not rq.exr_is_valid(trunc, rq.MAIN_LAYERS_CYCLES)
    partial = tmp_path / "partial.exr"
    write_exr(partial, ["ViewLayer.Combined_STROBE"])  # Combined must not match Combined_STROBE
    assert not rq.exr_is_valid(partial, ["ViewLayer.Combined"])
    empty = tmp_path / "empty.exr"
    empty.write_bytes(b"")
    assert not rq.exr_is_valid(empty, rq.MAIN_LAYERS_CYCLES)
    assert not rq.exr_is_valid(tmp_path / "missing.exr", rq.MAIN_LAYERS_CYCLES)


def test_finalize_renames_only_complete_files(tmp_path):
    part, final = tmp_path / "0001.exr.part", tmp_path / "0001.exr"
    write_exr(part, rq.MAIN_LAYERS_CYCLES)
    b = part.read_bytes()
    part.write_bytes(b[:100])
    assert not rq.finalize(part, final, rq.MAIN_LAYERS_CYCLES)
    assert part.exists() and not final.exists()
    part.write_bytes(b)
    assert rq.finalize(part, final, rq.MAIN_LAYERS_CYCLES)
    assert final.exists() and not part.exists()


def test_resume_rerenders_bad_frames_and_never_complete_ones(cam, tmp_path):
    meta = tmp_path / "meta"
    out = tmp_path / "out"
    meta.mkdir()
    out.mkdir()
    frames = list(range(598, 604))  # shot 3: composite frames with strobe instants
    for f in frames:
        (meta / f"{f:04d}.json").write_text(dump_sidecar(cam.sidecar(f)))
    sidecars = rq.load_frame_sidecars(meta, frames)
    assert rq.pending_frames(sidecars, out) == frames
    # complete every output of every frame
    for f in frames:
        for p, layers, _ in rq.expected_outputs(sidecars[f], out):
            write_exr(p, layers)
    assert rq.pending_frames(sidecars, out) == []
    # frame 600: truncated main; frame 601: missing strobe instant; 602: stray .part only
    main600 = out / "0600.exr"
    main600.write_bytes(main600.read_bytes()[:200])
    strobe601 = rq.expected_outputs(sidecars[601], out)[1][0]
    strobe601.unlink()
    main602 = out / "0602.exr"
    main602.rename(out / "0602.exr.part")
    assert rq.pending_frames(sidecars, out) == [600, 601, 602]


def test_missing_or_corrupt_sidecar_is_refused(cam, tmp_path):
    with pytest.raises(rq.SidecarError):
        rq.load_frame_sidecars(tmp_path, [5])
    (tmp_path / "0005.json").write_text("{")
    with pytest.raises(rq.SidecarError):
        rq.load_frame_sidecars(tmp_path, [5])


def test_chunks():
    fr = list(range(120))
    cs = rq.chunks(fr, 50)
    assert [len(c) for c in cs] == [50, 50, 20] and sum(cs, []) == fr


def test_dry_run_reports_pending(cam, tmp_path):
    meta = tmp_path / "meta" / "s02"
    meta.mkdir(parents=True)
    for f in (400, 401):
        (meta / f"{f:04d}.json").write_text(dump_sidecar(cam.sidecar(f)))
    todo = rq.main(["--shot", "s02", "--meta", str(tmp_path / "meta"), "--out", str(tmp_path / "out"),
                    "--dry-run", "--no-caffeinate"])
    assert todo == [400, 401]
