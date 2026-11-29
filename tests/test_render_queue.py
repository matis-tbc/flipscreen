import json
import os
import sys
from pathlib import Path

import numpy as np
import OpenEXR
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
import render_queue as rq  # noqa: E402
from fakes import fake_exe  # noqa: E402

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


def test_finalize_keeps_only_required_layers_as_half(tmp_path):
    """Blender writes every denoising pass (roughness, depth, specular albedo, float32
    normals); finalize keeps only the layers comp and the queue need, all half float."""
    part = tmp_path / "f.exr.part"
    chans = {}
    rng = np.random.default_rng(1)
    for name in ("ViewLayer.Combined", "ViewLayer.Combined_STROBE", "ViewLayer.Combined_WORK",
                 "ViewLayer.Denoising Albedo", "ViewLayer.Denoising Specular Albedo"):
        chans[name] = rng.random((H, W, 3)).astype(np.float16)
    for c in "XYZ":
        chans[f"ViewLayer.Denoising Normal.{c}"] = rng.random((H, W)).astype("f")
    chans["ViewLayer.Denoising Roughness.X"] = rng.random((H, W)).astype("f")
    chans["ViewLayer.Denoising Depth.Z"] = rng.random((H, W)).astype("f")
    OpenEXR.File({"compression": OpenEXR.DWAA_COMPRESSION, "type": OpenEXR.scanlineimage},
                 {k: v.copy() for k, v in chans.items()}).write(str(part))
    final = tmp_path / "f.exr"
    assert rq.finalize(part, final, rq.STROBE_LAYERS)
    assert not part.exists()
    with OpenEXR.File(str(final)) as x:
        got = {k: np.array(c.pixels) for p in x.parts for k, c in p.channels.items()}
    names = set(got)
    assert not any("Roughness" in n or "Depth" in n or "Specular" in n for n in names)
    assert not any(n.startswith("ViewLayer.Combined_WORK") for n in names)
    assert not any(n == "ViewLayer.Combined" or n.startswith("ViewLayer.Combined.") for n in names)
    assert rq.exr_is_valid(final, rq.STROBE_LAYERS)
    assert all(v.dtype == np.float16 for v in got.values())
    np.testing.assert_allclose(got["ViewLayer.Denoising Normal.X"].astype("f"),
                               chans["ViewLayer.Denoising Normal.X"], atol=2e-3)


def test_finalize_refuses_a_part_missing_a_required_layer(tmp_path):
    part = tmp_path / "g.exr.part"
    write_exr(part, ["ViewLayer.Combined_STROBE"])
    assert not rq.finalize(part, tmp_path / "g.exr", rq.STROBE_LAYERS)
    assert not (tmp_path / "g.exr").exists()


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
    blend = _baked_shot(cam, tmp_path)
    todo = rq.main(["--shot", "s02", "--blend", str(blend), "--meta", str(tmp_path / "meta"),
                    "--out", str(tmp_path / "out"), "--dry-run", "--no-caffeinate"])
    assert todo == [400, 401]


# ---- review fixes (2026-11-27): output binding, baked range, lock, retry -------

def _stamp(sidecar_sha="s1", bake="b1", samples=0):
    return {"sidecar": sidecar_sha, "bake": bake, "samples": samples}


def test_output_is_current_only_with_matching_manifest(tmp_path):
    p = tmp_path / "0400.exr"
    write_exr(p, rq.MAIN_LAYERS_CYCLES)
    st = _stamp()
    assert not rq.output_current(p, rq.MAIN_LAYERS_CYCLES, st)  # no manifest
    rq.write_manifest(p, st)
    assert rq.output_current(p, rq.MAIN_LAYERS_CYCLES, st)
    assert not rq.output_current(p, rq.MAIN_LAYERS_CYCLES, _stamp(sidecar_sha="s2"))  # sidecar changed
    assert not rq.output_current(p, rq.MAIN_LAYERS_CYCLES, _stamp(bake="b2"))  # shot rebaked
    assert not rq.output_current(p, rq.MAIN_LAYERS_CYCLES, _stamp(samples=64))  # preview vs final
    rq.manifest_path(p).write_text("{oops")
    assert not rq.output_current(p, rq.MAIN_LAYERS_CYCLES, st)


def test_stale_outputs_are_pending(cam, tmp_path):
    meta, out = tmp_path / "meta", tmp_path / "out"
    meta.mkdir(); out.mkdir()
    for f in (400, 401):
        (meta / f"{f:04d}.json").write_text(dump_sidecar(cam.sidecar(f)))
    sidecars = rq.load_frame_sidecars(meta, [400, 401])
    stamps = {f: rq.frame_stamp(meta, f, "bakeA", 0) for f in (400, 401)}
    for f in (400, 401):
        for p, layers, _ in rq.expected_outputs(sidecars[f], out):
            write_exr(p, layers)
            rq.write_manifest(p, stamps[f])
    assert rq.pending_frames(sidecars, out, stamps) == []
    # editing a sidecar (e.g. a shots.yaml tweak) makes that frame stale
    (meta / "0401.json").write_text(dump_sidecar(cam.sidecar(401)) + "\n")
    stamps = {f: rq.frame_stamp(meta, f, "bakeA", 0) for f in (400, 401)}
    assert rq.pending_frames(sidecars, out, stamps) == [401]
    # a rebaked shot makes every frame stale
    stamps = {f: rq.frame_stamp(meta, f, "bakeB", 0) for f in (400, 401)}
    assert rq.pending_frames(sidecars, out, stamps) == [400, 401]


def _baked_shot(cam, tmp_path, frames=(400, 401), baked=(400, 402)):
    meta = tmp_path / "meta" / "s02"
    meta.mkdir(parents=True)
    for f in frames:
        (meta / f"{f:04d}.json").write_text(dump_sidecar(cam.sidecar(f)))
    blend = tmp_path / "s02.blend"
    blend.write_bytes(b"BLENDER")
    (tmp_path / "s02.bake.json").write_text(json.dumps(
        {"bake_id": "bakeA", "shot": "s02", "frames": list(baked)}))
    return blend


def test_frames_outside_the_baked_range_are_refused(cam, tmp_path):
    blend = _baked_shot(cam, tmp_path, frames=(400, 401, 402, 403), baked=(400, 402))
    with pytest.raises(SystemExit, match="not baked"):
        rq.main(["--shot", "s02", "--blend", str(blend), "--meta", str(tmp_path / "meta"),
                 "--out", str(tmp_path / "out"), "--dry-run", "--no-caffeinate"])


def test_missing_bake_record_is_refused(cam, tmp_path):
    blend = _baked_shot(cam, tmp_path)
    (tmp_path / "s02.bake.json").unlink()
    with pytest.raises(SystemExit, match="bake"):
        rq.main(["--shot", "s02", "--blend", str(blend), "--meta", str(tmp_path / "meta"),
                 "--out", str(tmp_path / "out"), "--dry-run", "--no-caffeinate"])


def test_incomplete_chunk_retries_then_exits_and_cleans_up(cam, tmp_path):
    blend = _baked_shot(cam, tmp_path)
    calls = tmp_path / "calls"
    fake = fake_exe(tmp_path / "fakeblender", [("append", calls, "call"), ("echo", "FRAME_DONE 400 0.1")], 1)
    with pytest.raises(SystemExit, match="incomplete"):
        rq.main(["--shot", "s02", "--blend", str(blend), "--meta", str(tmp_path / "meta"),
                 "--out", str(tmp_path / "out"), "--logs", str(tmp_path / "logs"),
                 "--blender", str(fake), "--retries", "2", "--no-caffeinate"])
    assert len(calls.read_text().split()) == 3  # first try + 2 retries
    assert not list((tmp_path / "out" / "s02").glob(".job_*"))
    assert not (tmp_path / "out" / "s02" / ".lock").exists()
    log = (tmp_path / "logs" / "s02.jsonl").read_text()
    assert '"incomplete": [400, 401]' in log


# ---- re-review fixes (cycle 2) ---------------------------------------------------

def test_os_lock_held_by_another_process_refuses(cam, tmp_path):
    import subprocess
    blend = _baked_shot(cam, tmp_path)
    out = tmp_path / "out" / "s02"
    out.mkdir(parents=True)
    code = ("import sys, time; sys.path.insert(0, sys.argv[1]); from pathlib import Path; import render_queue as rq; "
            "h = rq.try_lock(Path(sys.argv[2])); print('held' if h else 'busy', flush=True); time.sleep(30)")
    holder = subprocess.Popen([sys.executable, "-c", code, str(Path(rq.__file__).parent), str(out / ".lock")],
                              stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(SystemExit, match="locked"):
            rq.main(["--shot", "s02", "--blend", str(blend), "--meta", str(tmp_path / "meta"),
                     "--out", str(tmp_path / "out"), "--logs", str(tmp_path / "logs"), "--no-caffeinate"])
    finally:
        holder.kill()
        holder.wait()
    # a stale lock file from a dead process (or a reused pid) never blocks.
    # Windows drops a killed process's handle and byte-range lock asynchronously,
    # so wait for the file to become writable before planting the stale pid.
    import time
    for _ in range(100):
        try:
            (out / ".lock").write_text(str(os.getpid()))
            break
        except PermissionError:
            time.sleep(0.05)
    else:
        raise AssertionError("lock file never released by the killed holder")
    h = rq.try_lock(out / ".lock")
    assert h is not None
    rq.release_lock(h)


def test_hung_worker_is_killed_and_retried(cam, tmp_path):
    import time
    blend = _baked_shot(cam, tmp_path)
    calls = tmp_path / "calls"
    fake = fake_exe(tmp_path / "hang", [("append", calls, "call"), ("sleep", 30)], 0)
    t0 = time.time()
    with pytest.raises(SystemExit, match="incomplete"):
        rq.main(["--shot", "s02", "--blend", str(blend), "--meta", str(tmp_path / "meta"),
                 "--out", str(tmp_path / "out"), "--logs", str(tmp_path / "logs"), "--blender", str(fake),
                 "--retries", "1", "--stall-minutes", "0.02", "--no-caffeinate"])
    assert time.time() - t0 < 20
    assert len(calls.read_text().split()) == 2
    assert "stalled" in (tmp_path / "logs" / "s02.jsonl").read_text()


def test_relative_paths_reach_the_worker_absolute(cam, tmp_path, monkeypatch):
    """Blender resolves a relative output path against the drive root on Windows,
    not the queue's cwd, so the worker must only ever see absolute paths."""
    _baked_shot(cam, tmp_path)
    monkeypatch.chdir(tmp_path)
    seen = {}

    def fake_run_chunk(args, blend, sidecars, chunk, out_dir, stamps, bake, log):
        seen.update(blend=blend, out=out_dir, logs=Path(args.logs))
        return [], 0, []

    monkeypatch.setattr(rq, "run_chunk", fake_run_chunk)
    rq.main(["--shot", "s02", "--blend", "s02.blend", "--meta", "meta", "--out", "out", "--logs", "logs",
             "--no-caffeinate"])
    assert all(p.is_absolute() for p in seen.values()), seen
    assert seen["out"] == tmp_path / "out" / "s02"


def test_one_failing_chunk_does_not_stop_the_rest(cam, tmp_path):
    blend = _baked_shot(cam, tmp_path)
    calls = tmp_path / "calls"
    fake = fake_exe(tmp_path / "fail", [("append", calls, "call")], 1)
    with pytest.raises(SystemExit, match="400, 401"):
        rq.main(["--shot", "s02", "--blend", str(blend), "--meta", str(tmp_path / "meta"),
                 "--out", str(tmp_path / "out"), "--logs", str(tmp_path / "logs"), "--blender", str(fake),
                 "--chunk", "1", "--retries", "0", "--no-caffeinate"])
    assert len(calls.read_text().split()) == 2  # both chunks were attempted


def test_replace_retries_transient_permission_errors(tmp_path, monkeypatch):
    src, dst = tmp_path / "a", tmp_path / "b"
    src.write_text("x")
    real = os.replace
    fails = {"n": 2}

    def flaky(a, b):
        if fails["n"]:
            fails["n"] -= 1
            raise PermissionError("locked by a scanner")
        return real(a, b)
    monkeypatch.setattr(rq.os, "replace", flaky)
    rq.replace_retry(src, dst, delay=0.01)
    assert dst.read_text() == "x"


def test_stamp_hashes_the_text_it_parses(cam, tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()
    text = dump_sidecar(cam.sidecar(400))
    (meta / "0400.json").write_text(text)
    sc, t = rq.load_frame(meta, 400)
    assert t == text and sc["frame"] == 400
    assert rq.stamp_for(t, "b", 0)["sidecar"] == rq.sha256_text(text)
