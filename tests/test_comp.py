import sys
from pathlib import Path

import numpy as np
import OpenEXR
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
import comp  # noqa: E402

from kinematics.camera import CameraTiming, SidecarError, dump_sidecar  # noqa: E402

W, H = 32, 18


def write_layers(path: Path, layers: dict):
    chans = {}
    for name, arr in layers.items():
        if "Normal" in name:
            for i, c in enumerate("XYZ"):
                chans[f"ViewLayer.{name}.{c}"] = arr[..., i].astype("f")
        else:
            for i, c in enumerate("RGB"):
                chans[f"ViewLayer.{name}.{c}"] = arr[..., i].astype("f")
    OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, chans).write(str(path))


def rng_img(seed, h=H, w=W):
    return np.random.default_rng(seed).random((h, w, 3)).astype(np.float32)


@pytest.fixture(scope="module")
def cam(film_cfg, curve):
    return CameraTiming(dict(film_cfg, resolution=[W, H]), curve)


def test_composite_equals_work_plus_masked_strobe():
    work, s1, s2 = rng_img(1), rng_img(2), rng_img(3)
    w1 = np.zeros(H); w1[3:9] = 1
    w2 = np.zeros(H); w2[7:H] = 0.5
    out = comp.composite(work, [(w1, s1), (w2, s2)])
    ref = work.copy()
    for r in range(H):
        ref[r] += w1[r] * s1[r] + w2[r] * s2[r]
    assert np.allclose(out, ref)
    # rows with no weight are exactly WORK
    assert np.array_equal(out[0:3], work[0:3])


def test_pad_crop_places_border_region():
    border = [0.25, 0.75, 0.5, 1.0]  # Blender border: x 25-75%, y from 50% up (top half)
    crop = rng_img(4, h=H // 2, w=W // 2)
    full = comp.pad_crop(crop, border, W, H)
    assert full.shape == (H, W, 3)
    assert np.array_equal(full[0:H // 2, 8:24], crop)
    assert full[H // 2:].sum() == 0 and full[:, :8].sum() == 0
    with pytest.raises(comp.CompError):
        comp.pad_crop(rng_img(5, h=3, w=30), border, W, H)


def _render_frame(sc, exr_dir: Path, rng=0):
    f = sc["frame"]
    imgs = {n: rng_img(rng + i) for i, n in enumerate(
        ["Combined", "Combined_STROBE", "Combined_WORK", "Denoising Albedo", "Denoising Normal"])}
    write_layers(exr_dir / f"{f:04d}.exr", imgs)
    inst = {}
    for k, s in enumerate(sc["strobes"]):
        if s["source"] == "inline":
            continue
        b = s["border"]
        x0, x1 = int(round(b[0] * W)), int(round(b[1] * W))
        y0, y1 = int(round(b[2] * H)), int(round(b[3] * H))
        crop = {n: rng_img(100 + 10 * k + i, h=y1 - y0, w=x1 - x0)
                for i, n in enumerate(["Combined_STROBE", "Denoising Albedo", "Denoising Normal"])}
        write_layers(exr_dir / f"{f:04d}.{s['source']}.exr", crop)
        inst[s["source"]] = crop["Combined_STROBE"]
    return imgs, inst


def test_comp_frame_simple_reads_only_the_sidecar(cam, tmp_path):
    sc = cam.sidecar(400)
    imgs, _ = _render_frame(sc, tmp_path)
    out = comp.comp_frame(sc, tmp_path)
    w = comp.row_weights(sc["strobes"][0]["runs"], H)
    assert (w == 1).all()
    assert np.allclose(out, imgs["Combined_WORK"] + imgs["Combined_STROBE"], atol=1e-3)


def test_comp_frame_composite_pads_and_masks(cam, tmp_path):
    f = next(f for f in range(700, 780) if len(cam.sidecar(f)["strobes"]) >= 1
             and any(len(s["runs"]) and s["runs"][0][1] - s["runs"][0][0] < H for s in cam.sidecar(f)["strobes"]))
    sc = cam.sidecar(f)
    imgs, inst = _render_frame(sc, tmp_path)
    out = comp.comp_frame(sc, tmp_path)
    ref = imgs["Combined_WORK"].copy()
    for s in sc["strobes"]:
        full = comp.pad_crop(inst[s["source"]], s["border"], W, H)
        ref += comp.row_weights(s["runs"], H)[:, None, None] * full
    assert np.allclose(out, ref, atol=2e-3)
    lit = sum((comp.row_weights(s["runs"], H) for s in sc["strobes"]), np.zeros(H))
    dark_rows = lit == 0
    assert dark_rows.any(), "drift frame should leave some rows unlit"
    assert np.allclose(out[dark_rows], imgs["Combined_WORK"][dark_rows], atol=1e-3)


def test_denoise_hook_is_applied_per_pass(cam, tmp_path):
    sc = cam.sidecar(400)
    imgs, _ = _render_frame(sc, tmp_path)
    calls = []

    def fake(img, albedo, normal):
        calls.append(img.shape)
        return np.zeros_like(img)
    out = comp.comp_frame(sc, tmp_path, denoise=fake)
    assert len(calls) == 1 + len(sc["strobes"]) and out.sum() == 0


def test_refuses_missing_or_corrupt_sidecar_and_missing_render(cam, tmp_path):
    meta = tmp_path / "meta" / "s02"
    meta.mkdir(parents=True)
    with pytest.raises(SidecarError):
        comp.load_checked_sidecar(meta, 400)
    (meta / "0400.json").write_text("{broken")
    with pytest.raises(SidecarError):
        comp.load_checked_sidecar(meta, 400)
    (meta / "0400.json").write_text(dump_sidecar(cam.sidecar(401)))  # stale: wrong frame
    with pytest.raises(SidecarError):
        comp.load_checked_sidecar(meta, 400)
    with pytest.raises(comp.CompError):
        comp.comp_frame(cam.sidecar(400), tmp_path / "nothing")


def test_cli_linear_path_refuses_and_reports(cam, tmp_path):
    meta, exr = tmp_path / "meta" / "s02", tmp_path / "exr" / "s02"
    meta.mkdir(parents=True)
    exr.mkdir(parents=True)
    for f in (400, 401):
        (meta / f"{f:04d}.json").write_text(dump_sidecar(cam.sidecar(f)))
    _render_frame(cam.sidecar(400), exr)
    args = ["--shot", "s02", "--frames", "400:402", "--meta", str(tmp_path / "meta"),
            "--exr", str(tmp_path / "exr"), "--out", str(tmp_path / "png"), "--linear", "--no-denoise"]
    with pytest.raises(SystemExit, match="401"):
        comp.main(args)
    assert (tmp_path / "png" / "s02" / "0400.exr").exists()
    assert not (tmp_path / "png" / "s02" / "0401.exr").exists()
