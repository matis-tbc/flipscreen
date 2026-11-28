"""Comp: per-row strobe composite from sidecars, then denoise and look (F2, F5).

    blender -b --factory-startup --python blender/comp.py -- --shot s02 [--frames A:B]
    .venv/bin/python blender/comp.py --shot s02 --no-denoise --linear   (bpy-free path)

For each frame it reads ONLY the sidecar for timing (comp never recomputes the
camera model):

    final(row) = WORK(row) + sum_k  w_k(row) * STROBE_k(row)

where STROBE_k is the main render's STROBE light-group pass (simple frames,
"inline") or the k-th STROBE instant (composite frames, cropped to its border
and padded back to full frame), and w_k comes from the sidecar's row runs.
Each light-group pass is denoised first with a compositor Denoise node fed by
the stored Denoising Albedo/Normal passes (Cycles' render denoiser covers only
Combined). EEVEE frames pass Combined straight through. A missing or corrupt
sidecar, or a missing render, makes comp refuse the frame.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(REPO / "blender")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from kinematics.camera import CameraTiming, SidecarError, load_sidecar  # noqa: E402
from render_queue import replace_retry  # noqa: E402

try:
    import bpy  # noqa: F401
    IN_BLENDER = True
except ImportError:
    IN_BLENDER = False


class CompError(RuntimeError):
    pass


# ---- pure numpy core ---------------------------------------------------------

def read_layers(path: Path) -> dict:
    """{layer name: float32 array (H, W, C)} from a (multipart) EXR, top row first."""
    import OpenEXR
    if not path.is_file():
        raise CompError(f"missing render {path}")
    out = {}
    try:
        with OpenEXR.File(str(path)) as x:
            for p in x.parts:
                for k, ch in p.channels.items():
                    a = np.asarray(ch.pixels, dtype=np.float32)
                    if a.ndim == 2:  # split channels like "Denoising Normal.X"
                        base, _, c = k.rpartition(".")
                        out.setdefault(base, {})[c] = a
                    else:
                        out[k] = a
    except Exception as e:
        raise CompError(f"unreadable render {path}: {e}") from e
    for k, v in list(out.items()):
        if isinstance(v, dict):
            out[k] = np.stack([v[c] for c in sorted(v)], -1)
    return out


def layer(layers: dict, name: str) -> np.ndarray:
    key = f"ViewLayer.{name}"
    if key not in layers:
        raise CompError(f"render lacks layer {key}")
    return layers[key][..., :3]


def pad_crop(img: np.ndarray, border, W: int, H: int) -> np.ndarray:
    """Place a border-cropped render into a full W x H frame (zeros elsewhere)."""
    h, w = img.shape[:2]
    if (h, w) == (H, W):
        return img
    x0 = int(round(border[0] * W))
    top = H - int(round(border[2] * H)) - h
    if abs((x0 + w) - round(border[1] * W)) > 1 or top < -1 or top + h > H + 1:
        raise CompError(f"crop {w}x{h} does not match border {border} in {W}x{H}")
    top = min(max(top, 0), H - h)
    x0 = min(max(x0, 0), W - w)
    out = np.zeros((H, W, img.shape[2]), img.dtype)
    out[top:top + h, x0:x0 + w] = img
    return out


def composite(work: np.ndarray, terms) -> np.ndarray:
    """work (H, W, 3) + sum of weights(H) x strobe(H, W, 3)."""
    out = work.astype(np.float32).copy()
    for w, strobe in terms:
        if strobe.shape != work.shape:
            raise CompError(f"strobe shape {strobe.shape} != work {work.shape}")
        out += w[:, None, None].astype(np.float32) * strobe
    return out


def check_bound(path: Path, stamp: dict):
    """Refuse a render not made from exactly this sidecar, bake and sample count.
    Every file of a frame must carry the same stamp, so a frame never mixes bakes."""
    from render_queue import read_manifest
    m = read_manifest(path)
    if m != stamp:
        why = "no manifest" if not m else ", ".join(k for k in stamp if m.get(k) != stamp[k]) + " differ"
        raise CompError(f"stale render {path.name} ({why}); re-render it with render_queue.py")


def frame_inputs(sc: dict, exr_dir: Path, stamp: dict | None = None) -> dict:
    """Load what one frame needs: work + strobe terms with aux passes."""
    f = sc["frame"]
    W, H = sc["resolution"]
    main_path = exr_dir / f"{f:04d}.exr"
    if stamp is not None:
        check_bound(main_path, stamp)
    main = read_layers(main_path)
    first = layer(main, "Combined" if sc["engine"] == "EEVEE" else "Combined_WORK")
    if first.shape[:2] != (H, W):
        raise CompError(f"render is {first.shape[1]}x{first.shape[0]}, sidecar says {W}x{H}")
    if sc["engine"] == "EEVEE":
        return {"eevee": first, "W": W, "H": H}
    aux = (layer(main, "Denoising Albedo"), layer(main, "Denoising Normal"))
    terms = []
    for s in sc["strobes"]:
        w = CameraTiming.expand_runs(s["runs"], H)
        if s["source"] == "inline":
            terms.append({"w": w, "img": layer(main, "Combined_STROBE"), "aux": aux})
        else:
            inst_path = exr_dir / f"{f:04d}.{s['source']}.exr"
            if stamp is not None:
                check_bound(inst_path, stamp)
            inst = read_layers(inst_path)
            pads = [pad_crop(layer(inst, n), s["border"], W, H)
                    for n in ("Combined_STROBE", "Denoising Albedo", "Denoising Normal")]
            terms.append({"w": w, "img": pads[0], "aux": (pads[1], pads[2])})
    return {"work": layer(main, "Combined_WORK"), "aux": aux, "terms": terms, "W": W, "H": H}


def comp_frame(sc: dict, exr_dir: Path, denoise=None, stamp: dict | None = None) -> np.ndarray:
    inp = frame_inputs(sc, exr_dir, stamp)
    if "eevee" in inp:
        return inp["eevee"]
    dn = denoise or (lambda img, albedo, normal: img)
    work = dn(inp["work"], *inp["aux"])
    terms = [(t["w"], dn(t["img"], *t["aux"])) for t in inp["terms"]]
    return composite(work, terms)


def load_checked_sidecar(meta_dir: Path, f: int) -> dict:
    p = meta_dir / f"{f:04d}.json"
    if not p.is_file():
        raise SidecarError(f"missing sidecar {p}")
    return load_sidecar(p.read_text(), frame=f)


def write_linear_exr(path: Path, rgb: np.ndarray):
    import OpenEXR
    tmp = path.with_name(path.name + ".tmp")
    OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage},
                 {"RGB": rgb.astype(np.float32)}).write(str(tmp))
    replace_retry(tmp, path)


# ---- Blender: denoise + look --------------------------------------------------

class BlenderComp:
    def __init__(self, W, H, view_transform="AgX"):
        import bpy
        self.bpy = bpy
        self.W, self.H = W, H
        sc = bpy.data.scenes.new("FlipscreenComp")
        sc.render.resolution_x, sc.render.resolution_y = W, H
        sc.render.resolution_percentage = 100
        sc.render.use_compositing = True
        sc.view_settings.view_transform = view_transform
        self.sc = sc
        ng = bpy.data.node_groups.new("FlipscreenDenoise", "CompositorNodeTree")
        ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        self.imgs = {}
        nodes = {}
        for k in ("img", "albedo", "normal"):
            im = bpy.data.images.new(f"cmp_{k}", W, H, alpha=True, float_buffer=True)
            im.colorspace_settings.is_data = True
            self.imgs[k] = im
            n = ng.nodes.new("CompositorNodeImage")
            n.image = im
            nodes[k] = n
        dn = ng.nodes.new("CompositorNodeDenoise")
        out = ng.nodes.new("NodeGroupOutput")
        ng.links.new(nodes["img"].outputs["Image"], dn.inputs["Image"])
        ng.links.new(nodes["albedo"].outputs["Image"], dn.inputs["Albedo"])
        ng.links.new(nodes["normal"].outputs["Image"], dn.inputs["Normal"])
        ng.links.new(dn.outputs["Image"], out.inputs["Image"])
        sc.compositing_node_group = ng
        self.tmp = Path(bpy.app.tempdir or "/tmp") / "flipscreen_dn.exr"

    def _set(self, key, rgb):
        rgba = np.ones((self.H, self.W, 4), np.float32)
        rgba[..., :3] = rgb[::-1]  # Blender pixels are bottom row first
        self.imgs[key].pixels.foreach_set(rgba.ravel())
        self.imgs[key].update()

    def denoise(self, img, albedo, normal):
        bpy = self.bpy
        self._set("img", img)
        self._set("albedo", albedo)
        self._set("normal", normal)
        bpy.ops.render.render(scene=self.sc.name)
        rr = bpy.data.images["Render Result"]
        st = self.sc.render.image_settings
        st.media_type = "IMAGE"
        st.file_format = "OPEN_EXR"
        st.color_depth = "32"
        rr.save_render(str(self.tmp), scene=self.sc)
        return read_layers_single(self.tmp)

    def save_png(self, rgb, path: Path):
        bpy = self.bpy
        im = bpy.data.images.get("cmp_out") or bpy.data.images.new("cmp_out", self.W, self.H, alpha=True,
                                                                    float_buffer=True)
        rgba = np.ones((self.H, self.W, 4), np.float32)
        rgba[..., :3] = np.maximum(rgb[::-1], 0.0)
        im.pixels.foreach_set(rgba.ravel())
        st = self.sc.render.image_settings
        st.media_type = "IMAGE"
        st.file_format = "PNG"
        st.color_depth = "8"
        st.color_mode = "RGB"
        tmp = path.with_name(path.name + ".tmp.png")
        im.save_render(str(tmp), scene=self.sc)
        replace_retry(tmp, path)


def read_layers_single(path: Path) -> np.ndarray:
    import OpenEXR
    with OpenEXR.File(str(path)) as x:
        ch = x.parts[0].channels
        key = "RGBA" if "RGBA" in ch else ("RGB" if "RGB" in ch else next(iter(ch)))
        return np.asarray(ch[key].pixels, np.float32)[..., :3]


# ---- CLI --------------------------------------------------------------------------

def parse(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot", required=True)
    ap.add_argument("--frames", default="")
    ap.add_argument("--meta", default=str(REPO / "renders" / "meta"))
    ap.add_argument("--exr", default=str(REPO / "renders" / "exr"))
    ap.add_argument("--out", default=str(REPO / "renders" / "png"))
    ap.add_argument("--bake", default="", help="bake record (default shots/<shot>.bake.json)")
    ap.add_argument("--samples", type=int, default=0, help="the sample count the final renders used")
    ap.add_argument("--no-denoise", action="store_true")
    ap.add_argument("--linear", action="store_true", help="write linear EXR instead of PNG (no Blender needed)")
    return ap.parse_args(argv)


def main(argv=None):
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    a = parse(argv)
    meta, exr_dir = Path(a.meta) / a.shot, Path(a.exr) / a.shot
    out = Path(a.out) / a.shot
    out.mkdir(parents=True, exist_ok=True)
    if a.frames:
        lo, hi = (int(x) for x in a.frames.split(":"))
        frames = list(range(lo, hi))
    else:
        frames = sorted(int(p.stem) for p in meta.glob("*.json"))
    if not a.linear and not IN_BLENDER:
        raise SystemExit("PNG output needs Blender; use --linear outside it")
    bc = None
    refused = []
    from render_queue import load_bake, load_frame, stamp_for
    bake = load_bake(Path(a.bake) if a.bake else REPO / "shots" / f"{a.shot}.blend")
    for f in frames:
        try:
            sc, text = load_frame(meta, f)
            stamp = stamp_for(text, bake["bake_id"], a.samples)
            if bc is None and IN_BLENDER and (not a.linear or not a.no_denoise):
                bc = BlenderComp(*sc["resolution"])
            dn = None if (a.no_denoise or bc is None) else bc.denoise
            rgb = comp_frame(sc, exr_dir, denoise=dn, stamp=stamp)
        except (SidecarError, CompError) as e:
            print(f"COMP_REFUSED {f}: {e}", flush=True)
            refused.append(f)
            for old in (out / f"{f:04d}.png", out / f"{f:04d}.exr"):
                old.unlink(missing_ok=True)  # never leave a stale frame for the edit
            continue
        if a.linear:
            write_linear_exr(out / f"{f:04d}.exr", rgb)
        else:
            bc.save_png(rgb, out / f"{f:04d}.png")
        print(f"COMP_DONE {f}", flush=True)
    print(f"COMP_OK {a.shot} done={len(frames) - len(refused)} refused={len(refused)}", flush=True)
    if refused:
        raise SystemExit(f"refused frames: {refused}")


if __name__ == "__main__":
    main()
