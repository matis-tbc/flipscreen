"""Blender-side render worker: renders one chunk job written by render_queue.py.

    blender -b shots/sNN.blend --python blender/_render_worker.py -- JOB.json

For each frame it applies the sidecar's recipe: a main render (Cycles motion
blur over the frame's shutter, rolling shutter per sidecar), and for composite
frames one STROBE-only instant per flash (motion blur off, WORK off, cropped to
the sidecar border, at the flash's film subframe). Each file is written as
.part and renamed only after it reads back complete.
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bpy_common import lightgroup_objects, script_args  # noqa: E402

import bpy  # noqa: E402

from render_queue import finalize  # noqa: E402

GPU_TYPES = ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI")


def setup_device(sc, want):
    sc.cycles.device = "CPU"
    if want == "CPU":
        return "CPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for t in ([want] if want != "auto" else GPU_TYPES):
        try:
            prefs.compute_device_type = t
        except TypeError:
            continue
        prefs.get_devices()
        devs = [d for d in prefs.devices if d.type == t]
        if devs:
            for d in prefs.devices:
                d.use = d.type == t
            sc.cycles.device = "GPU"
            return t
    return "CPU"


class Lights:
    """Toggle light groups for the main and STROBE-instant renders."""

    def __init__(self, sc):
        self.sc = sc
        self.strobe = lightgroup_objects("STROBE")
        self.work = [o for o in lightgroup_objects("WORK")]
        bg = sc.world.node_tree.nodes.get("Background") if sc.world and sc.world.node_tree else None
        self.bg = bg
        self.bg_strength = bg.inputs["Strength"].default_value if bg else None

    def set(self, strobe: bool, work: bool):
        for o in self.strobe:
            o.hide_render = not strobe
        for o in self.work:
            o.hide_render = not work
        if self.bg is not None:
            self.bg.inputs["Strength"].default_value = self.bg_strength if work else 0.0


def render_to(sc, path, layers):
    part = path + ".part"
    sc.render.filepath = part
    bpy.ops.render.render(write_still=True)
    from pathlib import Path
    if not finalize(Path(part), Path(path), layers):
        raise RuntimeError(f"render of {path} did not produce a complete EXR")


def main():
    job = json.load(open(script_args()[0]))
    sc = bpy.context.scene
    dev = setup_device(sc, job.get("device", "auto"))
    print(f"WORKER device={dev}", flush=True)
    if job.get("samples"):
        sc.cycles.samples = job["samples"]
        sc.eevee.taa_render_samples = job["samples"]
    sc.render.use_file_extension = False
    sc.render.use_persistent_data = True
    im = sc.render.image_settings
    im.media_type = "MULTI_LAYER_IMAGE"
    im.exr_codec = "DWAA"
    im.color_depth = "16"
    lights = Lights(sc)
    cycles = sc.render.engine == "CYCLES"
    for fj in job["frames"]:
        t0 = time.time()
        f = fj["frame"]
        scd = fj["sidecar"]
        outs = {o["role"]: o for o in fj["outputs"]}
        # main render
        sc.frame_set(f, subframe=0.0)
        sc.render.use_border = False
        sc.render.use_crop_to_border = False
        if cycles:
            sc.render.use_motion_blur = True
            sc.render.motion_blur_position = "START"
            sc.render.motion_blur_shutter = scd["shutter_deg"] / 360.0
            d = scd["rolling"]
            sc.cycles.rolling_shutter_type = "TOP" if d < 0.999 else "NONE"
            sc.cycles.rolling_shutter_duration = min(max(d, 0.0), 1.0)
        lights.set(strobe=scd["method"] == "simple", work=True)
        main_out = outs["main"]
        if not os.path.exists(main_out["path"]):
            render_to(sc, main_out["path"], main_out["layers"])
        # STROBE instants (composite frames)
        if scd["method"] == "composite":
            sc.render.use_motion_blur = False
            sc.cycles.rolling_shutter_type = "NONE"
            lights.set(strobe=True, work=False)
            for s in scd["strobes"]:
                o = outs[s["source"]]
                if os.path.exists(o["path"]):
                    continue
                u = s["film_time"]
                fi = int(math.floor(u))
                sc.frame_set(fi, subframe=u - fi)
                b = s["border"]
                full = b == [0.0, 1.0, 0.0, 1.0]
                sc.render.use_border = not full
                sc.render.use_crop_to_border = not full
                sc.render.border_min_x, sc.render.border_max_x = b[0], b[1]
                sc.render.border_min_y, sc.render.border_max_y = b[2], b[3]
                render_to(sc, o["path"], o["layers"])
            sc.render.use_border = False
            sc.render.use_crop_to_border = False
        lights.set(strobe=True, work=True)
        print(f"FRAME_DONE {f} {time.time() - t0:.2f}", flush=True)
    print("WORKER_OK", flush=True)


main()
