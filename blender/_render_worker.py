"""Blender-side render worker: renders one chunk job written by render_queue.py.

    blender -b shots/sNN.blend --python-exit-code 1 --python blender/_render_worker.py -- JOB.json

For each frame it applies the sidecar's recipe:
- synced single-render frames: one render at the flash instant, motion blur off
  (a synced camera sees a frozen machine; review D2);
- other frames: a main render with motion blur over the frame's shutter and the
  sidecar's rolling shutter;
- composite frames, also: one STROBE-only instant per flash (motion blur off,
  WORK lights off), rendered inside the sidecar border at full frame size.
Light groups are toggled by switching LIGHT objects and the world only; meshes
(fixture housings, emissive bars) always stay in the frame, and the light-group
passes keep their contributions apart. Each file is written as .part, renamed
only after it reads back complete, then bound to its inputs by a manifest. An
output is skipped only when it is complete and its manifest matches the job.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bpy_common import script_args  # noqa: E402

import bpy  # noqa: E402

from render_queue import _pid_alive, finalize, output_current, write_manifest  # noqa: E402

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
    """Switch the STROBE and WORK light groups on and off for a render.

    Only LIGHT objects and the world (WORK) are switched. Emissive meshes stay
    visible: their light lands in their own light-group pass, which comp reads
    separately, so hiding them would only remove geometry from the frame."""

    def __init__(self, sc):
        self.strobe = [o for o in bpy.data.objects if o.type == "LIGHT" and o.lightgroup == "STROBE"]
        self.work = [o for o in bpy.data.objects if o.type == "LIGHT" and o.lightgroup == "WORK"]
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


PARENT = os.getppid()


def parent_gone() -> bool:
    """True once the queue that started this worker has died (stop, don't orphan)."""
    if sys.platform == "win32":
        return not _pid_alive(PARENT)
    return os.getppid() != PARENT


def render_to(sc, path, layers, stamp):
    part = f"{path}.{os.getpid()}.part"  # unique per process: two workers never share a file
    sc.render.filepath = part
    bpy.ops.render.render(write_still=True)
    if not finalize(Path(part), Path(path), layers):
        raise RuntimeError(f"render of {path} did not produce a complete EXR")
    write_manifest(Path(path), stamp)


def check_shot_file(sc, job, scd, f):
    """Refuse to render a frame this shot file was not baked for."""
    problems = []
    if sc.get("bake_id") != job["bake_id"]:
        problems.append(f"bake id {sc.get('bake_id')} != {job['bake_id']}")
    if sc.get("shot") != scd["shot"]:
        problems.append(f"shot {sc.get('shot')} != {scd['shot']}")
    if not sc.frame_start <= f <= sc.frame_end:
        problems.append(f"frame {f} outside baked {sc.frame_start}-{sc.frame_end}")
    if [sc.render.resolution_x, sc.render.resolution_y] != scd["resolution"]:
        problems.append(f"resolution {sc.render.resolution_x}x{sc.render.resolution_y} != {scd['resolution']}")
    if problems:
        raise SystemExit(f"shot file does not match frame {f}: " + "; ".join(problems))


def set_subframe(sc, u):
    fi = int(math.floor(u))
    sc.frame_set(fi, subframe=u - fi)


def main():
    job = json.load(open(script_args()[0]))
    sc = bpy.context.scene
    want_version = job.get("blender_version", "")
    if want_version and want_version.split()[-1] != bpy.app.version_string:
        raise SystemExit(f"shot was baked with {want_version}, this is Blender {bpy.app.version_string}")
    want = job.get("device", "auto")
    dev = setup_device(sc, want)
    print(f"WORKER device={dev}", flush=True)
    if want not in ("auto", "CPU") and dev != want:
        raise SystemExit(f"requested device {want} is unavailable (got {dev}); refusing to render on the wrong device")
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
    movers = [o for o in bpy.data.objects if o.name == "Drum" or o.name.startswith("Leaf.")]
    for fj in job["frames"]:
        t0 = time.time()
        if parent_gone():
            raise SystemExit("render queue is gone; stopping")
        f = fj["frame"]
        scd = fj["sidecar"]
        stamp = fj["stamp"]
        check_shot_file(sc, job, scd, f)
        outs = {o["role"]: o for o in fj["outputs"]}
        for o in movers:
            o.cycles.motion_steps = scd["motion_steps"]
        sc.render.use_border = False
        sc.render.use_crop_to_border = False
        instant = scd.get("instant_film_time")
        if instant is not None:
            set_subframe(sc, instant)
            sc.render.use_motion_blur = False
            sc.cycles.rolling_shutter_type = "NONE"
        else:
            sc.frame_set(f, subframe=0.0)
            sc.render.use_motion_blur = True
            sc.render.motion_blur_position = "START"
            sc.render.motion_blur_shutter = scd["shutter_deg"] / 360.0
            d = scd["rolling"]
            sc.cycles.rolling_shutter_type = "TOP" if (cycles and d < 0.999) else "NONE"
            sc.cycles.rolling_shutter_duration = min(max(d, 0.0), 1.0)
        lights.set(strobe=scd["method"] == "simple", work=True)
        main_out = outs["main"]
        if not output_current(Path(main_out["path"]), main_out["layers"], stamp):
            render_to(sc, main_out["path"], main_out["layers"], stamp)
        if scd["method"] == "composite":
            sc.render.use_motion_blur = False
            sc.cycles.rolling_shutter_type = "NONE"
            lights.set(strobe=True, work=False)
            for s in scd["strobes"]:
                o = outs[s["source"]]
                if output_current(Path(o["path"]), o["layers"], stamp):
                    continue
                set_subframe(sc, s["film_time"])
                b = s["border"]
                # render only inside the border but keep full frame size: no
                # placement math in comp, no off-by-one crops
                sc.render.use_border = b != [0.0, 1.0, 0.0, 1.0]
                sc.render.use_crop_to_border = False
                sc.render.border_min_x, sc.render.border_max_x = b[0], b[1]
                sc.render.border_min_y, sc.render.border_max_y = b[2], b[3]
                render_to(sc, o["path"], o["layers"], stamp)
            sc.render.use_border = False
        lights.set(strobe=True, work=True)
        print(f"FRAME_DONE {f} {time.time() - t0:.2f}", flush=True)
    print("WORKER_OK", flush=True)


if __name__ == "__main__":
    main()
