"""Quick look render of a baked shot (runs inside Blender).

    blender -b shots/s02.blend --python scripts/preview_render.py -- \
        --frame 400 --out renders/preview/s02_0400.png [--view shot|side|back] \
        [--device auto|OPTIX|CUDA|METAL|CPU] [--samples 32] [--width 960] [--no-haze]

Not a film render: no rolling shutter, motion blur or light-group comp. Use it to
check geometry, framing and that each leaf shows the right content frame.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "blender"))

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

from _render_worker import setup_device  # noqa: E402

VIEWS = {"side": (-11.0, -6.0, 4.5), "back": (6.0, 9.0, 3.0)}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--view", default="shot", choices=["shot", *VIEWS])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--no-haze", action="store_true")
    a = ap.parse_args(argv)
    sc = bpy.context.scene
    sc.frame_set(a.frame)
    sc.render.engine = "CYCLES"
    print("PREVIEW device", setup_device(sc, a.device), flush=True)
    sc.cycles.samples = a.samples
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = a.width, a.width * 9 // 16
    sc.render.resolution_percentage = 100
    sc.render.use_motion_blur = False
    sc.cycles.rolling_shutter_type = "NONE"
    im = sc.render.image_settings
    im.media_type = "IMAGE"
    im.file_format = "PNG"
    im.color_depth = "8"
    if a.no_haze and "Haze" in bpy.data.objects:
        bpy.data.objects["Haze"].hide_render = True
    if a.view != "shot":
        cam = bpy.data.objects.new("PreviewCam", bpy.data.cameras.new("PreviewCam"))
        sc.collection.objects.link(cam)
        cam.location = VIEWS[a.view]
        cam.rotation_euler = (Vector((0, 0, 2.5)) - Vector(VIEWS[a.view])).to_track_quat("-Z", "Y").to_euler()
        cam.data.lens = 28
        sc.camera = cam
        for name in ("Haze", "Ceiling"):
            if name in bpy.data.objects:
                bpy.data.objects[name].hide_render = True
        sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 60.0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sc.render.filepath = os.path.abspath(a.out)
    sc.render.use_file_extension = False
    bpy.ops.render.render(write_still=True)
    print("PREVIEW_OK", a.out, flush=True)


main()
