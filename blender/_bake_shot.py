"""Blender side of build_shots.py: key the rig for one shot, save the shot file.

    blender -b --factory-startup assets/flipscreen.blend --python blender/_bake_shot.py -- PLAN.json OUT.blend BAKE_ID
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bpy_common import CONSTANT, script_args, set_fcurve  # noqa: E402

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix  # noqa: E402

from kinematics.device import SPEC  # noqa: E402
from kinematics.leaf import BLANK, SNAPPING, WIPING, content_frame, profile, source_frame  # noqa: E402

IR_STRENGTH = 40.0


def main():
    plan_path, out_path, bake_id = script_args()[:3]
    plan = json.load(open(plan_path))
    sc = bpy.context.scene
    frames = plan["frames"]
    sc.frame_start, sc.frame_end = frames[0], frames[-1]
    sc.render.resolution_x, sc.render.resolution_y = plan["resolution"]
    sc.render.resolution_percentage = 100
    if plan["engine"] == "EEVEE":
        sc.render.engine = "BLENDER_EEVEE"
    else:
        sc.render.engine = "CYCLES"
    if plan["samples"]:
        sc.cycles.samples = plan["samples"]
        sc.eevee.taa_render_samples = plan["samples"]
    if len(plan["playlist"]) != 1:
        raise SystemExit("gray rig supports a single content clip; playlists come with M3")

    u = np.array(plan["key_u"])
    tau = np.array(plan["key_tau"])

    # drum: world root angle of leaf i = aperture_world - pitch*i + deg_per_s*tau
    drum = bpy.data.objects["Drum"]
    set_fcurve(drum, "rotation_euler", u, np.radians(float(SPEC.deg_per_s) * tau), index=0)

    leaves = sorted((o for o in bpy.data.objects if o.name.startswith("Leaf.")), key=lambda o: o["leaf_id"])
    leaves = [o for o in leaves if o["leaf_id"] < plan["leaves"]]
    if len(leaves) != plan["leaves"]:
        raise SystemExit(f"asset has {len(leaves)} leaves, the plan needs {plan['leaves']}: rebuild the asset")
    ftau = np.array(plan["frame_tau"])
    f_arr = np.array(frames, dtype=float)
    ir_on = np.zeros_like(u)
    for ob in leaves:
        i = ob["leaf_id"]
        alpha = float(SPEC.deg_per_s) * tau - float(SPEC.pitch_deg) * i
        p = profile(alpha)
        set_fcurve(ob, "rotation_euler", u, np.radians(ob["phi0_deg"] - 90.0 + p.lean), index=0)
        key = ob.data.shape_keys
        set_fcurve(key, 'key_blocks["Bow"].value', u, p.bow, action_name=f"{ob.name}_keys")
        set_fcurve(key, 'key_blocks["Whip"].value', u, p.whip, action_name=f"{ob.name}_keys")
        ink = np.where(p.ink == BLANK, 0.0, np.where(p.ink == WIPING, 1.0 - p.wipe_progress, 1.0))
        nt = ob.data.materials[0].node_tree
        set_fcurve(nt, 'nodes["Ink"].outputs[0].default_value', u, ink, action_name=f"{ob.name}_mat")
        # content: file index per frame (scene frame + offset = file number, probed)
        cf = content_frame(ftau, np.full(len(frames), i))
        files = np.array([source_frame(int(c), plan["playlist"])[1] if c >= 0 else 0 for c in cf])
        set_fcurve(nt, 'nodes["Content"].image_user.frame_offset', f_arr, files - f_arr,
                   interp=CONSTANT, action_name=f"{ob.name}_mat")
        ir_on = np.maximum(ir_on, ((p.station == "print") & (p.bend_state == SNAPPING)).astype(float))

    ir = bpy.data.objects.get("FX.ir_bar.0")
    if ir is not None:
        nt = ir.data.materials[0].node_tree
        set_fcurve(nt, 'nodes["Principled BSDF"].inputs["Emission Strength"].default_value', u,
                   ir_on * IR_STRENGTH, action_name="IRBar_mat")

    cam = sc.camera
    cf_frames = np.array([c["frame"] for c in plan["camera"]], dtype=float)
    locs = np.array([c["pos"] for c in plan["camera"]])
    eul = []
    prev = None
    for c in plan["camera"]:
        R = Matrix(c["R"])
        e = R.to_euler("XYZ", prev) if prev is not None else R.to_euler("XYZ")
        eul.append(tuple(e))
        prev = e
    eul = np.array(eul)
    for k in range(3):
        set_fcurve(cam, "location", cf_frames, locs[:, k], index=k)
        set_fcurve(cam, "rotation_euler", cf_frames, eul[:, k], index=k)
    set_fcurve(cam.data, "lens", cf_frames, np.array([c["lens"] for c in plan["camera"]]))

    sc["shot"] = plan["shot"]
    sc["bake_id"] = bake_id
    sc["leaves_baked"] = len(leaves)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out_path), relative_remap=False)
    print(f"BAKE_OK {plan['shot']} leaves={len(leaves)} keys={len(u)}")


main()
