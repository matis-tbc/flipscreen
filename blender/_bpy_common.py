"""Helpers shared by the Blender-side scripts (run inside Blender's Python)."""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import bpy  # noqa: E402
import numpy as np  # noqa: E402

LINEAR = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
CONSTANT = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["CONSTANT"].value


def script_args():
    argv = sys.argv
    return argv[argv.index("--") + 1:] if "--" in argv else []


def ensure_action(idb, name):
    idb.animation_data_create()
    act = idb.animation_data.action
    if act is None:
        act = bpy.data.actions.new(name)
        idb.animation_data.action = act
    return act


def set_fcurve(idb, data_path, frames, values, index=0, interp=LINEAR, action_name=None):
    """Replace an F-curve's keys in bulk."""
    act = ensure_action(idb, action_name or f"{idb.name}_act")
    fc = act.fcurve_ensure_for_datablock(idb, data_path, index=index)
    fc.keyframe_points.clear()
    n = len(frames)
    fc.keyframe_points.add(n)
    co = np.empty(2 * n, dtype=np.float32)
    co[0::2] = frames
    co[1::2] = values
    fc.keyframe_points.foreach_set("co", co)
    fc.keyframe_points.foreach_set("interpolation", np.full(n, interp, dtype=np.int32))
    fc.update()
    return fc


def lightgroup_objects(name):
    return [o for o in bpy.data.objects if getattr(o, "lightgroup", "") == name]
