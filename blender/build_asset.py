"""Build the gray FLIPSCREEN asset (M2, gray-shaded first).

    blender -b --factory-startup --python blender/build_asset.py -- \
        [--out assets/flipscreen.blend] [--leaves 120] [--content content/00000.png]

Every dimension comes from kinematics.device.SPEC (F4). Leaves are children of
the "Drum" empty: the drum turns (rotation X = device angle) and each leaf's
local X rotation is its lean. A leaf's mesh: X across the 2.4 m width, Z along
the 1.35 m radial height, forward (image) face toward local -Y. Shape keys
"Bow" (quadratic) and "Whip" (cubic) bend the tip toward +Y (the back).
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bpy_common import REPO, script_args  # noqa: E402

import bmesh  # noqa: E402
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

from kinematics.device import SPEC  # noqa: E402

LEAF_NX, LEAF_NZ = 8, 24
STROBE_SPREAD_DEG = 40.0


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "assets", "flipscreen.blend"))
    ap.add_argument("--leaves", type=int, default=SPEC.leaf_count, help="build leaf ids 0..N-1")
    ap.add_argument("--content", default=os.path.join(REPO, "content", "00000.png"))
    return ap.parse_args(script_args())


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.render.fps = 30
    sc.unit_settings.system = "METRIC"
    return sc


def coll(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(c)
    return c


def mat(name, color, rough=0.5, metal=0.0, emission=None, strength=0.0):
    m = bpy.data.materials.new(name)
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1)
        bsdf.inputs["Emission Strength"].default_value = strength
    return m


def box(name, size, loc, col, material, rot=None):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.location = loc
    if rot is not None:
        ob.rotation_euler = rot
    me.materials.append(material)
    col.objects.link(ob)
    return ob


def leaf_material(i, image):
    m = bpy.data.materials.new(f"LeafMat.{i:03d}")
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.25
    bsdf.inputs["Coat Weight"].default_value = 0.3
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.name = "Content"
    tex.image = image
    tex.interpolation = "Linear"
    tex.extension = "CLIP"
    iu = tex.image_user
    iu.frame_start = 1
    iu.frame_duration = 1_000_000  # no clamp before the offset (probed in M0)
    iu.use_auto_refresh = True
    ink = nt.nodes.new("ShaderNodeValue")
    ink.name = "Ink"
    ink.outputs[0].default_value = 1.0
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (0.92, 0.92, 0.9, 1)  # blank whiteboard
    nt.links.new(ink.outputs[0], mix.inputs["Factor"])
    nt.links.new(tex.outputs["Color"], mix.inputs["B"])
    # image only on the forward face (normal toward local -Y)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    back = nt.nodes.new("ShaderNodeMix")
    back.data_type = "RGBA"
    nt.links.new(geo.outputs["Backfacing"], back.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], back.inputs["A"])
    back.inputs["B"].default_value = (0.85, 0.85, 0.83, 1)
    nt.links.new(back.outputs["Result"], bsdf.inputs["Base Color"])
    return m


def leaf_mesh(i):
    W, H = SPEC.leaf_width_m, SPEC.leaf_height_m
    me = bpy.data.meshes.new(f"LeafMesh.{i:03d}")
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    grid = [[bm.verts.new((-W / 2 + W * a / LEAF_NX, 0.0, H * b / LEAF_NZ)) for b in range(LEAF_NZ + 1)]
            for a in range(LEAF_NX + 1)]
    for a in range(LEAF_NX):
        for b in range(LEAF_NZ):
            # winding so the face normal points to -Y (the forward, image face)
            f = bm.faces.new((grid[a][b], grid[a + 1][b], grid[a + 1][b + 1], grid[a][b + 1]))
            for lp in f.loops:
                x, _, z = lp.vert.co
                lp[uv].uv = ((x + W / 2) / W, z / H)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        assert p.normal.y < 0, "leaf face must point to -Y"
    return me


def add_shape_keys(ob):
    H = SPEC.leaf_height_m
    ob.shape_key_add(name="Basis")
    for name, amp, power in (("Bow", SPEC.bow_tip_m, 2), ("Whip", SPEC.whip_tip_m, 3)):
        k = ob.shape_key_add(name=name)
        k.slider_min, k.slider_max = -1.0, 1.0
        for v, d in zip(ob.data.vertices, k.data):
            z = v.co.z / H
            d.co = v.co + Vector((0.0, amp * z ** power, 0.0))


def build_leaves(col, drum, n, image):
    for i in range(n):
        me = leaf_mesh(i)
        ob = bpy.data.objects.new(f"Leaf.{i:03d}", me)
        col.objects.link(ob)
        ob.parent = drum
        phi0 = SPEC.aperture_world_deg - float(SPEC.pitch_deg) * i  # drum-local root angle
        r = SPEC.hub_radius_m
        ob.location = (0.0, r * math.cos(math.radians(phi0)), r * math.sin(math.radians(phi0)))
        ob.rotation_euler = (math.radians(phi0 - 90.0 + SPEC.pack_lean_deg), 0.0, 0.0)
        ob["leaf_id"] = i
        ob["phi0_deg"] = phi0
        add_shape_keys(ob)
        sol = ob.modifiers.new("Thickness", "SOLIDIFY")
        sol.thickness = SPEC.leaf_thickness_m
        sol.offset = 0.0
        me.materials.append(leaf_material(i, image))
        ob.cycles.use_motion_blur = True
        ob.cycles.use_deform_motion = True
        ob.cycles.motion_steps = 3  # 2^(3-1) steps each side: 9 time samples
        ob.lightgroup = ""


def build_drum(col, steel, dark):
    zc = SPEC.drum_center_z_m
    drum = bpy.data.objects.new("Drum", None)
    drum.location = (0.0, 0.0, zc)
    drum.empty_display_type = "CIRCLE"
    col.objects.link(drum)
    drum.cycles.motion_steps = 3
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=SPEC.hub_radius_m - 0.03,
                                        depth=SPEC.leaf_width_m + 0.2, location=(0, 0, zc),
                                        rotation=(0, math.radians(90), 0))
    hub = bpy.context.object
    hub.name = "Hub"
    hub.data.materials.append(steel)
    for c in hub.users_collection:
        c.objects.unlink(hub)
    col.objects.link(hub)
    hub.parent = drum
    hub.matrix_parent_inverse = drum.matrix_world.inverted()
    # axle and side bearings, A-frame uprights, base
    W = SPEC.machine_width_m
    for sx in (-1, 1):
        for sy in (-1, 1):
            beam(f"Upright.{sx:+d}{sy:+d}", (sx * W / 2, sy * 1.7, 0.25), (sx * W / 2, sy * 0.12, zc), 0.18, col, dark)
        box(f"Bearing.{sx:+d}", (0.3, 0.45, 0.45), (sx * W / 2, 0, zc), col, steel)
    box("Axle", (W + 0.4, 0.16, 0.16), (0, 0, zc), col, steel)
    box("Base", (W + 0.8, 5.4, 0.25), (0, 0, 0.125), col, dark)
    # top beam of the 5 m frame
    for sx in (-1, 1):
        box(f"Column.{sx:+d}", (0.2, 0.2, SPEC.frame_height_m), (sx * (W / 2 + 0.35), -2.4, SPEC.frame_height_m / 2), col, dark)
        box(f"ColumnB.{sx:+d}", (0.2, 0.2, SPEC.frame_height_m), (sx * (W / 2 + 0.35), 2.4, SPEC.frame_height_m / 2), col, dark)
    box("TopBeam.f", (W + 1.0, 0.2, 0.2), (0, -2.4, SPEC.frame_height_m), col, dark)
    box("TopBeam.b", (W + 1.0, 0.2, 0.2), (0, 2.4, SPEC.frame_height_m), col, dark)
    return drum


def beam(name, p0, p1, t, col, material):
    """A square beam of side t from p0 to p1 in a plane of constant x."""
    (x, y0, z0), (_, y1, z1) = p0, p1
    L = math.hypot(y1 - y0, z1 - z0)
    return box(name, (t, L, t), (x, (y0 + y1) / 2, (z0 + z1) / 2), col, material,
               rot=(math.atan2(z1 - z0, y1 - y0), 0, 0))


def seg_box(name, seg, half_t, x_extent, col, material):
    (y0, z0), (y1, z1) = seg
    L = max(math.hypot(y1 - y0, z1 - z0), 0.02)
    ang = math.atan2(z1 - z0, y1 - y0)
    lo, hi = x_extent
    return box(name, (hi - lo, L, 2 * half_t), ((lo + hi) / 2, (y0 + y1) / 2, (z0 + z1) / 2), col, material,
               rot=(ang, 0, 0))


def build_fixtures(col, steel, dark, black):
    obs = {}
    for fx in SPEC.fixtures():
        m = black if fx.name.startswith("proscenium") else (dark if fx.name == "jet_array" else steel)
        for k, seg in enumerate(fx.segments):
            obs[fx.name] = seg_box(f"FX.{fx.name}.{k}", seg, fx.half_thickness, fx.x_extent, col, m)
    # proscenium side posts
    cz = SPEC.screen_center()[2]
    h = SPEC.leaf_height_m / 2 + 0.35
    for sx in (-1, 1):
        box(f"FX.proscenium_side.{sx:+d}", (0.35, 0.06, 2 * h), (sx * (SPEC.leaf_width_m / 2 + 0.175), SPEC.proscenium_y_m, cz),
            col, black)
    # IR cure bar glows (WORK group): keyed by the shot builder
    ir = obs["ir_bar"]
    ir.data.materials[0] = mat("IRBar", (0.1, 0.02, 0.02), emission=(1.0, 0.15, 0.05), strength=0.0)
    ir.lightgroup = "WORK"
    # re-cock rails: arcs at the leaf edges, outside the image width
    for name, C, span in SPEC.rails:
        r = SPEC.hub_radius_m + 0.85 * SPEC.leaf_height_m
        for sx in (-1, 1):
            cu = bpy.data.curves.new(f"Rail.{name}.{sx:+d}", "CURVE")
            cu.dimensions = "3D"
            cu.bevel_depth = 0.02
            sp = cu.splines.new("POLY")
            n = 32
            sp.points.add(n - 1)
            for k in range(n):
                phi = math.radians(SPEC.world_deg(C - span / 2 + span * k / (n - 1)))
                sp.points[k].co = (sx * (SPEC.leaf_width_m / 2 + 0.06), r * math.cos(phi),
                                   SPEC.drum_center_z_m + r * math.sin(phi), 1)
            ob = bpy.data.objects.new(f"Rail.{name}.{sx:+d}", cu)
            cu.materials.append(steel)
            col.objects.link(ob)
    return obs


def build_strobe(col):
    """Xenon bars at the aperture: two vertical area lights flanking the screen,
    STROBE light group. Strength 1 = the calibrated synced flash (set in M0/M4)."""
    _, cy, cz = SPEC.screen_center()
    bar_m = mat("XenonBar", (0.9, 0.9, 1.0), emission=(0.85, 0.9, 1.0), strength=0.0)
    for sx in (-1, 1):
        ld = bpy.data.lights.new(f"Strobe.{sx:+d}", "AREA")
        ld.shape = "RECTANGLE"
        ld.size, ld.size_y = 0.06, SPEC.leaf_height_m
        ld.energy = 120.0  # rough until the M0/M4 calibration (one synced flash = correct screen exposure)
        ld.color = (0.85, 0.9, 1.0)
        ob = bpy.data.objects.new(f"Strobe.{sx:+d}", ld)
        pos = Vector((sx * (SPEC.leaf_width_m / 2 + 0.25), cy - 0.9, cz))
        ob.location = pos
        d = Vector((sx * 0.4, cy, cz)) - pos
        ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        ld.spread = math.radians(STROBE_SPREAD_DEG)  # keep the flash on the screen, not the hall
        ob.lightgroup = "STROBE"
        col.objects.link(ob)
        # the xenon tube's housing sits behind the emitting face, never around it
        back = pos - d.normalized() * 0.06
        # sized in the light's frame: X across the tube, Y along it (the light's
        # size_y), Z along the beam, where it stays thin
        bar = box(f"StrobeBar.{sx:+d}", (0.05, SPEC.leaf_height_m, 0.05), back, col, bar_m,
                  rot=ob.rotation_euler.copy())
        bar.lightgroup = "STROBE"


def build_hall(col, concrete):
    box("Floor", (40, 40, 0.1), (0, 0, -0.05), col, concrete)
    box("BackWall", (40, 0.3, 12), (0, 14, 6), col, concrete)
    box("LeftWall", (0.3, 40, 12), (-14, 0, 6), col, concrete)
    box("RightWall", (0.3, 40, 12), (14, 0, 6), col, concrete)
    box("Ceiling", (40, 40, 0.3), (0, 0, 12), col, concrete)
    # sodium/LED practicals (WORK group), always on, dim
    for k, (x, y) in enumerate([(-8, -6), (8, -6), (-8, 6), (8, 6), (0, -10)]):
        ld = bpy.data.lights.new(f"Work.{k}", "AREA")
        ld.size = 1.2
        ld.energy = 600.0
        ld.color = (1.0, 0.72, 0.42)
        ob = bpy.data.objects.new(f"Work.{k}", ld)
        ob.location = (x, y, 10.5)
        ob.lightgroup = "WORK"
        col.objects.link(ob)
    # homogeneous haze volume
    haze = box("Haze", (27, 27, 11.5), (0, 0, 5.9), col, haze_material())
    haze.visible_shadow = False


def haze_material():
    m = bpy.data.materials.new("Haze")
    nt = m.node_tree
    nt.nodes.clear()
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Density"].default_value = 0.012
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    return m


def setup_scene(sc):
    vl = sc.view_layers[0]
    for name in ("STROBE", "WORK"):
        if name not in vl.lightgroups:
            vl.lightgroups.add(name=name)
    vl.cycles.denoising_store_passes = True
    world = bpy.data.worlds.new("World")
    world.color = (0, 0, 0)
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.002, 0.002, 0.003, 1)
    sc.world = world
    world.lightgroup = "WORK"
    c = sc.cycles
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.02
    c.samples = 256
    c.max_bounces = 8
    c.volume_step_rate = 1.0
    c.use_denoising = False  # light-group passes are denoised in comp (F5)
    sc.render.use_persistent_data = True
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "AgX"
    sc.render.motion_blur_position = "START"
    sc.cycles.rolling_shutter_type = "TOP"
    im = sc.render.image_settings
    im.media_type = "MULTI_LAYER_IMAGE"
    im.exr_codec = "DWAA"
    im.color_depth = "16"
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = 36.0
    cam.data.clip_start = 0.02
    cam.data.clip_end = 200.0
    sc.collection.objects.link(cam)
    sc.camera = cam


def main():
    a = parse()
    sc = reset()
    machine = coll("FLIPSCREEN")
    leaves = coll("Leaves", machine)
    hall = coll("Hall")
    steel = mat("Steel", (0.55, 0.56, 0.58), rough=0.35, metal=1.0)
    dark = mat("DarkPaint", (0.05, 0.05, 0.055), rough=0.6)
    black = mat("BlackFlock", (0.01, 0.01, 0.01), rough=0.95)
    concrete = mat("Concrete", (0.18, 0.18, 0.17), rough=0.9)
    image = bpy.data.images.load(os.path.abspath(a.content), check_existing=True)
    image.source = "SEQUENCE"
    image.name = "Content"
    drum = build_drum(machine, steel, dark)
    build_leaves(leaves, drum, a.leaves, image)
    build_fixtures(machine, steel, dark, black)
    build_strobe(machine)
    build_hall(hall, concrete)
    setup_scene(sc)
    sc["leaf_count_built"] = a.leaves
    sc["spec_ticker"] = SPEC.ticker()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.out), relative_remap=False)
    print(f"ASSET_OK {a.out} leaves={a.leaves}")


if __name__ == "__main__":
    main()
