"""Build what is missing, bake a slice of a shot and open it in the Blender GUI.

    python scripts/open_scene.py --shot s02 [--frame 400] [--span 60] [--leaves 120]
        [--render-preview] [--no-gui]

Steps:
  1. content/ test clip, only if it is missing (scripts/make_test_clip.py)
  2. shots/preview/flipscreen.blend, a preview copy of the asset (built if
     missing or with --rebuild; the production assets/flipscreen.blend is never touched)
  3. shots/preview/sNN.blend     (blender/build_shots.py, frames around --frame)
  4. opens Blender on that file at --frame, looking through the shot camera
     (non-blocking), and with --render-preview writes a PNG to renders/preview/.

Everything this script writes goes to shots/preview, renders/meta_preview and
renders/preview, so it never touches the asset, shot files, sidecars or content
a render queue may be using. Blender is found on
PATH or via the BLENDER environment variable.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import yaml  # noqa: E402

GUI_SETUP = """
import bpy
sc = bpy.context.scene
sc.frame_set({frame})
for win in bpy.context.window_manager.windows:
    for area in win.screen.areas:
        if area.type == 'VIEW_3D':
            for sp in area.spaces:
                if sp.type == 'VIEW_3D':
                    sp.region_3d.view_perspective = 'CAMERA'
                    sp.shading.type = 'MATERIAL'
print('FLIPSCREEN scene open at frame {frame}')
"""


def blender_exe() -> str:
    exe = os.environ.get("BLENDER", "blender")
    if not shutil.which(exe):
        raise SystemExit("Blender not found: add it to PATH or set BLENDER to blender(.exe)")
    return exe


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=REPO)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot", default="s02")
    ap.add_argument("--frame", type=int, default=None, help="film frame (default: middle of the shot)")
    ap.add_argument("--span", type=int, default=60, help="frames to bake around --frame")
    ap.add_argument("--leaves", type=int, default=120)
    ap.add_argument("--rebuild", action="store_true", help="rebuild the preview asset copy")
    ap.add_argument("--render-preview", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-gui", action="store_true")
    a = ap.parse_args(argv)
    exe = blender_exe()
    py = sys.executable
    cfg = yaml.safe_load((REPO / "shots.yaml").read_text())
    shot = next((s for s in cfg["shots"] if s["id"] == a.shot), None)
    if shot is None:
        raise SystemExit(f"no shot {a.shot}; shots: {[s['id'] for s in cfg['shots']]}")
    f0, f1 = shot["frames"]
    frame = a.frame if a.frame is not None else (f0 + f1) // 2
    if not f0 <= frame < f1:
        raise SystemExit(f"frame {frame} is outside {a.shot} ({f0}-{f1 - 1})")
    lo = max(f0, frame - a.span // 2)
    hi = min(f1, lo + a.span)

    if not (REPO / "content" / "00000.png").is_file():
        run([py, REPO / "scripts" / "make_test_clip.py"])
    asset = REPO / "shots" / "preview" / "flipscreen.blend"
    if a.rebuild or not asset.is_file():
        run([exe, "-b", "--factory-startup", "--python-exit-code", "1", "--python",
             REPO / "blender" / "build_asset.py", "--", "--out", asset, "--leaves", a.leaves])
    out = REPO / "shots" / "preview"
    blend = out / f"{a.shot}.blend"
    run([py, REPO / "blender" / "build_shots.py", "--shots", a.shot, "--frames", f"{lo}:{hi}",
         "--asset", asset, "--leaves", a.leaves, "--out", out, "--meta", REPO / "renders" / "meta_preview"])
    if a.render_preview:
        png = REPO / "renders" / "preview" / f"{a.shot}_{frame:04d}.png"
        run([exe, "-b", blend, "--python-exit-code", "1", "--python", REPO / "scripts" / "preview_render.py",
             "--", "--frame", frame, "--out", png, "--device", a.device])
        print(f"PREVIEW {png}")
    if not a.no_gui:
        subprocess.Popen([exe, str(blend), "--python-expr", GUI_SETUP.format(frame=frame)], cwd=REPO)
        print(f"Opened {blend} at frame {frame} in Blender (camera view).")


if __name__ == "__main__":
    main()
