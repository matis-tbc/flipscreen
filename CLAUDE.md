# FLIPSCREEN: instructions for Claude

A 75 s, 1080p30 photoreal product film for a fictional rotary flipbook "screen"
(120 whiteboard leaves on a drum, strobed so a synced camera sees a perfect
screen). Every scene is built by scripts: no manual scene edits.

Read first: `docs/designs/flipscreen-demo-film.md` (approved design, eng review,
and the Implementation notes at the end), then `TODOS.md`.

## State (2026-11-27)

- Done: T1 to T7 from the design doc, the leaf kinematics (M1), the gray rig and
  shot builder (M2, gray stage), and a /review pass whose fixes are in.
- Next: **T8 / M0, the render-cost gate.** Nothing in `scripts/m0/` exists yet.
  M0 renders 10 frames (5 from shot 4 after the ramp, 5 from shot 6 at full
  speed), a 45-minute continuous run, a rolling-shutter calibration render and a
  STROBE crop diff on an s04 or s06 frame, then projects the total against the
  134 h budget. See the Milestones section of the design doc.
- **2026-11-28: M0 ran on the Windows PC and passed; the PC is now the render
  machine** (RTX 3060 Laptop 6 GB, OptiX, Blender 5.3.0). Projection 30.1 h vs
  the 134 h budget; peak GPU memory 2.8 GB. Driver: `scripts/m0/run_m0.py`;
  open items from M0 are in TODOS.md. The Mac (M2 Air, Metal) is for editing
  and previews; it once had a Metal render sit idle for 9+ minutes.
- EXRs are trimmed at render time to the layers comp needs (half, DWAA), about
  25 GB for the film instead of about 100 GB.

## Setup (Windows)

```
winget install BlenderFoundation.Blender --version 5.3.0   # must be 5.3.x; else the 5.3 installer from blender.org
winget install Python.Python.3.13
winget install Gyan.FFmpeg
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

If `blender` is not on PATH, set `BLENDER` to the full path of `blender.exe`
(for example `C:\Program Files\Blender Foundation\Blender 5.3\blender.exe`).
Every script reads it. On Windows use `.venv\Scripts\python` wherever docs say
`.venv/bin/python`.

Generated, gitignored, rebuilt by scripts: `content/` (test clip),
`assets/*.blend`, `shots/`, `renders/`.

## Commands

```
python scripts/make_test_clip.py                   # content/ (1650 numbered frames)
python scripts/open_scene.py --shot s02 --frame 400 # build what's missing, bake a preview slice, open Blender
python scripts/open_scene.py --shot s06 --render-preview --no-gui   # PNG in renders/preview/
blender -b --factory-startup --python blender/build_asset.py        # assets/flipscreen.blend
python blender/build_shots.py --shots s04                           # sidecars + shots/s04.blend
python blender/render_queue.py --shot s04 --frames 825:830 --device OPTIX
blender -b --factory-startup --python blender/comp.py -- --shot s04 --frames 825:830   # add --samples N if the renders used --samples N
.venv\Scripts\pytest                                # bpy-free tests (~5 s)
.venv\Scripts\pytest -m blender                     # headless Blender smoke (~25 s)
```

`--device` takes auto, OPTIX, CUDA, HIP, ONEAPI, METAL or CPU. A named GPU that
is not available makes the worker refuse instead of silently using the CPU.
`build_shots.py` refuses any Blender other than 5.3.x, and a shot baked with one
Blender version will not render with another.

The render queue keeps the machine awake (caffeinate on macOS, the Windows
execution-state API on Windows), holds an OS lock per shot, kills a worker that
prints nothing for `--stall-minutes` (default 45), retries a failed chunk twice,
then moves on and lists the failed frames at the end. Rerun the same command to
resume: complete, current frames are never rendered twice.

## Viewing the scene

`scripts/open_scene.py` opens a baked preview slice of any shot in the Blender
GUI, through the shot camera, at the chosen frame. Preview bakes go to
`shots/preview/` and never touch production shot files.

If a Blender connector (MCP) is set up on this machine: run `open_scene.py`
first, start the connector's server inside that Blender session, then use the
connector to inspect objects, read values and take viewport screenshots. Use it
to LOOK, not to edit: any change to the scene goes into the scripts
(`kinematics/`, `blender/build_asset.py`, `shots.yaml`), then rebuild. A
hand-edited .blend is lost on the next build and breaks the scripted-only rule.

## How the code is laid out

- `kinematics/` is pure Python + numpy (runs in the venv AND inside Blender's
  Python 3.13): `device.py` is the single source of every spec number,
  `timing.py` the film-to-device clock, `leaf.py` every leaf's pose, bend, ink
  and content frame, `camera.py` the single owner of camera timing (shutter,
  rolling shutter, phase, flashes, per-row masks, STROBE border, sidecars).
- `blender/build_shots.py` writes per-frame JSON sidecars plus a bake record and
  bakes `shots/sNN.blend`; `render_queue.py` renders resumably in 50-frame
  chunks; every EXR carries a manifest binding it to its sidecar, bake and
  sample count, so a changed input re-renders instead of mixing; `comp.py`
  composites from sidecars only and refuses anything stale.
- Tests in `tests/`; `tests/fakes.py` has portable stand-in executables.

## Rules

- Keep `pytest` and `pytest -m blender` green; add a failing test before fixing
  a bug.
- Never change spec numbers outside `kinematics/device.py`, or camera timing
  outside `kinematics/camera.py`.
- Never commit generated files or large binaries.
- Ask the owner before spending money (render farm) or starting multi-hour
  renders on a machine they are using.
