# FLIPSCREEN

A 75 s photoreal product film for a fictional rotary flipbook "screen", built
entirely by scripts. Design: `docs/designs/flipscreen-demo-film.md`.

## Setup

macOS / Linux:
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Windows (PowerShell):
```
winget install BlenderFoundation.Blender --version 5.3.0; winget install Python.Python.3.13; winget install Gyan.FFmpeg
py -3.13 -m venv .venv; .venv\Scripts\python -m pip install -r requirements.txt
```

Blender 5.3 and ffmpeg 7.1 must be on PATH, or set `BLENDER` to the Blender
executable. See `CLAUDE.md` for the full working guide and current state.

## See the scene

```
python scripts/open_scene.py --shot s02 --frame 400
```
Builds whatever is missing (test clip, gray asset), bakes a preview slice of the
shot and opens it in Blender through the shot camera. `--render-preview --no-gui`
writes a PNG to `renders/preview/` instead.

## Scripts

- `scripts/make_test_clip.py` (any OS) or `scripts/make_test_clip.sh`: writes the M0/M1 test clip to `content/`
  (1650 frames, 30 fps, 1280x720 PNG, frame number burned in). `content/NNNNN.png`
  holds content_frame `NNNNN`, starting at 0. `content/` is gitignored.

- `blender -b --factory-startup --python blender/build_asset.py`: builds the gray
  rig to `assets/flipscreen.blend` from `kinematics/device.py` (`--leaves 3` for a toy rig).
- `.venv/bin/python blender/build_shots.py [--shots s02] [--frames A:B]`: writes
  per-frame sidecars to `renders/meta/` and bakes `shots/sNN.blend`.
- `.venv/bin/python blender/render_queue.py --shot s02 [--frames A:B]`: renders in
  50-frame chunks, resumable; `--device auto` picks Metal, OptiX, CUDA, HIP or
  oneAPI, so the same command runs on a Windows/Linux GPU box. caffeinate is
  used on macOS only.
- `blender -b --factory-startup --python blender/comp.py -- --shot s02`: strobe
  composite, per-pass denoise, PNG to `renders/png/`. Refuses frames whose
  renders were made from an older sidecar.
- `scripts/preview_render.py`: quick look render of a baked shot (no comp).

## Tests

```
.venv/bin/pytest                 # bpy-free tests
.venv/bin/pytest -m blender      # headless Blender smoke test
```
