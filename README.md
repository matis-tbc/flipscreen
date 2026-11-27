# FLIPSCREEN

A 75 s photoreal product film for a fictional rotary flipbook "screen", built
entirely by scripts. Design: `docs/designs/flipscreen-demo-film.md`.

## Setup

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Blender 5.3 and ffmpeg 7.1 must be on PATH.

## Scripts

- `scripts/make_test_clip.sh`: writes the M0/M1 test clip to `content/`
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
  composite, per-pass denoise, PNG to `renders/png/`.

## Tests

```
.venv/bin/pytest                 # bpy-free tests
.venv/bin/pytest -m blender      # headless Blender smoke test
```
