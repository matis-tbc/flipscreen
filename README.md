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

## Tests

```
.venv/bin/pytest                 # bpy-free tests
.venv/bin/pytest -m blender      # headless Blender smoke test
```
