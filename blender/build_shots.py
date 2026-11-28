"""Build shot files from shots.yaml (run with the project .venv Python).

    .venv/bin/python blender/build_shots.py [--shots s02,s04] [--frames A:B] \
        [--asset assets/flipscreen.blend] [--leaves 120]

For every selected frame it writes the per-frame sidecar renders/meta/sNN/####.json
(camera timing, flashes, masks, STROBE borders: all from kinematics/camera.py),
then hands Blender a bake plan: the film times to key and the device time tau
the rig shows at each. Blender (blender/_bake_shot.py) evaluates the kinematics
at those taus, keys drum, leaves, shape keys, content offsets and camera, and
saves shots/sNN.blend.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from kinematics.camera import CameraTiming, dump_sidecar  # noqa: E402
from kinematics.device import SPEC  # noqa: E402
from kinematics.leaf import content_frame, playlist_length  # noqa: E402
from kinematics.timing import TimeCurve  # noqa: E402

sys.path.insert(0, str(REPO / "blender"))
from render_queue import replace_retry  # noqa: E402

# Bake keys are linear between samples; keep them at most this far apart in device
# time so an 18 ms snap gets >= 8 keys (no kinks cut at the landing).
MAX_KEY_GAP_MS = 2.1


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "shots.yaml"))
    ap.add_argument("--shots", default="", help="comma list of shot ids (default all)")
    ap.add_argument("--frames", default="", help="A:B film frame range [A, B) to restrict to")
    ap.add_argument("--asset", default=str(REPO / "assets" / "flipscreen.blend"))
    ap.add_argument("--leaves", type=int, default=SPEC.leaf_count)
    ap.add_argument("--out", default=str(REPO / "shots"))
    ap.add_argument("--meta", default=str(REPO / "renders" / "meta"))
    ap.add_argument("--resolution", default="", help="WxH override (sidecars and blend)")
    ap.add_argument("--samples", type=int, default=0, help="override Cycles max samples")
    ap.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    ap.add_argument("--no-blender", action="store_true", help="write sidecars and plans only")
    return ap.parse_args(argv)


# Everything besides the plan and the asset that decides a baked shot's pixels.
BAKE_CODE = ["kinematics/*.py", "blender/_bake_shot.py", "blender/_bpy_common.py"]


def bake_inputs_digest(blender_version: str, content_dir: Path | None = None) -> str:
    """Digest of the bake code, the content frames and the Blender version, so a
    change to any of them makes every earlier render of the shot stale."""
    h = hashlib.sha256(blender_version.encode())
    for pattern in BAKE_CODE:
        for f in sorted(REPO.glob(pattern)):
            h.update(f.relative_to(REPO).as_posix().encode())
            h.update(f.read_bytes())
    content = content_dir or REPO / "content"
    for f in sorted(content.glob("*.png")):
        st = f.stat()  # size + mtime: a regenerated clip counts as new content
        h.update(f"{f.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


def blender_version(exe: str) -> str:
    """'Blender 5.3.0' from `blender --version`; refuse anything but 5.3.x."""
    try:
        r = subprocess.run([exe, "--version"], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise SystemExit(f"cannot run Blender ({exe}): {e}")
    first = next((ln.strip() for ln in r.stdout.splitlines() if ln.startswith("Blender ")), "")
    if not first.startswith("Blender 5.3"):
        raise SystemExit(f"FLIPSCREEN needs Blender 5.3.x, found {first or 'nothing'} at {exe}")
    return first


def check_content_span(cfg, curve) -> int:
    """Max content frame any leaf shows in the film, asserted inside the source."""
    t_end = float(curve.device_time(curve.end_frame)) + float(SPEC.period_s)
    kmax = int(content_frame(np.full(SPEC.leaf_count, t_end), np.arange(SPEC.leaf_count)).max())
    n = playlist_length(cfg["content"]["playlist"])
    if kmax >= n:
        raise SystemExit(f"content overrun: film needs content frame {kmax}, source has {n}")
    return kmax


def shot_plan(cam: CameraTiming, shot, frames, args, sidecars: dict) -> dict:
    curve = cam.curve
    keys = {}  # film time -> frame whose camera phase applies
    for f in frames:
        span_ms = (float(cam.tau(f, float(f) + 1.0)) - float(cam.tau(f, float(f)))) * 1000.0
        n = max(1, math.ceil(span_ms / (0.95 * MAX_KEY_GAP_MS)))
        for j in range(n):
            keys[round(f + j / n, 12)] = f
        # exact keys at every instant a render samples on its own (strobe
        # instants, synced single instants): no interpolated poses there
        sc = sidecars[f]
        extra = [s["film_time"] for s in sc["strobes"] if s.get("film_time") is not None]
        if sc.get("instant_film_time") is not None:
            extra.append(sc["instant_film_time"])
        for u in extra:
            keys[round(u, 12)] = f
    keys[round(frames[-1] + 1.0, 12)] = frames[-1]  # closes the last frame's shutter
    key_u = sorted(keys)
    key_tau = [float(cam.tau(keys[u], min(u, float(curve.end_frame)))) for u in key_u]
    cams = []
    for f in list(frames) + [frames[-1] + 1]:
        pos, target, lens = cam.camera_pose(min(f, shot.f1 - 1e-6))
        R = cam.look_at(pos, target)
        cams.append({"frame": f, "pos": pos.tolist(), "R": R.tolist(), "lens": lens})
    return {
        "shot": shot.id,
        "engine": shot.engine,
        "frames": list(frames),
        "key_u": key_u,
        "key_tau": key_tau,
        "frame_tau": [float(cam.tau(f, float(f))) for f in frames],
        "camera": cams,
        "leaves": args.leaves,
        "playlist": cam.cfg["content"]["playlist"],
        "resolution": [cam.width, cam.height],
        "samples": args.samples,
    }


def main(argv=None):
    args = parse(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.resolution:
        w, h = (int(x) for x in args.resolution.lower().split("x"))
        cfg["resolution"] = [w, h]
    curve = TimeCurve.from_config(cfg)
    kmax = check_content_span(cfg, curve)
    cam = CameraTiming(cfg, curve)
    want = set(filter(None, args.shots.split(",")))
    lo, hi = (int(x) for x in args.frames.split(":")) if args.frames else (0, cam.n_frames)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    bversion = None if args.no_blender else blender_version(args.blender)
    built = []
    for shot in cam.shots:
        if want and shot.id not in want:
            continue
        frames = [f for f in range(max(shot.f0, lo), min(shot.f1, hi))]
        if not frames:
            continue
        meta = Path(args.meta) / shot.id
        sidecars = {f: cam.sidecar(f) for f in frames}
        plan = shot_plan(cam, shot, frames, args, sidecars)
        plan_text = json.dumps(plan)
        plan_path = Path(args.out) / f"{shot.id}.plan.json"
        plan_path.write_text(plan_text)
        out_blend = Path(args.out) / f"{shot.id}.blend"
        bake_record = Path(args.out) / f"{shot.id}.bake.json"
        # any re-plan invalidates the old record: its sidecars are about to change
        bake_record.unlink(missing_ok=True)
        print(f"{shot.id}: {len(frames)} frames, {len(plan['key_u'])} keys, sidecars -> {meta}")
        if not args.no_blender:
            if not Path(args.asset).is_file():
                raise SystemExit(f"no asset at {args.asset}: build the asset first "
                                 "(blender -b --factory-startup --python blender/build_asset.py)")
            asset_sha = hashlib.sha256(Path(args.asset).read_bytes()).hexdigest()
            bake_id = hashlib.sha256((plan_text + asset_sha + bake_inputs_digest(bversion)).encode()).hexdigest()[:16]
            cmd = [args.blender, "-b", "--factory-startup", args.asset, "--python-exit-code", "1", "--python",
                   str(REPO / "blender" / "_bake_shot.py"), "--", str(plan_path), str(out_blend), bake_id]
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if r.returncode != 0 or "BAKE_OK" not in r.stdout:
                sys.stderr.write(r.stdout[-4000:] + r.stderr[-4000:])
                raise SystemExit(f"bake failed for {shot.id}")
        # sidecars land only after a successful bake, atomically per file
        meta.mkdir(parents=True, exist_ok=True)
        for old in meta.glob("*.json"):  # frames no longer in this shot (a moved cut)
            if not (old.stem.isdigit() and shot.f0 <= int(old.stem) < shot.f1):
                old.unlink()
        for f in frames:
            tmp = meta / f".{f:04d}.json.tmp"
            tmp.write_text(dump_sidecar(sidecars[f]))
            replace_retry(tmp, meta / f"{f:04d}.json")
        if not args.no_blender:
            bake_record.write_text(json.dumps({"bake_id": bake_id, "shot": shot.id,
                                               "frames": [frames[0], frames[-1] + 1],
                                               "leaves": args.leaves, "resolution": [cam.width, cam.height],
                                               "blender": bversion}))
        built.append(shot.id)
    print(f"BUILD_OK shots={','.join(built)} max_content_frame={kmax}")
    return built


if __name__ == "__main__":
    main()
