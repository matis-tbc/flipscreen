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
import json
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

DENSE_KEYS = 16
DENSE_ABOVE_SCALE = 0.135  # snap shorter than 4 film frames -> 16 keys/frame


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


def check_content_span(cfg, curve) -> int:
    """Max content frame any leaf shows in the film, asserted inside the source."""
    t_end = float(curve.device_time(curve.end_frame)) + float(SPEC.period_s)
    kmax = int(content_frame(np.full(SPEC.leaf_count, t_end), np.arange(SPEC.leaf_count)).max())
    n = playlist_length(cfg["content"]["playlist"])
    if kmax >= n:
        raise SystemExit(f"content overrun: film needs content frame {kmax}, source has {n}")
    return kmax


def shot_plan(cam: CameraTiming, shot, frames, args) -> dict:
    curve = cam.curve
    key_u, key_tau, key_frame = [], [], []
    for f in frames:
        n = DENSE_KEYS if float(curve.time_scale(f)) > DENSE_ABOVE_SCALE else 1
        for j in range(n):
            key_u.append(f + j / n)
            key_frame.append(f)
    key_u.append(frames[-1] + 1.0)  # closes the last frame's shutter
    key_frame.append(frames[-1])
    for u, f in zip(key_u, key_frame):
        key_tau.append(float(cam.tau(f, min(u, float(curve.end_frame)))))
    cams = []
    for f in list(frames) + [frames[-1] + 1]:
        ff = min(f, frames[-1] + 1)
        pos, target, lens = cam.camera_pose(min(ff, shot.f1 - 1e-6) if ff >= shot.f1 else ff)
        R = cam.look_at(pos, target)
        cams.append({"frame": ff, "pos": pos.tolist(), "R": R.tolist(), "lens": lens})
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
    built = []
    for shot in cam.shots:
        if want and shot.id not in want:
            continue
        frames = [f for f in range(max(shot.f0, lo), min(shot.f1, hi))]
        if not frames:
            continue
        meta = Path(args.meta) / shot.id
        meta.mkdir(parents=True, exist_ok=True)
        for f in frames:
            (meta / f"{f:04d}.json").write_text(dump_sidecar(cam.sidecar(f)))
        plan = shot_plan(cam, shot, frames, args)
        plan_path = Path(args.out) / f"{shot.id}.plan.json"
        plan_path.write_text(json.dumps(plan))
        out_blend = Path(args.out) / f"{shot.id}.blend"
        print(f"{shot.id}: {len(frames)} frames, {len(plan['key_u'])} keys, sidecars -> {meta}")
        if not args.no_blender:
            cmd = [args.blender, "-b", "--factory-startup", args.asset, "--python",
                   str(REPO / "blender" / "_bake_shot.py"), "--", str(plan_path), str(out_blend)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0 or "BAKE_OK" not in r.stdout:
                sys.stderr.write(r.stdout[-4000:] + r.stderr[-4000:])
                raise SystemExit(f"bake failed for {shot.id}")
        built.append(shot.id)
    print(f"BUILD_OK shots={','.join(built)} max_content_frame={kmax}")
    return built


if __name__ == "__main__":
    main()
