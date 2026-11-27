"""Resumable, crash-safe render queue (eng review F6).

    .venv/bin/python blender/render_queue.py --shot s02 [--frames A:B] [--chunk 50]
        [--samples N] [--device auto] [--no-caffeinate] [--dry-run]

One persistent Blender process renders each chunk of up to 50 frames (scene,
BVH and textures stay warm). Every image is written as NAME.exr.part and only
renamed to NAME.exr after Blender has finished writing it and it reads back
with all expected layers. On start, the queue checks every expected output of
every frame (full EXR read + layer list) and re-renders only frames that are
missing, truncated or incomplete; a complete frame is never rendered again.
On macOS the whole run is wrapped in `caffeinate -is` so the laptop cannot sleep.

The per-frame render recipe (shutter, rolling, strobe instants, borders) comes
from the frame's sidecar, written by build_shots.py from kinematics/camera.py.
This module is importable without bpy (the worker and tests use it too).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kinematics.camera import SidecarError, load_sidecar  # noqa: E402

CHUNK = 50
MAIN_LAYERS_CYCLES = ("ViewLayer.Combined", "ViewLayer.Combined_STROBE", "ViewLayer.Combined_WORK",
                      "ViewLayer.Denoising Albedo", "ViewLayer.Denoising Normal")
STROBE_LAYERS = ("ViewLayer.Combined_STROBE", "ViewLayer.Denoising Albedo", "ViewLayer.Denoising Normal")
MAIN_LAYERS_EEVEE = ("ViewLayer.Combined",)


# ---- outputs and validation (bpy-free) --------------------------------------

def expected_outputs(sc: dict, out_dir: Path) -> list:
    """[(path, required layer prefixes, role)] for one frame's sidecar."""
    f = sc["frame"]
    main_layers = MAIN_LAYERS_EEVEE if sc["engine"] == "EEVEE" else MAIN_LAYERS_CYCLES
    out = [(out_dir / f"{f:04d}.exr", main_layers, "main")]
    if sc["method"] == "composite":
        for s in sc["strobes"]:
            out.append((out_dir / f"{f:04d}.{s['source']}.exr", STROBE_LAYERS, s["source"]))
    return out


def exr_layers(path: Path):
    """Channel names of a complete EXR, or None if it can't be fully read."""
    try:
        import OpenEXR
        names = set()
        with OpenEXR.File(str(path)) as x:
            for p in x.parts:
                for k, ch in p.channels.items():
                    _ = ch.pixels  # force the pixel data to decode
                    names.add(k)
        return names
    except Exception:
        return None


def exr_is_valid(path: Path, layers) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    names = exr_layers(path)
    if names is None:
        return False
    return all(any(n == p or n.startswith(p + ".") for n in names) for p in layers)


def finalize(part: Path, final: Path, layers) -> bool:
    """Rename a finished .part to its final name only if it reads back complete."""
    if not exr_is_valid(part, layers):
        return False
    os.replace(part, final)
    return True


def frame_complete(sc: dict, out_dir: Path) -> bool:
    return all(exr_is_valid(p, layers) for p, layers, _ in expected_outputs(sc, out_dir))


def load_frame_sidecars(meta_dir: Path, frames) -> dict:
    out = {}
    for f in frames:
        p = meta_dir / f"{f:04d}.json"
        if not p.is_file():
            raise SidecarError(f"missing sidecar {p}: run build_shots.py first")
        out[f] = load_sidecar(p.read_text(), frame=f)
    return out


def pending_frames(sidecars: dict, out_dir: Path) -> list:
    return [f for f in sorted(sidecars) if not frame_complete(sidecars[f], out_dir)]


def chunks(frames, n=CHUNK):
    """Split frames into runs of at most n consecutive-or-not frames, in order."""
    return [frames[i:i + n] for i in range(0, len(frames), n)]


def job_for_chunk(blend: Path, sidecars: dict, frames, out_dir: Path, samples: int, device: str) -> dict:
    jobs = []
    for f in frames:
        sc = sidecars[f]
        outs = [{"path": str(p), "layers": list(l), "role": r} for p, l, r in expected_outputs(sc, out_dir)]
        jobs.append({"frame": f, "sidecar": sc, "outputs": outs})
    return {"blend": str(blend), "frames": jobs, "samples": samples, "device": device}


# ---- driver -----------------------------------------------------------------

def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot", required=True)
    ap.add_argument("--frames", default="", help="A:B subset [A, B)")
    ap.add_argument("--blend", default="")
    ap.add_argument("--meta", default=str(REPO / "renders" / "meta"))
    ap.add_argument("--out", default=str(REPO / "renders" / "exr"))
    ap.add_argument("--logs", default=str(REPO / "renders" / "logs"))
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto|METAL|OPTIX|CUDA|HIP|ONEAPI|CPU")
    ap.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    ap.add_argument("--no-caffeinate", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def maybe_caffeinate(args):
    if (sys.platform == "darwin" and not args.no_caffeinate and not os.environ.get("FLIPSCREEN_CAFFEINATED")
            and shutil.which("caffeinate")):
        env = dict(os.environ, FLIPSCREEN_CAFFEINATED="1")
        os.execvpe("caffeinate", ["caffeinate", "-is", sys.executable, *sys.argv], env)


def thermal_state() -> str:
    if sys.platform != "darwin":
        return ""
    try:
        r = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=5)
        return " ".join(r.stdout.split())
    except Exception:
        return ""


def main(argv=None):
    args = parse(argv)
    maybe_caffeinate(args)
    meta = Path(args.meta) / args.shot
    out_dir = Path(args.out) / args.shot
    out_dir.mkdir(parents=True, exist_ok=True)
    blend = Path(args.blend or REPO / "shots" / f"{args.shot}.blend")
    if args.frames:
        a, b = (int(x) for x in args.frames.split(":"))
        frames = list(range(a, b))
    else:
        frames = sorted(int(p.stem) for p in meta.glob("*.json"))
    sidecars = load_frame_sidecars(meta, frames)
    todo = pending_frames(sidecars, out_dir)
    print(f"QUEUE {args.shot}: {len(frames)} frames, {len(frames) - len(todo)} complete, {len(todo)} to render")
    if args.dry_run or not todo:
        return todo
    log_dir = Path(args.logs)
    log_dir.mkdir(parents=True, exist_ok=True)
    log = open(log_dir / f"{args.shot}.jsonl", "a")
    for chunk in chunks(todo, args.chunk):
        job = job_for_chunk(blend, sidecars, chunk, out_dir, args.samples, args.device)
        job_path = out_dir / f".job_{chunk[0]:04d}.json"
        job_path.write_text(json.dumps(job))
        log.write(json.dumps({"event": "chunk_start", "frames": [chunk[0], chunk[-1]], "t": time.time(),
                              "therm": thermal_state()}) + "\n")
        log.flush()
        cmd = [args.blender, "-b", str(blend), "--python", str(REPO / "blender" / "_render_worker.py"),
               "--", str(job_path)]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tail = []
        for line in proc.stdout:
            tail = (tail + [line])[-60:]
            if line.startswith("FRAME_DONE"):
                _, f, secs = line.split()
                log.write(json.dumps({"event": "frame", "frame": int(f), "secs": float(secs),
                                      "t": time.time()}) + "\n")
                log.flush()
                print(line.strip(), flush=True)
        proc.wait()
        job_path.unlink(missing_ok=True)
        bad = [f for f in chunk if not frame_complete(sidecars[f], out_dir)]
        log.write(json.dumps({"event": "chunk_end", "frames": [chunk[0], chunk[-1]], "rc": proc.returncode,
                              "incomplete": bad, "t": time.time(), "therm": thermal_state()}) + "\n")
        log.flush()
        if bad:
            sys.stderr.write("".join(tail))
            raise SystemExit(f"chunk {chunk[0]}-{chunk[-1]}: {len(bad)} frames incomplete (rc {proc.returncode}); "
                             "rerun to resume")
    print(f"QUEUE_OK {args.shot}")
    return []


if __name__ == "__main__":
    main()
