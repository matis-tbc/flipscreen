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
import hashlib
import json
import os
import shutil
import queue
import subprocess
import sys
import threading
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


def replace_retry(src: Path, dst: Path, tries: int = 20, delay: float = 0.25):
    """os.replace that waits out transient Windows locks (indexer, antivirus, a viewer)."""
    for i in range(tries):
        try:
            return os.replace(src, dst)
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(delay)


def _wanted(name: str, layers) -> bool:
    return any(name == p or name.startswith(p + ".") for p in layers)


def slim_exr(src: Path, dst: Path, layers) -> None:
    """Rewrite src to dst with only the channels of `layers`, half float, DWAA.

    Cycles' denoising_store_passes also writes roughness, depth and specular
    albedo, and normals as float32; comp reads none of those, and they were
    about 2/3 of every file in M0 (48 MB -> 17 MB on an s04 frame)."""
    import numpy as np
    import OpenEXR
    keep = {}
    with OpenEXR.File(str(src)) as x:
        for p in x.parts:
            for k, ch in p.channels.items():
                if _wanted(k, layers):
                    keep[k] = np.asarray(ch.pixels).astype(np.float16)
    OpenEXR.File({"compression": OpenEXR.DWAA_COMPRESSION, "type": OpenEXR.scanlineimage}, keep).write(str(dst))


def finalize(part: Path, final: Path, layers) -> bool:
    """Trim a finished .part to the layers it must carry, then rename it to its
    final name, only if it reads back complete."""
    if not exr_is_valid(part, layers):
        return False
    slim = Path(str(part) + ".slim")
    try:
        slim_exr(part, slim, layers)
        if not exr_is_valid(slim, layers):
            return False
        replace_retry(slim, final)
    finally:
        slim.unlink(missing_ok=True)
    part.unlink(missing_ok=True)
    return True


def manifest_path(path: Path) -> Path:
    return Path(str(path) + ".json")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stamp_for(sidecar_text: str, bake_id: str, samples: int) -> dict:
    """What a frame's renders must have been made from: this exact sidecar, this
    bake of the shot and this sample count. Any change makes the renders stale."""
    return {"sidecar": sha256_text(sidecar_text), "bake": bake_id, "samples": int(samples)}


def frame_stamp(meta_dir: Path, f: int, bake_id: str, samples: int) -> dict:
    return stamp_for((meta_dir / f"{f:04d}.json").read_text(), bake_id, samples)


def load_frame(meta_dir: Path, f: int):
    """(sidecar, its exact text): hash the same bytes that were parsed."""
    p = meta_dir / f"{f:04d}.json"
    if not p.is_file():
        raise SidecarError(f"missing sidecar {p}: run build_shots.py first")
    text = p.read_text()
    return load_sidecar(text, frame=f), text


def write_manifest(path: Path, stamp: dict):
    mp = manifest_path(path)
    tmp = Path(str(mp) + ".tmp")
    tmp.write_text(json.dumps(stamp, sort_keys=True))
    replace_retry(tmp, mp)


def read_manifest(path: Path):
    try:
        return json.loads(manifest_path(path).read_text())
    except (OSError, ValueError):
        return None


def output_current(path: Path, layers, stamp: dict | None) -> bool:
    """A complete EXR made from exactly these inputs (stamp None: validity only)."""
    if not exr_is_valid(path, layers):
        return False
    return stamp is None or read_manifest(path) == stamp


def frame_complete(sc: dict, out_dir: Path, stamp: dict | None = None) -> bool:
    return all(output_current(p, layers, stamp) for p, layers, _ in expected_outputs(sc, out_dir))


def load_frame_sidecars(meta_dir: Path, frames) -> dict:
    out = {}
    for f in frames:
        p = meta_dir / f"{f:04d}.json"
        if not p.is_file():
            raise SidecarError(f"missing sidecar {p}: run build_shots.py first")
        out[f] = load_sidecar(p.read_text(), frame=f)
    return out


def pending_frames(sidecars: dict, out_dir: Path, stamps: dict | None = None) -> list:
    return [f for f in sorted(sidecars)
            if not frame_complete(sidecars[f], out_dir, (stamps or {}).get(f))]


def chunks(frames, n=CHUNK):
    """Split frames into runs of at most n frames, in order."""
    return [frames[i:i + n] for i in range(0, len(frames), n)]


def load_bake(blend: Path) -> dict:
    """The record build_shots writes next to a shot file after a successful bake."""
    p = blend if blend.name.endswith(".bake.json") else blend.with_suffix(".bake.json")
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        raise SystemExit(f"no valid bake record {p}: rebuild the shot with build_shots.py")


def job_for_chunk(blend: Path, sidecars: dict, frames, out_dir: Path, samples: int, device: str,
                  stamps: dict, bake_id: str, blender_version: str = "") -> dict:
    jobs = []
    for f in frames:
        sc = sidecars[f]
        outs = [{"path": str(p), "layers": list(l), "role": r} for p, l, r in expected_outputs(sc, out_dir)]
        jobs.append({"frame": f, "sidecar": sc, "outputs": outs, "stamp": stamps[f]})
    return {"blend": str(blend), "frames": jobs, "samples": samples, "device": device, "bake_id": bake_id,
            "blender_version": blender_version}


def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        # os.kill(pid, 0) would send CTRL_C_EVENT on Windows; ask the kernel instead
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def try_lock(path: Path):
    """An OS lock that dies with its process (no stale pid files after a crash
    or reboot). Returns an open handle, or None if another process holds it."""
    fh = open(path, "a+")
    try:
        if sys.platform == "win32":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    fh.seek(0)
    fh.truncate()
    fh.write(str(os.getpid()))
    fh.flush()
    return fh


def release_lock(fh):
    try:
        if sys.platform == "win32":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        fh.close()


def keep_awake(on: bool):
    """Stop Windows from sleeping mid-render (macOS uses caffeinate)."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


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
    ap.add_argument("--retries", type=int, default=2, help="re-dispatch an incomplete chunk this many times")
    ap.add_argument("--stall-minutes", type=float, default=45.0,
                    help="kill a worker that prints nothing for this long (a hung GPU driver)")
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


def run_chunk(args, blend, sidecars, chunk, out_dir, stamps, bake, log):
    job = job_for_chunk(blend, sidecars, chunk, out_dir, args.samples, args.device, stamps,
                        bake["bake_id"], bake.get("blender", ""))
    job_path = out_dir / f".job_{chunk[0]:04d}.json"
    job_path.write_text(json.dumps(job))
    log.write(json.dumps({"event": "chunk_start", "frames": [chunk[0], chunk[-1]], "t": time.time(),
                          "therm": thermal_state()}) + "\n")
    log.flush()
    cmd = [args.blender, "-b", str(blend), "--python-exit-code", "1",
           "--python", str(REPO / "blender" / "_render_worker.py"), "--", str(job_path)]
    tail = []
    stalled = False
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace")
        lines = queue.Queue()
        reader = threading.Thread(target=lambda: [lines.put(ln) for ln in proc.stdout] + [lines.put(None)],
                                  daemon=True)
        reader.start()
        while True:
            try:
                line = lines.get(timeout=args.stall_minutes * 60.0)
            except queue.Empty:
                stalled = True  # no output at all for too long: a hung render
                proc.kill()
                break
            if line is None:
                break
            tail = (tail + [line])[-60:]
            if line.startswith("FRAME_DONE"):
                _, f, secs = line.split()
                log.write(json.dumps({"event": "frame", "frame": int(f), "secs": float(secs),
                                      "t": time.time()}) + "\n")
                log.flush()
                print(line.strip(), flush=True)
        rc = proc.wait()
    finally:
        job_path.unlink(missing_ok=True)
    bad = [f for f in chunk if not frame_complete(sidecars[f], out_dir, stamps[f])]
    log.write(json.dumps({"event": "chunk_end", "frames": [chunk[0], chunk[-1]], "rc": rc, "stalled": stalled,
                          "incomplete": bad, "t": time.time(), "therm": thermal_state()}) + "\n")
    log.flush()
    return bad, rc, tail


def main(argv=None):
    args = parse(argv)
    # Blender resolves relative paths against the drive root on Windows, not our
    # cwd: hand the worker absolute paths only
    for k in ("meta", "out", "logs", "blend"):
        if getattr(args, k):
            setattr(args, k, str(Path(getattr(args, k)).resolve()))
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
    bake = load_bake(blend)
    lo, hi = bake["frames"]
    outside = [f for f in frames if not lo <= f < hi]
    if bake.get("shot") != args.shot or outside:
        raise SystemExit(f"frames {outside[:5]}{'...' if len(outside) > 5 else ''} are not baked in {blend} "
                         f"(shot {bake.get('shot')}, frames {lo}-{hi - 1}); rebuild the shot with build_shots.py")
    sidecars, stamps = {}, {}
    for f in frames:
        sidecars[f], text = load_frame(meta, f)
        stamps[f] = stamp_for(text, bake["bake_id"], args.samples)
    todo = pending_frames(sidecars, out_dir, stamps)
    print(f"QUEUE {args.shot}: {len(frames)} frames, {len(frames) - len(todo)} complete, {len(todo)} to render")
    if args.dry_run or not todo:
        return todo
    lock = try_lock(out_dir / ".lock")
    if lock is None:
        raise SystemExit(f"{out_dir} is locked by another running render queue")
    failed = []
    keep_awake(True)
    try:
        log_dir = Path(args.logs)
        log_dir.mkdir(parents=True, exist_ok=True)
        with open(log_dir / f"{args.shot}.jsonl", "a", encoding="utf-8") as log:
            for chunk in chunks(todo, args.chunk):
                pending, rc, tail = chunk, 0, []
                for attempt in range(1 + max(0, args.retries)):
                    pending, rc, tail = run_chunk(args, blend, sidecars, pending, out_dir, stamps, bake, log)
                    if not pending:
                        break
                if pending:  # record it and keep going: one bad chunk must not end the night
                    sys.stderr.write("".join(tail))
                    failed += pending
    finally:
        keep_awake(False)
        release_lock(lock)
        (out_dir / ".lock").unlink(missing_ok=True)
    if failed:
        raise SystemExit(f"{len(failed)} frames incomplete after {1 + max(0, args.retries)} attempts: {failed}; "
                         "rerun to resume")
    print(f"QUEUE_OK {args.shot}")
    return []


if __name__ == "__main__":
    main()
