"""M0 (T8): the render-cost gate. Builds, renders and reports with the real pipeline.

    .venv/bin/python scripts/m0/run_m0.py [--device OPTIX] [--stages build,b,c,crop,comp,report]
        [--sustained-minutes 45]

Everything renders through blender/render_queue.py at production settings (the
asset's: 1920x1080, adaptive 0.02, max 256 samples, motion blur from the
sidecars). Bakes, sidecars and EXRs go to renders/m0_work/ (large, stays on the
machine); the report, logs, comp PNGs and at most 4 example EXRs go to renders/m0/.

Stages
  build  production asset (if missing) + one bake per shot covering its M0 frames
  b      simple-frame cost: 5 s04 frames after the ramp, 5 s06 frames at full speed
  c      composite cost: s03 off sync, s03 on sync, s04 ramp, s06 360 deg
  crop   one s06 STROBE instant rendered full frame vs its sidecar border, diffed
  comp   comp.py over the (c) frames
  sust   optional sustained run (only with --sustained-minutes > 0)
  report renders/m0/REPORT.md

GPU memory is sampled with nvidia-smi every 0.5 s while Blender renders (whole
GPU, so the baseline before each stage is recorded too).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO), str(REPO / "blender")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from render_queue import expected_outputs, load_bake, load_frame, stamp_for  # noqa: E402

PY = sys.executable
WORK = REPO / "renders" / "m0_work"
OUT = REPO / "renders" / "m0"
BUDGET_H = 134.0
N_SIMPLE, N_COMPOSITE, MARGIN = 1335, 675, 1.5

# bake ranges [A, B) per shot, covering every frame M0 renders from it
BAKES = {"s03": (555, 741), "s04": (800, 1140), "s06": (1750, 1765)}
B_FRAMES = {"s04": (1000, 1005), "s06": (1760, 1765)}   # (b): s04 after the ramp, s06 full speed
C_FRAMES = [("s03 off sync", "s03", 740), ("s03 on sync", "s03", 555),
            ("s04 ramp", "s04", 800), ("s06 360 deg", "s06", 1750)]
CROP = ("s06", 1750)
SUSTAINED = ("s04", 825, 1140)  # all simple s04 frames; the queue skips ones already rendered


def blender() -> str:
    return os.environ.get("BLENDER", "blender")


def run(cmd, log_name: str, check=True) -> subprocess.CompletedProcess:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace")
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / "logs" / f"{log_name}.txt").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr, encoding="utf-8")
    if check and r.returncode != 0:
        sys.stderr.write(r.stdout[-3000:] + r.stderr[-3000:])
        raise SystemExit(f"{log_name} failed (exit {r.returncode}); see renders/m0/logs/{log_name}.txt")
    return r


class GpuSampler:
    """nvidia-smi memory.used (MiB) every 0.5 s while active."""

    def __init__(self):
        self.samples = []  # (t, MiB)
        self._stop = threading.Event()

    @staticmethod
    def now_mib():
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10)
            return int(r.stdout.split()[0])
        except Exception:
            return None

    def __enter__(self):
        self.baseline = self.now_mib()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def _loop(self):
        while not self._stop.is_set():
            v = self.now_mib()
            if v is not None:
                self.samples.append((time.time(), v))
            self._stop.wait(0.5)

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()

    @property
    def peak(self):
        return max((v for _, v in self.samples), default=None)


def dirs(shot):
    return dict(blend=WORK / "shots" / f"{shot}.blend", meta=WORK / "meta", exr=WORK / "exr",
                logs=WORK / "logs")


# ---- build ----------------------------------------------------------------------

def stage_build(args):
    asset = REPO / "assets" / "flipscreen.blend"
    if not asset.is_file():
        run([blender(), "-b", "--factory-startup", "--python-exit-code", "1",
             "--python", REPO / "blender" / "build_asset.py"], "build_asset")
    for shot, (a, b) in BAKES.items():
        bake = WORK / "shots" / f"{shot}.bake.json"
        if bake.is_file() and json.loads(bake.read_text()).get("frames") == [a, b] and not args.rebuild:
            print(f"{shot}: bake present, skipping", flush=True)
            continue
        run([PY, REPO / "blender" / "build_shots.py", "--shots", shot, "--frames", f"{a}:{b}",
             "--asset", asset, "--out", WORK / "shots", "--meta", WORK / "meta"], f"build_{shot}")


# ---- timing -----------------------------------------------------------------------

def render(shot, a, b, device, tag):
    """render_queue over [a, b); returns per-frame timings and the GPU sampler."""
    d = dirs(shot)
    log = d["logs"] / f"{shot}.jsonl"
    start = time.time()
    with GpuSampler() as gs:
        run([PY, REPO / "blender" / "render_queue.py", "--shot", shot, "--frames", f"{a}:{b}",
             "--blend", d["blend"], "--meta", d["meta"], "--out", d["exr"], "--logs", d["logs"],
             "--device", device, "--no-caffeinate"], f"render_{tag}")
    return frame_timings(shot, range(a, b), log, since=start), gs


def frame_timings(shot, frames, log: Path, since: float) -> dict:
    """{frame: {total, main, strobes, exr_mb}} from the queue log plus output mtimes.

    The worker renders main then each STROBE instant in order; a file's mtime is
    when its render finished, so main = mtime(main) - frame start."""
    ev = [json.loads(ln) for ln in log.read_text().splitlines() if ln.strip()]
    done = {e["frame"]: e for e in ev if e["event"] == "frame" and e["t"] >= since}
    out = {}
    for f in frames:
        if f not in done:
            continue  # already complete from an earlier run: no fresh timing
        sc, _ = load_frame(WORK / "meta" / shot, f)
        outs = expected_outputs(sc, WORK / "exr" / shot)
        total = done[f]["secs"]
        t_start = done[f]["t"] - total
        main = min(total, max(0.0, outs[0][0].stat().st_mtime - t_start))
        out[f] = {"total": round(total, 2), "main": round(main, 2), "strobes": round(total - main, 2),
                  "n_strobes": len(outs) - 1,
                  "exr_mb": round(sum(p.stat().st_size for p, _, _ in outs) / 1e6, 2),
                  "main_exr_mb": round(outs[0][0].stat().st_size / 1e6, 2)}
    return out


def load_results():
    p = OUT / "results.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def save_results(res):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=2))


def stage_b(args, res):
    res["b"] = {}
    for shot, (a, b) in B_FRAMES.items():
        t, gs = render(shot, a, b, args.device, f"b_{shot}")
        res["b"][shot] = {"frames": t, "gpu_peak_mib": gs.peak, "gpu_baseline_mib": gs.baseline}
        save_results(res)


def stage_c(args, res):
    res["c"] = {}
    for label, shot, f in C_FRAMES:
        t, gs = render(shot, f, f + 1, args.device, f"c_{shot}_{f}")
        res["c"][label] = {"shot": shot, "frame": f, **t.get(f, {}), "gpu_peak_mib": gs.peak,
                           "gpu_baseline_mib": gs.baseline}
        save_results(res)


def stage_sustained(args, res):
    shot, a, b = SUSTAINED
    d = dirs(shot)
    log = d["logs"] / f"{shot}.jsonl"
    start = time.time()
    cmd = [PY, REPO / "blender" / "render_queue.py", "--shot", shot, "--frames", f"{a}:{b}",
           "--blend", d["blend"], "--meta", d["meta"], "--out", d["exr"], "--logs", d["logs"],
           "--device", args.device, "--no-caffeinate"]
    print("+", " ".join(map(str, cmd)), f"(for {args.sustained_minutes} min)", flush=True)
    with GpuSampler() as gs:
        p = subprocess.Popen([str(c) for c in cmd])
        try:
            p.wait(timeout=args.sustained_minutes * 60)
        except subprocess.TimeoutExpired:
            p.terminate()  # the worker sees its queue gone and stops after the current frame
            p.wait()
    end = time.time()
    ev = [json.loads(ln) for ln in log.read_text().splitlines() if ln.strip()]
    fr = [e for e in ev if e["event"] == "frame" and start <= e["t"] <= end]
    window = 15 * 60
    tail = [e for e in fr if e["t"] >= end - window]
    rate = (min(window, end - start) / len(tail)) if tail else None
    res["sustained"] = {"minutes": round((end - start) / 60, 1), "frames": len(fr),
                        "last15_frames": len(tail), "last15_secs_per_frame": round(rate, 2) if rate else None,
                        "frame_secs": [e["secs"] for e in fr], "gpu_peak_mib": gs.peak,
                        "gpu_baseline_mib": gs.baseline}
    save_results(res)


# ---- crop diff ---------------------------------------------------------------------

def stage_crop(args, res):
    """Render the frame's STROBE instant full frame (border off) via the same worker,
    then diff it against the queue's border-cropped render."""
    from comp import read_layers
    shot, f = CROP
    d = dirs(shot)
    bake = load_bake(d["blend"])
    sc, text = load_frame(d["meta"] / shot, f)
    if not sc["strobes"]:
        raise SystemExit(f"{shot} {f} has no STROBE instant")
    s = sc["strobes"][0]
    cropped = d["exr"] / shot / f"{f:04d}.{s['source']}.exr"
    if not cropped.is_file():
        raise SystemExit(f"run stage c first: no {cropped}")
    full_dir = WORK / "crop_full"
    full_dir.mkdir(parents=True, exist_ok=True)
    sc_full = json.loads(json.dumps(sc))
    for x in sc_full["strobes"]:
        x["border"] = [0.0, 1.0, 0.0, 1.0]
    outs = expected_outputs(sc_full, full_dir)
    job = {"blend": str(d["blend"]), "samples": 0, "device": args.device, "bake_id": bake["bake_id"],
           "blender_version": bake.get("blender", ""),
           "frames": [{"frame": f, "sidecar": sc_full, "stamp": stamp_for(text + "#fullframe", bake["bake_id"], 0),
                       "outputs": [{"path": str(p), "layers": list(l), "role": r} for p, l, r in outs]}]}
    job_path = full_dir / "job.json"
    job_path.write_text(json.dumps(job))
    t0 = time.time()
    run([blender(), "-b", d["blend"], "--python-exit-code", "1", "--python",
         REPO / "blender" / "_render_worker.py", "--", job_path], "crop_full_render")
    full = full_dir / f"{f:04d}.{s['source']}.exr"
    A = read_layers(cropped)["ViewLayer.Combined_STROBE"][..., :3]
    B = read_layers(full)["ViewLayer.Combined_STROBE"][..., :3]
    h, w = A.shape[:2]
    x0, x1, y0, y1 = s["border"]
    # EXR rows are top first; Blender's border y is measured from the bottom
    r0, r1 = int(round((1 - y1) * h)), int(round((1 - y0) * h))
    c0, c1 = int(round(x0 * w)), int(round(x1 * w))
    inside = np.zeros((h, w), bool)
    inside[r0:r1, c0:c1] = True
    lum = B.mean(axis=2)
    diff = np.abs(A - B).mean(axis=2)
    res["crop"] = {
        "shot": shot, "frame": f, "border": s["border"],
        "full_render_secs": round(time.time() - t0, 1),
        "full_energy_outside_border_pct": round(100 * float(lum[~inside].sum()) / max(float(lum.sum()), 1e-12), 4),
        "full_max_outside_border": round(float(lum[~inside].max()), 6),
        "diff_inside_mean": round(float(diff[inside].mean()), 6),
        "diff_inside_p99": round(float(np.percentile(diff[inside], 99)), 6),
        "inside_mean_level": round(float(lum[inside].mean()), 6),
    }
    save_results(res)


# ---- comp, examples, report -------------------------------------------------------------

def stage_comp(args, res):
    res.setdefault("comp", {})
    for label, shot, f in C_FRAMES:
        d = dirs(shot)
        r = run([blender(), "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                 REPO / "blender" / "comp.py", "--", "--shot", shot, "--frames", f"{f}:{f + 1}",
                 "--meta", d["meta"], "--exr", d["exr"], "--out", OUT / "comp",
                 "--bake", WORK / "shots" / f"{shot}.bake.json"], f"comp_{shot}_{f}", check=False)
        res["comp"][label] = "ok" if f"COMP_DONE {f}" in r.stdout else f"failed (exit {r.returncode})"
    save_results(res)
    ex = OUT / "example_exr"
    ex.mkdir(parents=True, exist_ok=True)
    for shot, f in (("s03", 740), ("s06", 1750)):  # at most 4: main + strobe of two composite frames
        for p in sorted((WORK / "exr" / shot).glob(f"{f:04d}*.exr"))[:2]:
            shutil.copy2(p, ex / f"{shot}_{p.name}")


def gpu_info():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip()
    except Exception:
        return "unknown"


def stage_report(args, res):
    b, c = res.get("b", {}), res.get("c", {})
    s04 = [v["total"] for v in b.get("s04", {}).get("frames", {}).values()]
    s06_total = [v["total"] for v in b.get("s06", {}).get("frames", {}).values()]
    s06_main = [v["main"] for v in b.get("s06", {}).get("frames", {}).values()]
    simple_med = statistics.median(s04 + s06_main) if s04 + s06_main else None
    simple_med_strict = statistics.median(s04 + s06_total) if s04 + s06_total else None
    comp_tot = [v["total"] for v in c.values() if "total" in v]
    comp_med = statistics.median(comp_tot) if comp_tot else None
    sus = res.get("sustained", {})
    simple_rate = sus.get("last15_secs_per_frame") or simple_med
    rate_src = "sustained last-15-min rate" if sus.get("last15_secs_per_frame") else "10-frame median (no sustained run)"

    def proj(simple, comp):
        if simple is None or comp is None:
            return None
        return (N_SIMPLE * simple + N_COMPOSITE * comp) * MARGIN / 3600.0

    p = proj(simple_rate, comp_med)
    p_strict = proj(simple_med_strict, comp_med)
    peaks = [x for x in [b.get(k, {}).get("gpu_peak_mib") for k in b] + [v.get("gpu_peak_mib") for v in c.values()]
             + [sus.get("gpu_peak_mib")] if x]
    base = [x for x in [b.get(k, {}).get("gpu_baseline_mib") for k in b] + [v.get("gpu_baseline_mib") for v in c.values()]
            if x]
    exr_mb = [v["exr_mb"] for k in b for v in b[k]["frames"].values()] + [v["exr_mb"] for v in c.values() if "exr_mb" in v]
    main_mb = [v["main_exr_mb"] for k in b for v in b[k]["frames"].values()]
    bver = run([blender(), "--version"], "blender_version").stdout.splitlines()[0]
    L = ["# M0 render-cost gate (T8)", "",
         f"Run {time.strftime('%Y-%m-%d %H:%M')} on {gpu_info()}; {bver}; device {args.device}.",
         "Production settings from the asset: 1920x1080, adaptive 0.02, max 256 samples, max bounces 8, "
         "volume step rate 1, persistent data, motion blur and motion_steps from each sidecar.", ""]
    if p is not None:
        verdict = "UNDER" if p <= BUDGET_H else "OVER"
        L += ["## Verdict", "",
              f"**Projected total {p:.1f} h: {verdict} the {BUDGET_H:.0f} h budget** "
              f"((1335 x {simple_rate:.1f} s + 675 x {comp_med:.1f} s) x 1.5; simple rate = {rate_src}).", ""]
        if p_strict is not None:
            L += [f"Alternative: 10-frame median with the s06 full-speed frames at their full composite cost: "
                  f"{p_strict:.1f} h.", ""]
        L += [f"GPU memory peak {max(peaks) if peaks else '?'} MiB of the card's total "
              f"(whole-GPU nvidia-smi; idle baseline {min(base) if base else '?'} MiB). Gate: under 5 GB = 5120 MiB.", ""]
    L += ["## (b) Simple frames", "", "| shot | frame | total s | main s | strobe s | EXR MB |", "|---|---|---|---|---|---|"]
    for k in b:
        for f, v in sorted(b[k]["frames"].items(), key=lambda kv: int(kv[0])):
            L.append(f"| {k} | {f} | {v['total']} | {v['main']} | {v['strobes']} | {v['exr_mb']} |")
    L += ["", f"s04 median {statistics.median(s04) if s04 else '?'} s; s06 median main pass "
          f"{statistics.median(s06_main) if s06_main else '?'} s (full composite {statistics.median(s06_total) if s06_total else '?'} s).",
          f"Simple median over the 10 (s04 total + s06 main pass): {simple_med} s.", "",
          "Note: shots.yaml makes s06 1440-1834 composite, so its full-speed frames render a WORK main pass plus a "
          "STROBE instant. The design asks for them 'rendered as simple frames'; the main pass (all motion blur, "
          "haze, 360 deg) is used as the simple-equivalent cost, and the stricter projection above uses the full cost.", "",
          "## (c) Composite frames", "", "| case | frame | total s | main (WORK) s | STROBE s | STROBE instants | EXR MB | comp |",
          "|---|---|---|---|---|---|---|---|"]
    for label, v in c.items():
        L.append(f"| {label} | {v.get('frame')} | {v.get('total', '?')} | {v.get('main', '?')} | {v.get('strobes', '?')} | "
                 f"{v.get('n_strobes', '?')} | {v.get('exr_mb', '?')} | {res.get('comp', {}).get(label, 'not run')} |")
    L += ["", f"Composite median {round(comp_med, 1) if comp_med else '?'} s.", "Comp PNGs: `renders/m0/comp/`. Example EXRs: `renders/m0/example_exr/`.", ""]
    if sus:
        L += ["## Sustained run", "", f"{sus['minutes']} min, {sus['frames']} frames; last 15 min: {sus['last15_frames']} frames, "
              f"{sus['last15_secs_per_frame']} s/frame. GPU peak {sus['gpu_peak_mib']} MiB.", ""]
        fs = sus.get("frame_secs") or []
        if len(fs) >= 10:
            L += [f"Per-frame time went from {statistics.median(fs[:5]):.1f} s (first 5) to {statistics.median(fs[-5:]):.1f} s "
                  f"(last 5). The run walks s04 forward from frame {SUSTAINED[1]}, and the cold s04 frames 1000-1004 "
                  "already took about 43 s, so the rise is at least partly heavier content, not only throttling; "
                  "GPU clocks and temperature were not logged. The sustained rate covers s04 frames only.", ""]
    else:
        L += ["## Sustained run", "", "Not run (needs approval: ties up the PC for 45 min). The projection uses the 10-frame median.", ""]
    L += ["## EXR size (DWAA, half float)", "",
          f"Main-pass EXR per simple frame: median {round(statistics.median(main_mb), 1) if main_mb else '?'} MB; "
          f"all files per frame (main + STROBE instants): median {round(statistics.median(exr_mb), 1) if exr_mb else '?'} MB, "
          f"max {max(exr_mb) if exr_mb else '?'} MB.", ""]
    cr = res.get("crop")
    L += ["## STROBE crop vs full frame", ""]
    if cr:
        L += [f"{cr['shot']} frame {cr['frame']}, border {cr['border']} (x0, x1, y0, y1). Full-frame render {cr['full_render_secs']} s.",
              f"- light outside the border in the full render: {cr['full_energy_outside_border_pct']} % of the total, "
              f"max pixel {cr['full_max_outside_border']}",
              f"- inside the border, mean abs diff {cr['diff_inside_mean']} (p99 {cr['diff_inside_p99']}) "
              f"against a mean level of {cr['inside_mean_level']}", ""]
    else:
        L += ["Not run.", ""]
    L += ["## Not covered here", "",
          "- Rolling-shutter moving-bar calibration (F3) and the (c) look checks (band/tear, smear vs ghosts, fireflies) "
          "need eyes on `renders/m0/comp/`; not judged automatically.",
          "- Peak memory is whole-GPU (includes the desktop and any open Blender GUI); subtract the baseline for Blender's share.", ""]
    (OUT / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:12]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="OPTIX")
    ap.add_argument("--stages", default="build,b,c,crop,comp,report")
    ap.add_argument("--sustained-minutes", type=float, default=0.0)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args(argv)
    stages = args.stages.split(",")
    if args.sustained_minutes > 0 and "sust" not in stages:
        stages.insert(stages.index("report") if "report" in stages else len(stages), "sust")
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    res = load_results()
    for st in stages:
        t = time.time()
        print(f"== stage {st}", flush=True)
        if st == "build":
            stage_build(args)
        elif st == "b":
            stage_b(args, res)
        elif st == "c":
            stage_c(args, res)
        elif st == "crop":
            stage_crop(args, res)
        elif st == "comp":
            stage_comp(args, res)
        elif st == "sust":
            stage_sustained(args, res)
        elif st == "report":
            stage_report(args, res)
        else:
            raise SystemExit(f"unknown stage {st}")
        res.setdefault("stage_secs", {})[st] = round(time.time() - t, 1)
        save_results(res)
    print("M0_OK")


if __name__ == "__main__":
    main()
