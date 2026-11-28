"""Generate the M0/M1 test clip on any OS (Python twin of make_test_clip.sh).

    python scripts/make_test_clip.py [--frames 1650] [--out content]

1650 frames, 30 fps, 1280x720 sRGB PNG, the content_frame number burned into
every frame. content/NNNNN.png holds content_frame NNNNN, starting at 0.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def font_option() -> str:
    """drawtext needs an explicit font file on Windows ffmpeg builds."""
    if os.name == "nt":
        for f in ("arial.ttf", "segoeui.ttf", "consola.ttf"):
            p = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / f
            if p.is_file():
                # inside an ffmpeg filter the drive colon must be escaped
                return "fontfile='" + p.as_posix().replace(":", r"\:") + "':"
    return ""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=1650)
    ap.add_argument("--out", default=str(REPO / "content"))
    a = ap.parse_args(argv)
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found on PATH")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()
    vf = (f"drawtext={font_option()}text='%{{eif\\:n\\:d\\:5}}':fontsize=200:fontcolor=white:"
          "box=1:boxcolor=black@0.7:x=(w-tw)/2:y=(h-th)/2,format=rgb24")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30",
           "-frames:v", str(a.frames), "-vf", vf, "-start_number", "0", str(out / "%05d.png")]
    subprocess.run(cmd, check=True)
    n = len(list(out.glob("*.png")))
    if n != a.frames:
        raise SystemExit(f"expected {a.frames} frames, got {n}")
    print(f"wrote {n} frames to {out}")


if __name__ == "__main__":
    sys.exit(main())
