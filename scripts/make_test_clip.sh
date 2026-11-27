#!/usr/bin/env bash
# Generate the M0/M1 test clip: 1650 frames, 30 fps, 1280x720 sRGB PNG, with
# the content_frame number burned into every frame (eng review F1/D3).
# File content/NNNNN.png holds content_frame NNNNN (numbering starts at 0).
set -euo pipefail
cd "$(dirname "$0")/.."
FRAMES="${FRAMES:-1650}"
OUT="${OUT:-content}"
mkdir -p "$OUT"
rm -f "$OUT"/*.png
ffmpeg -hide_banner -loglevel error -f lavfi -i "testsrc2=size=1280x720:rate=30" \
  -frames:v "$FRAMES" \
  -vf "drawtext=text='%{eif\:n\:d\:5}':fontsize=200:fontcolor=white:box=1:boxcolor=black@0.7:x=(w-tw)/2:y=(h-th)/2,format=rgb24" \
  -start_number 0 "$OUT/%05d.png"
echo "wrote $(ls "$OUT"/*.png | wc -l | tr -d ' ') frames to $OUT/"
