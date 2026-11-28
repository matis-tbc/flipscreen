# TODOS

## FLIPSCREEN film

### 9:16 social cut (deferred from v1, eng review D1/D12)
- **What:** Vertical 1080x1920 cut of shots 3 to 5 with dedicated vertical cameras.
- **Why:** Social distribution (Reels, Shorts, TikTok).
- **Pros:** Sharp, properly framed vertical version from the same rig.
- **Cons:** About 600 extra frames, about 18 h of rendering at composite cost.
- **Context:** A center crop of the 16:9 master is only 607 px wide; the rig and shots.yaml already support extra cameras. Start by adding a vertical camera track to shots 3 to 5 in shots.yaml.
- **Depends on / blocked by:** v1 master (M6).

### Real macro ink plates for shot 5 (Approach C, eng review D13)
- **What:** Shoot phone-macro footage of ink beading and wiping on a whiteboard and composite it into the shot 5 macro.
- **Why:** Makes the macro shot indistinguishable from real.
- **Pros:** The strongest realism win per hour of work.
- **Cons:** An afternoon of shooting plus compositing to match CG lighting.
- **Context:** Deferred in office hours; the procedural ink shader stays as the fallback.
- **Depends on / blocked by:** M4 look dev.

### M0 measurements that decide open review items (review 2026-11-27, D4)
- **EXR compression:** intermediates use lossy DWAA, including passes that feed the denoiser (Denoising Normal.Y is DCT-quantized while X/Z are not). Compare DWAA vs ZIP/PIZ on M0 frames: MB/frame against the disk table, and block artifacts in dark WORK passes after denoise.
- **Unused Combined pass:** Cycles main and STROBE-instant EXRs store `Combined`, which comp never reads (EEVEE only). Dropping it saves about 4 of 18 half channels per frame; decide with the measured MB/frame.
- **Denoise cache sanity:** comp reuses the same image datablocks for every pass it denoises. Add a mean-energy check per pass (denoised vs input) if M0 shows any mismatch.
- **STROBE crop diff:** run the M0(c) full-frame vs border diff on an s04 or s06 frame. Every s03 flash border is full frame, so a shot 3 diff proves nothing.
- **Strobe calibration:** strobe area lights are 120 W at a 40 deg spread as a rough start; calibrate so one synced flash gives the correct screen exposure.
- **Metal on the Mac:** a Metal render sat idle for 9+ minutes in a Claude session while CPU renders worked. Run one GPU render by hand to see whether it is a one-time kernel compile or a real hang; if it hangs, render on the Windows PC.

### Decisions for M3 (owner)
- **Print gate jet array:** a face-wide array 300 mm off the held leaf would sit inside the snap sweep, so the gray rig places it beyond the snap arc, angled (0.4 to 1.35 m throw). Shot 5's macro framing depends on this.
- **Energy plausibility:** at the spec (11.7 kg polycarbonate leaves, 157 m/s peak tip speed, 90 snaps/s) each snap carries about 48 kJ, about 4.3 MW for the machine; 0.5 mm film leaves would still need about 1.1 MW. Keep it as the quotable absurd spec, or soften the claim (lighter leaves, slower snap) before the ticker is final.

### Follow-ups from the re-review (2026-11-27)
- **Synced instants freeze the WORK pass too:** a synced single-instant render also freezes WORK-lit motion and camera motion blur (shots 2 and 7 have moving cameras). If the M3 previs shows it, render WORK with motion blur plus a STROBE-only instant for synced frames (composite cost) on the shots that need it.
- **Orphaned comp outputs:** when a shot's frame range moves, old PNGs outside the new range stay in renders/png/sNN; build_edit.py (M6) must take frame ranges from shots.yaml, not from the folder.
- **Bake id scope:** the bake id covers kinematics, the bake scripts, the content clip, the asset, the plan and the Blender version. Render-worker code is deliberately not in it (a comment edit would otherwise force a full re-render); change the samples or rebuild the shot to force re-renders after a worker change that affects pixels.
