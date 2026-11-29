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
- **EXR compression (measured 2026-11-28, PC):** Blender wrote 29 to 49 MB per main EXR (s04 1000: 48.6 MB), about 100 GB for the film, because `denoising_store_passes` also writes Roughness, Depth and Specular Albedo (float32, barely compressible) and float32 normals. Codec barely matters: DWAB 45 = DWAA 45 within 1%, DWAB 200 saves 17% at 4 to 8x the error, PIZ/ZIP lossless are 2x DWAA. **Done:** `render_queue.finalize` now trims every EXR to the layers the queue and comp need, half float, DWAA: s04 1000 48.6 -> 16.9 MB, s03 740 main + strobe 66.7 -> 11.4 MB; film about 25 GB. Comp of s03 740 trimmed vs untrimmed: PSNR 61 dB, SSIM 0.9993. Still open: a 100% look for DCT block artifacts in dark WORK passes after denoise (Normal.Y and albedo are still DWAA).
- **Unused Combined pass:** Cycles main and STROBE-instant EXRs store `Combined`, which comp never reads (EEVEE only). Measured: about 4 MB per heavy main frame (16.9 -> 12.9 MB on s04 1000). Kept for now as the review beauty; dropping it needs MAIN_LAYERS_CYCLES and STROBE_LAYERS changed.
- **Denoise cache sanity:** comp reuses the same image datablocks for every pass it denoises. Add a mean-energy check per pass (denoised vs input) if M0 shows any mismatch.
- **STROBE crop diff (measured 2026-11-28, s06 1750):** inside the border, crop = full (mean abs diff 1.2e-5 vs level 0.55). But 0.85% of the full render's STROBE light falls outside the border (max pixel 0.25). Decide: widen the margin, render s06 STROBE instants full frame (about 30 s each on the PC), or accept.
- **Strobe calibration:** strobe area lights are 120 W at a 40 deg spread as a rough start; calibrate so one synced flash gives the correct screen exposure.
- **Metal on the Mac:** moot for finals since 2026-11-28: the Windows PC (RTX 3060 Laptop, OptiX) is the render machine. Still worth knowing if the Mac is used for previews.
- **Relative output paths (fixed 2026-11-28):** `render_queue.py --out renders\...` made Blender write the .part under the drive root (C:\renders\...) while the queue checked the repo path, so every frame failed as incomplete. render_queue.main now resolves --out/--meta/--blend/--logs to absolute (test_relative_paths_reach_the_worker_absolute).

### Decisions for M3 (owner)
- **Print gate jet array:** a face-wide array 300 mm off the held leaf would sit inside the snap sweep, so the gray rig places it beyond the snap arc, angled (0.4 to 1.35 m throw). Shot 5's macro framing depends on this.
- **Energy plausibility:** at the spec (11.7 kg polycarbonate leaves, 157 m/s peak tip speed, 90 snaps/s) each snap carries about 48 kJ, about 4.3 MW for the machine; 0.5 mm film leaves would still need about 1.1 MW. Keep it as the quotable absurd spec, or soften the claim (lighter leaves, slower snap) before the ticker is final.

### Follow-ups from the re-review (2026-11-27)
- **Synced instants freeze the WORK pass too:** a synced single-instant render also freezes WORK-lit motion and camera motion blur (shots 2 and 7 have moving cameras). If the M3 previs shows it, render WORK with motion blur plus a STROBE-only instant for synced frames (composite cost) on the shots that need it.
- **Orphaned comp outputs:** when a shot's frame range moves, old PNGs outside the new range stay in renders/png/sNN; build_edit.py (M6) must take frame ranges from shots.yaml, not from the folder.
- **Bake id scope:** the bake id covers kinematics, the bake scripts, the content clip, the asset, the plan and the Blender version. Render-worker code is deliberately not in it (a comment edit would otherwise force a full re-render); change the samples or rebuild the shot to force re-renders after a worker change that affects pixels.
