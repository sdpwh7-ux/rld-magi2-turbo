# The router that changed GRAND to GFAND

**RLD Research** (RLD TECHNOLOGIES LLC) · [rldgo.com](https://rldgo.com) · [contact@rldgo.com](mailto:contact@rldgo.com)

MAGI-2 Turbo v0.3.0 · 482B parameters · one 96 GB RTX PRO 6000 Blackwell

At 86.47 seconds, the B20 trial looked like a keeper. It rendered five seconds of native 24 fps video. The motion probe passed. The camera swept past a theater and the marquee read `GFAND`.

We discarded that result. With the original router, the same scene took **91.05 seconds** against **228.57 seconds** upstream. We could read `GRAND OPENING / RLD LABS` through the sweep. The extra letters in a benchmark log turned out to matter less than the ones on the sign.

## Two visual tests caught two different failures

Our first failure was a knife. In a four-frame contact sheet, the second edge looked like a highlight. In consecutive frames, two blades tracked the same scallion. Sampling four instants loses the motion that distinguishes a persistent double exposure from a reflection. Downscaling also hides the gap between the edges.

We inspected source frames before interpolation. None of four raw 16 fps controls passed. Five denoising steps at native 24 fps failed on all five clips. Four steps at 24 fps failed twice even with dense attention. On the six-step grid, dense and late-sparse native controls each passed twice. All five raw 12.5 fps clips passed. That implicated the shortened grid in this set. The 25 fps export had a separate limitation. GPU RIFE 4.25 Lite blurred a basketball at takeoff in B14 frames 063 and 065, two of 126. The source clip was clean.

![Source-grid experiments and the B20 router control](../assets/figures/fig3_grid_and_router.png)

The next review combined playback sampled at 4 fps with twelve consecutive high-resolution frames at peak motion. In B20 the outlines were stable, but the letters changed. We reran the scene with prediction disabled, then with the earlier sparse schedule. Both still failed with the experimental router. The decisive comparison used the same six-step native path with one change to the gate.

| B20 trial in invocation 5 | Router | Schedule and prediction | Readout |
|---|---|---|---|
| 03 | BF16 pair approximation | Late sparse, full evaluations | `GFAND I I-PENNG` |
| 01 | Original FP32 | Late sparse, full evaluations | `GRAND OPENING / RLD LABS` |
| 02 | Original FP32 | S1, Mode B | Correct across all 12 frames |

Trial 01 included a cold load. Its 391.33 s wall time makes it useful for visual comparison only. The rejected `route4_kernel` saved about 0.13 s per step. Its synthetic relative L2 error was 0.0283%, yet roughly 1.1 in 100,000 expert assignments changed. Near a top-k boundary, a small change in a score can send the token to a different expert. The release fixes `route=None` and retains the existing GPU routing path.

## Where a step spent its time

![Overlapping GPU regions on the earlier native baseline](../assets/figures/fig2_gpu_profile.png)

The previous native 540P path averaged 17.37 s over six warm steps. Attention occupied 8.41 s including projections and RoPE. The attention operation alone took 5.532 s. Experts took 5.77 s on device and 6.48 s on the host, including a wait for streamed weights. Dense projections overlap the attention interval. Adding these bars would count some work twice.

We kept the `W4_MOE` expert changes. The two unpack kernels prepare row-scaled INT8 weights. The up projection uses grouped tiles, and the down projection reuses the existing kernel. With routing fixed, the expert comparison went from **10.945 to 8.548 ms**, a **1.280×** speedup. The tested outputs agreed bit for bit, with 0.0000% relative L2 and no additional peak allocation. This comparison says nothing about bitwise identity of a complete generated clip.

B04 native 540P sampling fell from 105.147 to 97.568 s in the early integrated trial. That 7.6 s difference includes the experimental router. The engineering report estimates about 2.4 s per step at 720P for the expert change. We dropped `W4_GRAPH` after a gain of roughly 0.05 s per clip. Dense FP8 and dense NVFP4 showed 3.76% and 13.45% error respectively. Both stay out of the release.

## Keeping the sixth update

`native24_fast` keeps the official `train6` sigma points. The first two updates and the last one use the dense threshold. For steps 3, 4 and 5, the 540P S1 schedule keeps 40%, 25% and 30% of eligible video KV blocks. The 720P S3 schedule keeps 35%, 22% and 27%. Blocks in `[V//64, valid//64+1)` remain available, including the block shared by the end of the video and the start of audio. Every step keeps six experts per token and head.

TaylorSeer Mode B stores the joint video and audio velocities at steps 3 and 4. At step 5 it runs two layers and compares their output with the same point at step 4. We use the largest relative L1 change across 64-token video blocks so a short local movement cannot vanish into a frame average. Audio gets a separate test.

When video drift is below 0.16 **and** audio drift is below 0.35, we use `v5 = v4 + 0.5 × (v4 − v3)` for each stream. Otherwise we continue that forward pass through the remaining layers. Step 6 always computes a full dense refinement. Prediction cuts work inside an update while leaving all six Euler intervals in place.

![Video and audio drift in four passing trials](../assets/figures/fig5_mode_b.png)

All four selected trials took the prediction branch. The probe cost about 0.55 s at 540P and 1.24 s at 720P. The failed B20 clip also passed the drift test. A velocity gate cannot check spelling.

## The 720P memory result

![Two allocator runs with different attention backends](../assets/figures/fig4_tidy_memory.png)

At 720P we skipped per-layer `torch.cuda.empty_cache()` calls whenever free memory exceeded 3 GiB. Peak allocation held at **83.32 GiB**. Peak reservation increased from 87.01 to 87.76 GiB. The wall clock went from 224.50 to 207.22 s. The attention backend also changed from Sol to exact-sink INT8. The report attributes approximately 12.5 s to lazy cleanup. The measured 17.28 s gap covers both changes.

The optional `comfy_kitchen.int8_attention` path passed a 1.5% relative L2 gate on B04, B15 and B04 at 720P. On B20 it reached 1.65% without exact sink handling and 1.68% with it. Both fell back. The old experiment disabled the backend for subsequent requests. In v0.3.0, `--w4-attn` opts into exact-sink calibration, and failures affect only that tensor layout within the request. Sol remains the default.

## Reading the latency chart

![Passing observations at two resolutions and two delivery clocks](../assets/figures/fig1_latency_frontier.png)

The four selected native fast trials passed the visual review without visible ghosting. At 540P, B04 took 87.05 s, B15 took 84.84 s and B20 took 91.05 s, a range of **2.51–2.69×**. B04 at 720P took **207.22 s against 545.74 s (2.634×)**. The first two 540P trials and the 720P trial used the discarded router and optional attention. B20 used the original gate and Sol. Only the 720P trial enabled lazy cleanup. No run in this set measured the complete shipped defaults together.

The full-evaluation native trial took 107.01 s (2.136×). Its warm estimate is 104.5 s (2.19×). Turbo sampled in 53.68 s and wrote both source and interpolated outputs in 62.74 s total (3.643×). A warm single export is estimated at 59.7 s (3.83×). Both trials used experimental routing. The 720P turbo figure of 138.01 s (3.95×) comes from the earlier six-step review.

These are single-seed observations on MAGI-2 DMD2 v3, seed `20261231`, using 896 × 512 and 1280 × 720. The fastest rows depend on the scene, the text encoder cache and the export path. Use the [trial ledger](../assets/measurements.csv) to compare like settings and the [media index](../assets/demos/DEMO_MANIFEST.md) to find the failed sign alongside the corrected one.

[Install and select a preset](../README.md) · [中文技术报告](hf_blog_zh.md)
