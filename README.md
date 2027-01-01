# RLD MAGI-2 Turbo · v0.3.0

**RLD Research** (RLD TECHNOLOGIES LLC) · [rldgo.com](https://rldgo.com) · [contact@rldgo.com](mailto:contact@rldgo.com)

**Generate five seconds of native 24 fps video with MAGI-2 (482B) on a single 96 GB Blackwell.** The new `native24_fast` preset retains six Euler updates. At update five it measures motion in the video and audio representations before deciding whether to predict the velocity. All native presets deliver 120 frames without interpolation.

A moving theater sign determined what shipped. An experimental router saved 0.13 s per step and turned `GRAND OPENING` into `GFAND I I-PENNG`. With the original gate, the 540P clip passed at **91.05 s (2.51×)**, including the prediction. We removed the replacement router from every preset.

[Engineering note](docs/hf_blog_en.md) · [中文技术报告](docs/hf_blog_zh.md) · [26 trials](assets/measurements.csv) · [Media and checksums](assets/demos/DEMO_MANIFEST.md)

## Choose a preset

| Preset | Source → output | Resolutions | Video KV retained at steps 1–6 | Step 5 |
|---|---|---|---|---|
| [turbo](rld_magi2_turbo/presets/turbo.json) (default) | 12.5 → 25 fps | 540P, 720P | Dense throughout | Full |
| [native24_fast](rld_magi2_turbo/presets/native24_fast.json) | 24 → 24 fps | 540P | S1 `[0,0,0.40,0.25,0.30,0]` | Mode B |
| Same preset with `--resolution 720p` | 24 → 24 fps | 720P | S3 `[0,0,0.35,0.22,0.27,0]` | Mode B |
| [native24](rld_magi2_turbo/presets/native24.json) | 24 → 24 fps | 540P | `[0,0,0,0.30,0.35,0]` | Full |
| [native24_pure](rld_magi2_turbo/presets/native24_pure.json) | 24 → 24 fps | 540P | Dense throughout | Full |

The three existing names remain valid. Choose `native24` to compute every velocity or `native24_pure` for a dense reference. Both avoid interpolation and prediction. The dense reference keeps the INT8 expert implementation. Bitwise agreement refers to the expert kernel comparison on tested inputs only.

All profiles require `train6`, Euler, batch one, `k=6` and `tau=-2.0`. Zero selects the dense threshold. Positive ratios apply to eligible video KV blocks. The interval `[V//64, valid//64+1)` protects the mixed boundary, audio, text and learned sink. Steps 1, 2 and 6 always run dense. The fast preset supports text-to-video only.

## What the trials measured

Each row below is a five-second request on one RTX PRO 6000 Blackwell Server Edition, SM120, with DMD2 v3 and seed `20261231`. Wall times include delivery. Upstream took 228.57 s at 896 × 512 and 545.74 s at 1280 × 720.

| Path and scene | Wall time | Speedup | Router and attention in that trial |
|---|---:|---:|---|
| Native fast 540P · B04 head turn | 87.05 s | 2.626× | Experimental router, INT8 |
| Native fast 540P · B15 knife | 84.84 s | 2.694× | Experimental router, INT8 |
| Native fast 540P · B20 sign | 91.05 s | 2.510× | Original router, Sol |
| Native fast 720P · B04 | 207.22 s | 2.634× | Experimental router, exact-sink INT8, lazy tidy |
| Native full evaluations 540P · B04 | 107.01 s | 2.136× | Experimental router, Sol |
| Turbo 540P · B04, two exports | 62.74 s | 3.643× | Experimental router, Sol after fallback |
| Turbo 720P · B04 | 138.01 s | 3.95× | Earlier six-step reference |

**Read these as trial results across configurations.** The release locks `route=None`, enables `W4_TIDY=1` and leaves `W4_ATTN` off. Of the four fast rows only B20 used the original router, and only the 720P row enabled lazy tidy. The final combination has no separate end-to-end measurement. The warm 540P estimates are 104.5 s (2.19×) for native full evaluations and about 59.7 s (3.83×) for a single turbo export. Turbo sampling alone took 53.68 s. There is no new dense reference timing.

![Wall times by resolution, source frame rate and configuration](assets/figures/fig1_latency_frontier.png)

### What passed inspection

The four selected native fast clips showed no visible ghosting during 4 fps review and inspection of 12 consecutive frames around peak motion. The earlier **86.47 s** B20 attempt failed on lettering. The [trial ledger](assets/measurements.csv) retains the failed runs. The small sample and single seed limit what these results establish.

In the earlier turbo review, 5/5 source clips and 4/5 interpolated exports passed. On the B14 basketball jump, the ball blurred in two of 126 frames, both synthesized by RIFE (063 and 065). Use a native preset to avoid that interpolation path. B14 has no paired native result.

### Runtime safeguards

- `W4_MOE` uses fused unpacking and INT8 expert kernels on SM120. The expert test went from 10.945 to 8.548 ms (1.280×), with 0.0000% relative L2 error and 0.00 GiB additional allocation.
- TaylorSeer Mode B probes two layers. It predicts step five only when maximum local video drift is below 0.16 and audio drift is below 0.35. Otherwise the same forward pass continues. Step six runs in full.
- `W4_TIDY` skips redundant cleanup above 3 GiB free. Peak allocation in the 720P pair held at 83.32 GiB. The estimated 12.5 s saving includes uncertainty because attention also changed.
- `--w4-attn` opts into exact-sink INT8 on eligible dense steps, except in the pure reference. Calibration at or above 1.5% relative L2 falls back to Sol for that shape in that request. B20 reached 1.65–1.68% in the two experimental variants.

## Install and patch

Use the Python environment running [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) at commit `4fe39197dec399989f9baae381868495d6822dd1`. Install CUDA-enabled PyTorch, FFmpeg with NVENC and ffprobe. The trials used PyTorch `2.14.1+cu130`, Triton `3.8.0` and comfy-kitchen `0.2.45`. From this checkout run

```sh
python -m pip install -e '.[cuda]'
rld-magi2-patch --version
rld-magi2-patch --repo /path/to/MAGI-2-ComfyUI --preset native24_fast --resolution 720p
rld-magi2-patch --repo /path/to/MAGI-2-ComfyUI --status
```

Omitting both selectors chooses `turbo` at 540P. Reapply to change the preset and restart ComfyUI after each change. Restore the originals with `rld-magi2-patch --repo /path/to/MAGI-2-ComfyUI --revert`.

Keep the host workflow at six steps and match its dimensions to the selected preset. The patch configures sampling. Decoding and export remain separate. For turbo, set `RLD_RIFE_DIR` to the pinned RIFE 4.25 Lite files listed in [rife_gpu.py](rld_magi2_turbo/rife_gpu.py).

## Python API

Import the patched host pipeline first. Use `load_preset` to inspect the configuration and `enable` to set it for sequential requests in the current process.

```python
from rld_magi2_turbo import enable, load_preset

preview = load_preset("native24_fast", resolution="720p")
cfg = enable("native24_fast", resolution="720p", attention=False)
options = cfg.sample_kwargs()

def deliver(frames, audio, destination):
    return cfg.render(frames, audio, destination, keep_native=True)
```

Pass `**options` alongside the model bundle, conditioning and seed to `pipeline.sample_latents`. Use `cfg.tile_size` for decoding (0 at 540P, 512 at 720P). The preset specifies 64 GiB VRAM cache, 78 GiB RAM cache, 128 experts per batch and a token chunk of 16384. Pass untrimmed decoded RGB frames and the stereo 44.1 kHz EAR audio dictionary to `deliver`. Turbo trims to 63 frames, then GPU RIFE produces 126 at 25 fps (5.04 s). Native output lasts 5.00 s. The renderer muxes stereo 48 kHz AAC.

## Offline checks

```sh
python -m pip install -e '.[dev]'
python -m pytest
python scripts/generate_figures.py
python scripts/audit_sanitize.py
```

Tests use CPU kernel interpretation and a synthetic host. They do not validate GPU performance. Figure generation requires a local Simplified Chinese font such as Noto Sans CJK SC. Set `RLD_CJK_FONT` to the font file if necessary. [Five SVG and 300 DPI PNG pairs](assets/figures/) cover latency, profiling, ablations, memory and the prediction gate.

## License

[MIT](LICENSE) covers the code. No weights are included. Obtain [MAGI-2](https://github.com/SandAI-org/MAGI-2) under its MAGI Model Community License Agreement. [RIFE](https://github.com/HolyWu/vs-rife), ComfyUI and comfy-kitchen retain their respective licenses.
