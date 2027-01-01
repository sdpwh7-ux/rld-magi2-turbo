# MAGI-2 Turbo v0.3.0 · launch copy

**RLD Research** (RLD TECHNOLOGIES LLC) · [rldgo.com](https://rldgo.com) · [contact@rldgo.com](mailto:contact@rldgo.com)

## X thread

1/5 We threw out an 86.47 s MAGI-2 run. The camera passed a theater. The marquee read GFAND. Our new router saved 0.13 s per step and changed the sign. RLD Research tracked it down on a single 96 GB Blackwell.

2/5 The BF16 gate showed just 0.0283% relative L2 error on synthetic inputs. Switch back to FP32, keep the new expert kernels, and GRAND OPENING returns. With S1 and the two-layer probe, the corrected scene took 91.05 s against 228.57 s upstream.

3/5 MAGI-2 Turbo v0.3.0 adds native24_fast. Six Euler updates, no interpolation. Step 5 runs two layers, checks local video drift and audio drift, then predicts both velocities or finishes the pass. Step 6 always runs in full.

4/5 Four selected native clips passed the 4 fps and 12-frame review. 540P took 84.84–91.05 s. 720P took 207.22 s. Three of those runs used the discarded router and optional INT8 attention. The released defaults still need a separate timing.

5/5 We kept the failed clips in the index. Compare the marquee in takes 03 and 01, then look for the second blade in the short-grid knife test. Code, plots and the run ledger are at https://github.com/rld-research/rld-magi2-turbo

## Reddit

**A 0.0283% router error changed a theater sign in MAGI-2. Here are the controls we ran on one 96 GB Blackwell.**

At RLD Research we tested a BF16 approximation to the FP32 expert gate on the 482B model. The kernel saved 0.13 s per step. In a five-second pan, GRAND became GFAND. The corruption survived disabling prediction and changing the sparse schedule. Switching the router back restored the sign.

MAGI-2 Turbo v0.3.0 keeps the expert kernels and removes the approximate router. The new native24_fast preset keeps six Euler updates. At step five it probes two layers. If either video or audio drift reaches its threshold, the remaining layers run as usual.

The corrected sign took 91.05 s at native 24 fps, against 228.57 s upstream. The 720P head turn took 207.22 s against 545.74 s, with 83.32 GiB peak allocation. That 720P trial still used experimental routing and optional INT8 attention. We have no separate end-to-end timing of all release defaults together.

One seed, short clips, and scene-specific failures. The [trial ledger](../assets/measurements.csv) includes failures and the [media index](../assets/demos/DEMO_MANIFEST.md) lists paired videos and consecutive frames.

## 微信公众号

**灯牌上的一个错字，让我们删掉了每步能省 0.13 秒的路由核**

RLD Research 在单张 96 GB Blackwell 上测试 482B MAGI-2。五秒的影院横移镜头只用了 86.47 秒，视频和音频漂移都过了门限。放大连续 12 帧，招牌上的 GRAND 变成了 GFAND。

我们逐项撤回预测和稀疏调度，错字还在。最后固定六步全算，只把 BF16 近似路由换回 FP32，灯牌恢复了。再加回 S1 和第五步预测，原生 24 fps 用时 91.05 秒，上游为 228.57 秒。两行字都读得清。

MAGI-2 Turbo v0.3.0 新增 native24_fast。它保留六次更新，第五步先算两层。局部视频漂移和音频漂移有一项达到阈值，就接着算完。第六步始终全密。

入选的三段 540P 用时 84.84–91.05 秒，720P 转头用时 207.22 秒。四段复核均未见重影。转头和切葱的测速仍用了后来删除的路由和可选 INT8 注意力，只有灯牌用回原路由。完整默认组合尚未单独测速。

## 小红书

**把 GRAND 写错的那条视频，我们没算进成绩**

单张 96 GB Blackwell 跑 MAGI-2。镜头扫过影院，快版用了 86.47 秒，招牌写成 GFAND。合成测试里相对 L2 误差只有 0.0283% 的路由核，到了这段画面就露了馅。

换回原路由，保留新专家核和第五步预测。91.05 秒，原生 24 fps，零插帧。连续 12 帧都能读出 GRAND OPENING。上游同场景要 228.57 秒。

RLD Research 在 MAGI-2 Turbo v0.3.0 里删掉了这条近似路由。看对照视频可以先找第 5 组的 03 和 01，再看 02。三条视频把错字、修复、加回预测分开了。

[English report](hf_blog_en.md) · [中文实测](hf_blog_zh.md) · [Media index](../assets/demos/DEMO_MANIFEST.md)
