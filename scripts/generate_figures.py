#!/usr/bin/env python3
"""Build the five release figures from the paired runs and published review counts."""
import csv
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1] / "assets"
OUTPUT = ROOT / "figures"
mpl.rcParams.update({"svg.fonttype": "path", "svg.hashsalt": "rld-magi2", "text.parse_math": False,
                     "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
INK, MUTED, LINE = "#132940", "#465E73", "#D3DFE5"
TEAL, BLUE, RUST = "#007569", "#325C9C", "#A4412F"
PALE, COOL = "#E6F4F1", "#EDF3FA"
with (ROOT / "measurements.csv").open() as f:
    runs = list(csv.DictReader(f))


def chinese_font():
    if os.getenv("RLD_CJK_FONT"):
        return os.environ["RLD_CJK_FONT"]
    for family in ("Hiragino Sans GB", "Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei"):
        try:
            return findfont(FontProperties(family=family, weight=300), fallback_to_default=False)
        except ValueError:
            pass
    raise RuntimeError("Set RLD_CJK_FONT to a local Simplified Chinese font file")


CJK = chinese_font()


class Plate:
    def __init__(self, index, topic, zh, title, subtitle):
        self.fig = plt.figure(figsize=(8.4, 4.62), dpi=300)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, 1000), ylim=(550, 0))
        self.ax.set_axis_off()
        self.box(40, 26, 26, 5, TEAL)
        self.text(78, 29, f"RLD Research    /    MAGI-2    v0.3.0     /     {topic}", 13, TEAL, True)
        self.text(898, 29, zh, 16, INK, align="right", cn=True)
        self.text(960, 29, f"{index:02d}", 16, TEAL, True, "right")
        self.text(40, 77, title, 29, INK, True)
        self.text(40, 113, subtitle, 16, MUTED)
        self.rule(138)
        self.rule(483)
        self.text(40, 516, "RTX PRO 6000 Blackwell    /    96 GB    /    SM120", 14, MUTED)
        self.text(960, 516, "DMD2 v3     ·     Seed 20261231", 14, MUTED, align="right")

    def text(self, x, y, label, size=16, color=INK, bold=False, align="left", cn=False):
        return self.ax.text(x, y, label, fontsize=size * 0.6048, color=color,
                            fontproperties=FontProperties(fname=CJK) if cn else None,
                            weight="bold" if bold else "normal", ha=align, va="center")

    def rule(self, y):
        self.ax.plot([40, 960], [y, y], lw=.65, color=LINE, zorder=0)

    def box(self, x, y, w, h, color):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=color, linewidth=0))

    def save(self, name):
        self.fig.canvas.draw()
        bounds = self.fig.bbox
        boxes = []
        for t in self.ax.texts:
            b = t.get_window_extent()
            if not bounds.contains(*b.min) or not bounds.contains(*b.max) or any(b.overlaps(q) for q in boxes):
                raise ValueError(f"Check label placement in {name}: {t.get_text()}")
            boxes.append(b)
        for ext in ("svg", "png"):
            path = OUTPUT / f"{name}.{ext}"
            self.fig.savefig(path, dpi=300, metadata={"Date": None} if ext == "svg" else {})
            if path.stat().st_size >= 1_000_000:
                raise ValueError(f"Figure size exceeds limit: {path.name}")
        plt.close(self.fig)


def trial(inv, prefix):
    result, = [r for r in runs if r["invocation"] == str(inv) and r["run"].startswith(prefix)]
    return result


def sec(inv, prefix):
    return float(trial(inv, prefix)["total_s"])


def frontier():
    p = Plate(1, "LATENCY", "帧率与耗时", "The latency frontier at two source frame rates",
              "Wall seconds per clip, lower is faster. Each panel has its own time scale. The dashed line joins measured trade-offs.")
    for j, (res, limit, upstream, fast, turbo) in enumerate([
        ("540P", 240, 228.57, sec(3,"B15_540p_S1"), sec(3,"B04_540p_turbo")),
        ("720P", 560, 545.74, sec(4,"04_"), 138.01),
    ]):
        left = 40+j*476
        p.text(left, 164, res, 18, INK, True)
        p.text(left+72, 164, "Native 24 fps", 15, TEAL, True)
        x = lambda t: left+15+395*t/limit
        for y in [226, 325]:
            p.ax.plot([x(0), x(limit)], [y,y], color=LINE, lw=.7)
        p.ax.plot([x(turbo), x(fast)], [325,226], color=TEAL, lw=1.3, ls="--")
        for t in (0,limit//2,limit):
            p.text(x(t), 388, f"{t} s", 13, MUTED, align="center")
        p.ax.scatter(x(upstream),226,s=46,color=MUTED,zorder=4)
        p.text(x(upstream)+4,202,f"Upstream  {upstream:.2f}",15,MUTED,True,"right")
        p.ax.scatter(x(fast),226,s=62,color=TEAL,zorder=4)
        if not j:
            p.ax.plot([x(fast), x(sec(5,"02_"))], [226]*2, color=TEAL, lw=5)
            p.ax.scatter(x(111.62), 226, s=42, marker="s", color=BLUE, zorder=4)
            p.text(x(111.62)+10, 249, "Prior  111.62", 14, BLUE, True)
        p.text(x(fast)-6,202, "84.84–91.05" if not j else f"{fast:.2f}",16,TEAL,True,"right")
        p.text(left+176, 275, "native24_fast    2.51–2.69×" if not j else "native24_fast    2.634×", 17,TEAL,True)
        p.ax.scatter(x(turbo),325,s=58,color=BLUE,marker="D",zorder=4)
        p.text(x(turbo)+18,307,f"turbo   {turbo:.2f} s   /   " + ("3.64×" if not j else "3.95×   prior"),16,BLUE,True)
        p.text(left, 352, "12.5 fps → 25 fps     " + ("Warm estimate  ≈59.7 s  /  3.83×" if not j else "Earlier six-step measurement"),14,MUTED)
    p.rule(411)
    p.text(40,435,"Passing trial results across configurations. Only B20 at 91.05 s used the original router among the four fast trials.",15,INK)
    p.text(40,461,"The 207.22 s trial also used optional INT8 attention. The release disables both experimental paths by default.",15,MUTED)
    p.save("fig1_latency_frontier")


def profile():
    p = Plate(2, "W4_PROFILE", "单步耗时", "Attention and experts dominate the native baseline",
              "540P, original 24 fps path. Mean device time over six warm steps. Timed regions overlap, so the bars are not additive.")
    for x, label in ((40,"REGION"),(256,"GPU SECONDS PER STEP"),(956,"TIME")):
        p.text(x,163,label,13,MUTED,True,"right" if x==956 else "left")
    for i, (name, t) in enumerate([("Attention",8.41),("Experts",5.77),("Dense W4A8",1.91),
                                    ("Norms",.55),("mHC pre + post",.70),("Route",.31)]):
        y=198+i*41
        color=TEAL if i==0 else BLUE if i==1 else "#758DA4"
        p.text(40,y,name,17,INK,i<2)
        p.box(256,y-9,565,18,"#EFF3F6")
        p.box(256,y-9,565*t/9,18,color)
        p.text(955,y,f"{t:.2f} s",18,INK,True,"right")
    p.rule(432)
    p.text(40,458,"Mean step   17.37 s",16,TEAL,True)
    p.text(258,458,"The attention span includes projections and RoPE. Sol or dense attention alone took 5.532 s.",15,MUTED)
    p.save("fig2_gpu_profile")


def ablation():
    p=Plate(3,"ABLATION","重影与错字","Two failures, two different controls",
            "The grid comparison tracks repeated contours. The B20 comparison tracks letter shapes on a moving sign.")
    p.text(40,169,"A    /    Ghosting by denoising grid",19,INK,True)
    p.text(520,169,"B    /    Marquee text by router",19,INK,True)
    for i,(desc,n) in enumerate([("4 steps   ·   dense, 24 fps","0/2"),("5 steps   ·   native 24 fps","0/5"),
                                 ("5 steps   ·   raw 16 fps","0/4"),("6 steps   ·   dense, 24 fps","2/2"),
                                 ("6 steps   ·   late sparse, 24 fps","2/2"),("6 steps   ·   raw 12.5 fps","5/5")]):
        y=211+i*37
        color=RUST if i<3 else TEAL
        p.box(40,y-16,435,32,"#FBEEEA" if i<3 else PALE)
        p.text(52,y,desc,16)
        p.text(460,y,n+" clean",15,color,True,"right")
    p.text(520,209,"BF16 gate approximation",17,RUST,True)
    p.text(520,237,"0.0283% synthetic relative L2    /    0.13 s saved per step",15,MUTED)
    p.box(520,259,440,47,"#FBEEEA")
    p.text(535,282,"GFAND I I-PENNG",21,RUST,True)
    p.text(945,282,"FAIL",15,RUST,True,"right")
    p.text(520,335,"Original FP32 gate    /    route=None",17,TEAL,True)
    p.box(520,352,440,47,PALE)
    p.text(535,375,"GRAND OPENING",21,TEAL,True)
    p.text(945,375,"PASS",15,TEAL,True,"right")
    p.rule(420)
    p.text(40,442,"Panel A counts source clips. Four of five 25 fps exports passed the earlier interpolation review.",15,MUTED)
    p.text(40,464,"Panel B transcribes matched six-step trials 03 and 01. Trial 02 also passed with S1 and the two-layer probe.",15,MUTED)
    p.save("fig3_grid_and_router")


def memory():
    p=Plate(4,"ALLOCATOR","显存与清理","720P peak allocation held at 83.32 GiB",
            "B04 at native 24 fps. Both runs used S3 and Mode B. INT8 attention fell back in the first run and ran in the second.")
    for x,label in [(40,"CONFIGURATION"),(322,"WALL TIME"),(560,"ALLOCATED"),(794,"RESERVED")]:
        p.text(x,169,label,14,MUTED,True)
    for i,(tag,v) in enumerate([("03_",87.01),("04_",87.76)]):
        y=217+i*73
        color=BLUE if i==0 else TEAL
        p.text(40,y,"Tidy off   ·   Sol" if not i else "Lazy tidy   ·   INT8",18,color,True)
        for x,t,top,unit in [(322,sec(4,tag),230,"s"),(560,83.32,96,"GiB"),(794,v,96,"GiB")]:
            p.text(x,y,f"{t:.2f} {unit}",21,INK,True)
            p.box(x,y+19,156,7,"#E6ECF0")
            p.box(x,y+19,156*t/top,7,color)
    p.rule(344)
    p.text(40,378,"17.28 s",28,INK,True)
    p.text(40,410,"Observed wall-time gap",16,MUTED)
    p.text(342,378,"≈12.5 s",28,TEAL,True)
    p.text(342,410,"Estimated tidy contribution",16,MUTED)
    p.text(679,378,"0.00 GiB",28,BLUE,True)
    p.text(679,410,"Change in peak allocation",16,MUTED)
    p.text(40,456,"The allocator skips redundant cleanup only above 3 GiB free. Reserved memory increased by 0.75 GiB.",15,MUTED)
    p.save("fig4_tidy_memory")


def probe():
    p=Plate(5,"MODE B","双阈值探测","All four probes stayed below both drift limits",
            "Step 5 compares two layers with step 4. Either threshold triggers full computation. Step 6 always runs in full.")
    for x,label in [(40,"SCENE"),(242,"VIDEO L1   <   0.16"),(526,"AUDIO L1   <   0.35"),(953,"PROBE")]:
        p.text(x,166,label,14,MUTED,True,"right" if x==953 else "left")
    for i,(scene,inv,tag) in enumerate([("B04   /   540P",3,"B04_540p_S1"),("B15   /   540P",3,"B15_540p_S1"),
                                      ("B20   /   540P",5,"02_"),("B04   /   720P",4,"04_")]):
        row=trial(inv,tag)
        y=217+i*56
        p.text(40,y,scene,17,INK,True)
        for x,key,lim,col in [(242,"video_l1",.16,TEAL),(526,"audio_l1",.35,BLUE)]:
            v=float(row[key])
            p.box(x,y-6,151,12,"#E9EFF3")
            p.box(x,y-6,151*v/lim,12,col)
            p.box(x+150,y-10,2,20,INK)
            p.text(x+166,y,f"{v:.4f}",16,col,True)
        p.text(953,y,row["step5_s"]+" s",17,INK,True,"right")
    p.rule(420)
    p.text(40,443,"Video uses the largest local drift across 64-token blocks. Audio has a separate gate.",15,MUTED)
    p.text(40,465,"The four passing clips span different kernel settings. A probe hit alone cannot guarantee correct lettering.",15,MUTED)
    p.save("fig5_mode_b")


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    for build in (frontier, profile, ablation, memory, probe):
        build()
