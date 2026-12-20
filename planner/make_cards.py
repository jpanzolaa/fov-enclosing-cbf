"""Tarjetas de texto/figuras del video complementario (PNG 1920x1080) -> clips MP4.
Uso: python make_cards.py <dir_salida> <dir_png_figuras>"""
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

W, H, DPI = 1920, 1080, 100
BG = "#f2f2f2"
OUT, FIG = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)


def card(name, lines, secs, images=()):
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    for (x, y, txt, kw) in lines:
        d = dict(ha="center", va="center", fontsize=22, family="DejaVu Sans")
        d.update(kw)
        fig.text(x, y, txt, **d)
    for (path, rect) in images:
        ax = fig.add_axes(rect); ax.axis("off")
        ax.imshow(Image.open(path).convert("RGB"))
    png = os.path.join(OUT, name + ".png")
    fig.savefig(png, dpi=DPI, facecolor=BG); plt.close(fig)
    mp4 = os.path.join(OUT, name + ".mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", png, "-t", str(secs), "-r", "25",
                    "-vf", "fade=in:0:10,fade=out:st=%.2f:d=0.4" % (secs - 0.4),
                    "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", mp4], check=True)
    return mp4


B = dict(weight="bold")
card("00_title", [
    (0.5, 0.66, "Keeping a maneuvering target in view:\na predictive control-barrier-function filter\n"
                "for enclosing formations of fixed-camera unicycle robots", dict(fontsize=38, weight="bold",
                                                                                linespacing=1.4)),
    (0.5, 0.40, "John Petearson Anzola Anzola", dict(fontsize=28)),
    (0.5, 0.34, "Fundación Universitaria Los Libertadores, Bogotá, Colombia", dict(fontsize=20, color="#444")),
    (0.5, 0.18, "Supplementary video — Robotics and Autonomous Systems", dict(fontsize=20, style="italic",
                                                                              color="#444")),
], 6)

card("01_setup", [
    (0.5, 0.86, "The task", dict(fontsize=34, **B)),
    (0.5, 0.55,
     "Five Pioneer 3-DX robots enclose a target robot that drives on an ellipse (Webots R2027a).\n\n"
     "Each robot carries a fixed, rear-looking camera with a ±30° field of view (FOV):\n"
     "the robot can only see the target while the bearing |βᵢ| stays below 30°.\n\n"
     "The proposed controller (E) does not know the target's future path. It only measures\n"
     "the target pose and velocities and adjusts each robot's distance and angle online,\n"
     "through a predictive control-barrier-function (CBF) filter that keeps |βᵢ| ≤ 30° − 3°.\n\n"
     "Each clip shows the Webots view, the five on-board cameras, the top view with the\n"
     "camera FOVs, and the bearing and distance of every robot as the simulation runs.",
     dict(fontsize=23, linespacing=1.35)),
], 14)

card("10_none", [
    (0.5, 0.6, "1 · Rigid encirclement (no visibility handling)", dict(fontsize=34, **B)),
    (0.5, 0.45, "The formation shape and size are fixed. When the target turns,\n"
                "the bearings leave the ±30° band and the cameras lose the target.",
     dict(fontsize=24, linespacing=1.4)),
], 5)
card("20_A", [
    (0.5, 0.6, "2 · Offline planner with full knowledge of the path (baseline A)", dict(fontsize=34, **B)),
    (0.5, 0.45, "The formation scale is planned in advance, knowing the whole target trajectory.\n"
                "Visibility is kept, but by shrinking the formation well below the nominal 5 m.",
     dict(fontsize=24, linespacing=1.4)),
], 5)
card("30_E", [
    (0.5, 0.6, "3 · Proposed: predictive CBF filter (E), online", dict(fontsize=34, **B)),
    (0.5, 0.45, "No preview of the target path. Every robot keeps the target in view\n"
                "with a 3° margin, stays close to 5 m, and turns smoothly (≤ 3°/s rate bound).",
     dict(fontsize=24, linespacing=1.4)),
], 5)
card("40_delay", [
    (0.5, 0.6, "4 · Proposed filter with a 5 s delay in the target estimate", dict(fontsize=34, **B)),
    (0.5, 0.45, "The robots receive the target pose 5 s late. A short-horizon predictor\n"
                "integrates the target's unicycle model over the delay before the CBF filter.",
     dict(fontsize=24, linespacing=1.4)),
], 5)
card("50_mc", [
    (0.5, 0.93, "Monte Carlo study (100 random target paths per condition)", dict(fontsize=32, **B)),
    (0.27, 0.12, "Success rate vs. path curvature: E needs no preview and is\n"
                 "always successful below κ ≈ 0.13 m⁻¹ (34/34 paths)", dict(fontsize=18, linespacing=1.3)),
    (0.73, 0.12, "Delay: without prediction every method fails beyond τ ≈ 3 s;\n"
                 "with it, E keeps the best margin (84% success at τ = 2 s vs 42% without)", dict(fontsize=18, linespacing=1.3)),
], 12, images=[(os.path.join(FIG, "fig_envelope.png"), [0.03, 0.2, 0.46, 0.68]),
               (os.path.join(FIG, "fig_delay_mc_ab.png"), [0.51, 0.25, 0.47, 0.58])])
card("90_end", [
    (0.5, 0.65, "Code, Monte Carlo data and Webots worlds", dict(fontsize=32, **B)),
    (0.5, 0.52, "github.com/jpanzolaa/fov-enclosing-cbf", dict(fontsize=28, family="DejaVu Sans Mono")),
    (0.5, 0.44, "doi:10.5281/zenodo.25445785", dict(fontsize=28, family="DejaVu Sans Mono")),
], 6)
print("ok")
