"""Compone un segmento del video complementario a partir de los fotogramas de Webots
(vista 3D view_*.jpg y cámaras cam<i>_*.jpg, cada 0.2 s) y del log del supervisor.

Uso: python make_video.py <dir_fotogramas|-> <log.csv> <salida.mp4> "<título>" "<subtítulo>"
     [--beta 30] [--fps 25] [--tmax 200] [--skip 2]
"""
import argparse
import glob
import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Wedge  # noqa: E402
from PIL import Image  # noqa: E402

COL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#17becf", "#bcbd22"]  # = colores en Webots
RED = "#d62728"
TGT = "#7a0000"
W, H, DPI = 1920, 1080, 100
STEP = 0.2       # s de simulación entre fotogramas


def load_log(path):
    a = np.genfromtxt(path, delimiter=",", names=True)
    n = sum(1 for c in a.dtype.names if c.startswith("beta"))
    return a, n


def img(path, shape, crop=None):
    if path and os.path.exists(path):
        try:
            im = Image.open(path).convert("RGB")
            if crop:
                w, h = im.size; cw = int(h * crop)
                if cw < w:
                    im = im.crop(((w - cw) // 2, 0, (w - cw) // 2 + cw, h))
            return np.asarray(im)
        except OSError:
            pass
    return np.full(shape + (3,), 30, np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames"); ap.add_argument("log"); ap.add_argument("out")
    ap.add_argument("title"); ap.add_argument("subtitle")
    ap.add_argument("--beta", type=float, default=30.0)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--tmax", type=float, default=200.0)
    ap.add_argument("--skip", type=float, default=2.0)
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--test", type=int, default=0, help="solo los primeros N fotogramas")
    a = ap.parse_args()

    L, N = load_log(a.log)
    t = L["t"]
    beta = np.stack([L[f"beta{i + 1}"] for i in range(N)], 1)
    dist = np.stack([L[f"d{i + 1}"] for i in range(N)], 1)
    X = np.stack([L[f"x{i + 1}"] for i in range(N)], 1)
    Y = np.stack([L[f"y{i + 1}"] for i in range(N)], 1)
    PH = np.radians(np.stack([L[f"phi{i + 1}"] for i in range(N)], 1))
    xt, yt = L["xt"], L["yt"]
    # orientación de cada cámara = rumbo del robot + montaje; se deduce del log
    bearing = np.arctan2(yt[:, None] - Y, xt[:, None] - X)
    cam_dir = bearing - np.radians(beta)

    fr = a.frames if a.frames != "-" else None
    nfr = int(round(min(a.tmax, t[-1]) / STEP)) + 1
    if a.test:
        nfr = min(nfr, a.test)

    plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor="#f2f2f2")
    # --- cabecera
    fig.text(0.012, 0.962, a.title, fontsize=24, weight="bold", va="center")
    fig.text(0.012, 0.922, a.subtitle, fontsize=15, va="center", color="#333")
    clock = fig.text(0.988, 0.962, "", fontsize=20, ha="right", va="center", family="DejaVu Sans Mono")
    # --- vista Webots
    axv = fig.add_axes([0.008, 0.285, 0.56, 0.61]); axv.axis("off")
    iv = axv.imshow(img(os.path.join(fr, "view_00000.jpg") if fr else None, (720, 1280), 1.65), aspect="auto")
    axv.text(0.01, 0.98, "Webots 3-D view (follows the target)", transform=axv.transAxes, va="top",
             color="w", fontsize=12, bbox=dict(fc="k", alpha=0.45, lw=0))
    # --- cámaras
    cams, camtxt, camax = [], [], []
    cw = 0.56 / N
    for i in range(N):
        ax = fig.add_axes([0.008 + i * cw + 0.003, 0.085, cw - 0.006, 0.15])
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(COL[i]); s.set_linewidth(4)
        cams.append(ax.imshow(img(None, (240, 320)), aspect="auto"))
        camtxt.append(ax.text(0.5, -0.04, "", transform=ax.transAxes, ha="center", va="top",
                              fontsize=12, color=COL[i], weight="bold"))
        ax.text(0.03, 0.95, f"camera {i + 1}", transform=ax.transAxes, va="top", color="w",
                fontsize=10, bbox=dict(fc=COL[i], alpha=0.8, lw=0))
        camax.append(ax)
    # --- vista superior
    axt = fig.add_axes([0.6, 0.575, 0.21, 0.33]); axt.set_aspect("equal")
    axt.set_title("Top view", fontsize=13)
    axt.plot(xt, yt, color="#bbb", lw=1, zorder=0)
    trail_t, = axt.plot([], [], color=TGT, lw=2.2)
    trails = [axt.plot([], [], color=COL[i], lw=1)[0] for i in range(N)]
    poly, = axt.plot([], [], color="#555", lw=1)
    dots = axt.scatter(np.zeros(N), np.zeros(N), c=COL[:N], s=40, zorder=5)
    tdot = axt.scatter([0], [0], c=TGT, s=60, marker="*", zorder=6)
    wedges = []
    for i in range(N):
        w = Wedge((0, 0), 3.5, 0, 1, color=COL[i], alpha=0.25, lw=0)
        axt.add_patch(w); wedges.append(w)
    axt.tick_params(labelsize=10)
    m_ = 7.5
    axt.set_xlim(np.nanmin(xt) - m_, np.nanmax(xt) + m_); axt.set_ylim(np.nanmin(yt) - m_, np.nanmax(yt) + m_)
    # --- zoom (marco del objetivo)
    axz = fig.add_axes([0.83, 0.575, 0.16, 0.33]); axz.set_aspect("equal")
    axz.set_title("Close-up, camera FOVs", fontsize=13)
    zpoly, = axz.plot([], [], color="#555", lw=1)
    zdots = axz.scatter(np.zeros(N), np.zeros(N), c=COL[:N], s=60, zorder=5)
    ztd = axz.scatter([0], [0], c=TGT, s=120, marker="*", zorder=6)
    zw = []
    for i in range(N):
        w = Wedge((0, 0), 6, 0, 1, color=COL[i], alpha=0.15, lw=0)
        axz.add_patch(w); zw.append(w)
    axz.tick_params(labelsize=9)
    # --- beta(t)
    axb = fig.add_axes([0.625, 0.285, 0.36, 0.17])
    axb.axhspan(-a.beta, a.beta, color="#2ca02c", alpha=0.08)
    axb.axhline(a.beta, color=RED, ls="--", lw=1); axb.axhline(-a.beta, color=RED, ls="--", lw=1)
    blines = [axb.plot([], [], color=COL[i], lw=1.3)[0] for i in range(N)]
    lim = max(45.0, min(100.0, np.nanmax(np.abs(beta)) * 1.1))
    axb.set_xlim(0, a.tmax); axb.set_ylim(-lim, lim)
    axb.set_ylabel(r"bearing $\beta_i$ (deg)"); axb.tick_params(labelbottom=False, labelsize=10)
    axb.text(0.005, 0.95, f"FOV limit ±{a.beta:.0f}°", transform=axb.transAxes, va="top",
             color=RED, fontsize=10)
    # --- d(t)
    axd = fig.add_axes([0.625, 0.07, 0.36, 0.17])
    dlines = [axd.plot([], [], color=COL[i], lw=1.3)[0] for i in range(N)]
    axd.set_xlim(0, a.tmax)
    axd.set_ylim(max(0, np.nanmin(dist) - 0.5), np.nanmax(dist) + 0.5)
    axd.set_ylabel(r"distance $d_i$ (m)"); axd.set_xlabel("time (s)"); axd.tick_params(labelsize=10)
    # --- métricas
    met = fig.text(0.6, 0.508, "", fontsize=12.5, va="center", family="DejaVu Sans Mono",
                   bbox=dict(fc="white", ec="#999", boxstyle="round,pad=0.35"))

    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k in range(nfr):
        tk = k * STEP
        j = min(len(t) - 1, int(np.searchsorted(t, tk + 1e-6)))
        if fr:
            iv.set_data(img(os.path.join(fr, f"view_{k:05d}.jpg"), (720, 1280), 1.65))
        for i in range(N):
            if fr:
                cams[i].set_data(img(os.path.join(fr, f"cam{i + 1}_{k:05d}.jpg"), (240, 320)))
            b = beta[j, i]
            ok = abs(b) <= a.beta
            camtxt[i].set_text(f"β = {b:+5.1f}°" + ("" if ok else "  TARGET LOST"))
            camtxt[i].set_color(COL[i] if ok else "k")
            camtxt[i].set_bbox(None if ok else dict(fc="#ffd400", ec="k", lw=1))
            for s in camax[i].spines.values():
                s.set_color(COL[i] if ok else "k"); s.set_linestyle("-" if ok else (0, (2, 1)))
        clock.set_text(f"t = {t[j]:6.1f} s   (×{a.fps * STEP:.0f})")
        # vista superior
        trail_t.set_data(xt[:j + 1], yt[:j + 1])
        for i in range(N):
            trails[i].set_data(X[max(0, j - 300):j + 1, i], Y[max(0, j - 300):j + 1, i])
        order = np.argsort(np.arctan2(Y[j] - yt[j], X[j] - xt[j]))
        px = np.r_[X[j, order], X[j, order[0]]]; py = np.r_[Y[j, order], Y[j, order[0]]]
        poly.set_data(px, py); zpoly.set_data(px, py)
        P = np.c_[X[j], Y[j]]
        dots.set_offsets(P); zdots.set_offsets(P)
        tdot.set_offsets([[xt[j], yt[j]]]); ztd.set_offsets([[xt[j], yt[j]]])
        for i in range(N):
            c = np.degrees(cam_dir[j, i])
            for w in (wedges[i], zw[i]):
                w.set_center((X[j, i], Y[j, i])); w.set_theta1(c - a.beta); w.set_theta2(c + a.beta)
        R = max(8.0, np.nanmax(dist[j]) + 2.5)
        axz.set_xlim(xt[j] - R, xt[j] + R); axz.set_ylim(yt[j] - R, yt[j] + R)
        # curvas
        for i in range(N):
            blines[i].set_data(t[:j + 1], beta[:j + 1, i])
            dlines[i].set_data(t[:j + 1], dist[:j + 1, i])
        # métricas acumuladas (sin el arranque)
        m = (t[:j + 1] > a.skip)
        if m.any():
            bb = np.abs(beta[:j + 1][m])
            fov = 100.0 * (bb <= a.beta).mean(0)
            txt = (f"in FOV so far (robots 1–" + str(N) + "): " + " ".join(f"{v:5.1f}%" for v in fov)
                   + f"\nmax |β| = {bb.max():5.1f}°   min margin = {a.beta - bb.max():+5.1f}°"
                   + f"   mean |d−d0| = {np.abs(dist[:j + 1][m] - 5.0).mean():4.2f} m")
        else:
            txt = "in FOV so far: (start-up transient excluded)\n "
        if a.delay > 0:
            txt += f"\ntarget estimate delayed by τ = {a.delay:.0f} s"
        met.set_text(txt)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        p.stdin.write(buf.tobytes())
    p.stdin.close(); p.wait()
    print("ok", a.out, nfr, "frames")


if __name__ == "__main__":
    main()
