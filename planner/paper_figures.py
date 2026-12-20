#!/usr/bin/env python3
"""Figuras del artículo (PDF vectorial) en ../paper/figures/.
Usa ../plans/*.json y ../results/*.csv; si existen ../logs/log_*.csv (Webots)
superpone las trayectorias medidas. Requiere numpy y matplotlib."""
import csv
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(ROOT, "paper", "figures")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, HERE)
import formation_planner as fp  # noqa: E402

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.grid": True,
                     "grid.alpha": .3, "lines.linewidth": 1.0,
                     "legend.fontsize": 7, "figure.dpi": 150})
COL = dict(A="#1f77b4", B="#ff7f0e", C="#2ca02c", D="#d62728", E="#9467bd",
           E1="#8c564b", none="#7f7f7f")
RC = plt.cm.tab10(np.arange(5))
W1, W2 = 3.5, 7.16           # ancho de columna y de página (in)


def load(name):
    with open(os.path.join(ROOT, "plans", f"plan_{name}.json")) as f:
        p = json.load(f)
    d = np.array(p["d"])
    th = np.array(p["theta"])
    return p, (np.broadcast_to(d, th.shape) if d.ndim == 1 else d), th


def rcsv(name):
    path = os.path.join(ROOT, "results", name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def log(tag):
    path = os.path.join(ROOT, "logs", f"log_{tag}.csv")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)
    print("->", name)


def fig_geometry():
    p, d, th = load("none")
    th0 = np.array(p["theta0"])
    b = math.radians(p["params"]["beta_deg"])
    fig, ax = plt.subplots(figsize=(W1, W1 * .9))
    ax.plot(0, 0, "o", color="k", ms=6)
    ax.annotate("", xy=(1.5, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->"))
    ax.text(1.6, -.3, r"$\phi_t$")
    for i, t in enumerate(th0):
        x, y = 5 * math.cos(t), 5 * math.sin(t)
        ax.plot(x, y, "s", color=RC[i], ms=5)
        ax.annotate("", xy=(x + .9, y), xytext=(x, y),
                    arrowprops=dict(arrowstyle="->", color=RC[i]))
        cam = t + math.pi
        for s in (-1, 1):
            ax.plot([x, x + 3.2 * math.cos(cam + s * b)],
                    [y, y + 3.2 * math.sin(cam + s * b)], color=RC[i], lw=.6)
        ax.text(x * 1.32, y * 1.32, rf"$\theta_{{0,{i + 1}}}={math.degrees(t):.0f}^\circ$",
                ha="center", va="center", fontsize=6.5)
    circ = plt.Circle((0, 0), 5, fill=False, ls="--", lw=.6, color="gray")
    ax.add_patch(circ)
    ax.text(2.0, 2.3, r"$d_0$", fontsize=8)
    ax.plot([0, 5 * math.cos(math.radians(36))], [0, 5 * math.sin(math.radians(36))],
            ":", color="gray", lw=.6)
    ax.set_aspect("equal"); ax.set_xlim(-9, 9); ax.set_ylim(-8.5, 8.5)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    save(fig, "fig_geometry.pdf")


def fig_baseline():
    p, d, th = load("none")
    t = np.array(p["t"]); beta = np.degrees(np.array(p["beta_planned"]))
    tx, ty, ph = (np.array(p["target"][k]) for k in ("x", "y", "phi"))
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.4))
    ax[0].plot(tx, ty, "k", lw=1.6, label="target")
    for i in range(5):
        ax[0].plot(tx + d[i] * np.cos(ph + th[i]), ty + d[i] * np.sin(ph + th[i]),
                   color=RC[i], label=f"robot {i + 1}")
    ax[0].set_aspect("equal"); ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("y (m)")
    ax[0].legend(ncol=2, loc="center")
    for i in range(5):
        ax[1].plot(t, beta[i], color=RC[i])
    for s in (-30, 30):
        ax[1].axhline(s, color="k", ls="--", lw=.7)
    ax[1].set_xlabel("t (s)"); ax[1].set_ylabel(r"$\beta_{i}$ (deg)")
    save(fig, "fig_baseline.pdf")


def fig_scale():
    rows = rcsv("fig4_escala.csv")
    if not rows:
        return
    keys = [k for k in rows[0] if k != "d0"]
    d0 = np.array([float(r["d0"]) for r in rows])
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    for i, k in enumerate(keys):
        ax.plot(d0, [float(r[k]) for r in rows], color=RC[i],
                label=k.replace("θ0=", r"$\theta_0$="))
    ax.set_xlabel(r"formation radius $d_0$ (m)")
    ax.set_ylabel("time with target in FOV (%)"); ax.legend()
    save(fig, "fig_scale_sweep.pdf")


def fig_strategies_xy():
    names = ["A", "B", "C", "D", "E"]
    fig, axs = plt.subplots(1, 5, figsize=(W2, 1.9), sharey=True)
    for ax, n in zip(axs, names):
        p, d, th = load(n)
        tx, ty, ph = (np.array(p["target"][k]) for k in ("x", "y", "phi"))
        ax.plot(tx, ty, "k", lw=1.2)
        lg = log(n)
        for i in range(5):
            ax.plot(tx + d[i] * np.cos(ph + th[i]), ty + d[i] * np.sin(ph + th[i]),
                    color=RC[i], lw=.7)
            if lg is not None:
                ax.plot(lg[f"x{i + 1}"], lg[f"y{i + 1}"], ":", color=RC[i], lw=.6)
        for k in range(0, len(tx), 400):
            px = tx[k] + d[:, k] * np.cos(ph[k] + th[:, k])
            py = ty[k] + d[:, k] * np.sin(ph[k] + th[:, k])
            o = np.argsort(np.array(p["theta0"]))
            ax.fill(px[o], py[o], fill=False, ec="gray", lw=.5)
        ax.set_aspect("equal"); ax.set_title(f"Strategy {n}", fontsize=8)
        ax.set_xlabel("x (m)")
    axs[0].set_ylabel("y (m)")
    save(fig, "fig_strategies_xy.pdf")


def fig_compare():
    names = ["A", "B", "C", "D", "E"]
    fig, ax = plt.subplots(2, 2, figsize=(W2, 4.0))
    for n in names:
        p, d, th = load(n)
        t = np.array(p["t"]); th0 = np.array(p["theta0"])[:, None]
        b = np.degrees(np.abs(np.array(p["beta_planned"]))).max(0)
        ax[0, 0].plot(t, b, color=COL[n], label=n)
        ax[0, 1].plot(t, d.min(0), color=COL[n], label=n)
        ax[1, 0].plot(t, np.degrees(np.abs(th - th0)).max(0), color=COL[n], label=n)
        w = np.degrees(np.abs(np.array(p["wr"]))).max(0)
        ax[1, 1].plot(t, w, color=COL[n], label=n)
    ax[0, 0].axhline(30, color="k", ls="--", lw=.7)
    ax[0, 0].set_ylabel(r"$\max_i|\beta_i|$ (deg)")
    ax[0, 1].set_ylabel(r"$\min_i d_i$ (m)")
    ax[1, 0].set_ylabel(r"$\max_i|\theta_i-\theta_{0,i}|$ (deg)")
    ax[1, 1].set_ylabel(r"$\max_i|\omega_i|$ (deg/s)")
    for a in ax.flat:
        a.set_xlabel("t (s)")
    ax[0, 0].legend(ncol=5, loc="lower center")
    save(fig, "fig_compare.pdf")


def fig_kappa_theta():
    pB, dB, _ = load("B"); pA, dA, _ = load("A")
    t = np.array(pB["t"])
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.3))
    ax[0].plot(t, pB["extra"]["kappa_wc"], "r--", label=r"$\kappa_{wc}$ (FOV limit)")
    ax[0].axhline(pA["extra"]["kappa_L"], color=COL["A"], label=r"$\kappa_L$ (strategy A)")
    ax[0].plot(t, 1 / dB[0], color=COL["B"], label=r"$\kappa_r$ (strategy B)")
    ax[0].axhline(0.2, color="gray", ls=":", label=r"$1/d_0$")
    ax[0].set_xlabel("t (s)"); ax[0].set_ylabel(r"$\kappa=1/d$ (1/m)"); ax[0].legend()
    pC, _, thC = load("C"); pD, _, thD = load("D")
    th0 = np.degrees(np.array(pD["theta0"]))
    for i in range(5):
        ax[1].plot(t, np.degrees(thD[i]) - th0[i], color=RC[i], label=f"robot {i + 1}")
        ax[1].axhline(np.degrees(thC[i, 0]) - th0[i], color=RC[i], ls=":", lw=.8)
    ax[1].set_xlabel("t (s)"); ax[1].set_ylabel(r"$\theta_i-\theta_{0,i}$ (deg)")
    ax[1].legend(ncol=2)
    save(fig, "fig_kappa_theta.pdf")


def fig_noise():
    r = rcsv("fig9_ruido_medianas.csv"); e = rcsv("fig9_ruido_E.csv")
    if not r:
        return
    s = [float(x["sigma"]) for x in r]
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.3))
    for k, n in (("a_margen_A_deg", "A"), ("c_margen_C_deg", "C"),
                 ("e_margen_B_deg", "B"), ("f_margen_D_deg", "D")):
        ax[0].plot(s, [float(x[k]) for x in r], "o-", ms=2.5, color=COL[n], label=n)
    if e:
        se = [float(x["sigma"]) for x in e]
        ax[0].plot(se, [float(x["mediana_margen_E_deg"]) for x in e], "s-", ms=2.5,
                   color=COL["E"], label="E")
        ax[0].plot(se, [float(x["mediana_margen_E1_deg"]) for x in e], "^--", ms=2.5,
                   color=COL["E1"], label="E (v1)")
    ax[0].axhline(0, color="k", lw=.7)
    ax[0].set_xlabel(r"noise level $\sigma$"); ax[0].set_ylabel(r"median of $\min(\beta-|\beta_i|)$ (deg)")
    ax[0].legend(ncol=2)
    ax[1].plot(s, [float(x["b_reduccion_dc_m"]) for x in r], "o-", ms=2.5, color=COL["A"],
               label=r"A: $d_c(0)-d_c(\sigma)$ (m)")
    a2 = ax[1].twinx()
    a2.plot(s, [float(x["d_cambio_thc_deg"]) for x in r], "o-", ms=2.5, color=COL["C"],
            label=r"C: $\max|\theta_c(0)-\theta_c(\sigma)|$ (deg)")
    ax[1].set_xlabel(r"noise level $\sigma$"); ax[1].set_ylabel("A: scale reduction (m)")
    a2.set_ylabel("C: angle change (deg)"); a2.grid(False)
    h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, loc="upper left")
    save(fig, "fig_noise.pdf")


def fig_delay():
    r = rcsv("fig10_retardos.csv")
    if not r:
        return
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.3), sharey=True)
    for a, model, title in ((ax[0], "pose", "(a) delayed target pose"),
                            (ax[1], "velocidades", "(b) delayed target velocities")):
        for n in "ABCDE":
            rr = [x for x in r if x["modelo"] == model and x["estrategia"] == n]
            if rr:
                a.plot([float(x["tau_s"]) for x in rr],
                       [float(x["max_abs_beta_deg"]) for x in rr], "o-", ms=2.5,
                       color=COL[n], label=n)
        a.axhline(30, color="k", ls="--", lw=.7)
        a.set_title(title, fontsize=8); a.set_xlabel(r"delay $\tau$ (s)")
    ax[0].set_ylabel(r"$\max_{i,t}|\beta_i|$ (deg)"); ax[0].legend()
    save(fig, "fig_delay.pdf")


def fig_ablation():
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.2))
    for n, lab in (("E1", "E (v1: 1° margin, no turn bound)"),
                   ("E", "E (v2: 3° margin, smoothed)")):
        p, d, th = load(n)
        t = np.array(p["t"])
        ax[0].plot(t, np.degrees(np.abs(np.array(p["beta_planned"]))).max(0),
                   color=COL[n], label=lab)
        ax[1].plot(t, np.degrees(np.abs(np.array(p["wr"]))).max(0), color=COL[n], label=lab)
    pt, _, _ = load("A")
    ax[1].plot(np.array(pt["t"]), np.degrees(np.array(pt["target"]["wt"])), "k",
               lw=1.4, label=r"target $\omega_t$")
    ax[0].axhline(30, color="k", ls="--", lw=.7)
    ax[0].set_ylabel(r"$\max_i|\beta_i|$ (deg)"); ax[1].set_ylabel(r"$\max_i|\omega_i|$ (deg/s)")
    for a in ax:
        a.set_xlabel("t (s)"); a.legend()
    save(fig, "fig_ablation.pdf")


def fig_mixed():
    names = [("M000", r"$\alpha=0$"), ("M050", r"$\alpha=0.5$"), ("M100", r"$\alpha=1$")]
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.2))
    for (n, lab), c in zip(names, ("#1b9e77", "#d95f02", "#7570b3")):
        p, d, th = load(n)
        t = np.array(p["t"]); th0 = np.array(p["theta0"])[:, None]
        ax[0].plot(t, d.min(0), color=c, label=lab)
        ax[1].plot(t, np.degrees(np.abs(th - th0)).max(0), color=c, label=lab)
    ax[0].set_ylabel(r"$d$ (m)"); ax[1].set_ylabel(r"$\max_i|\theta_i-\theta_{0,i}|$ (deg)")
    for a in ax:
        a.set_xlabel("t (s)"); a.legend()
    save(fig, "fig_mixed.pdf")


if __name__ == "__main__":
    for f in (fig_geometry, fig_baseline, fig_scale, fig_kappa_theta, fig_strategies_xy,
              fig_compare, fig_noise, fig_delay, fig_ablation, fig_mixed):
        f()
