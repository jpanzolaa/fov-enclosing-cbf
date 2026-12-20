#!/usr/bin/env python3
"""Figuras tipo Fig. 3, 5, 7 y 8 del artículo a partir de ../plans/*.json.
Si existen registros de Webots (../logs/log_<estrategia>.csv), también
superpone el beta medido en la simulación física.  Requiere numpy y matplotlib.
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
TITLES = dict(none="Formación rígida d0 = 5 m (sin estrategia)",
              A="IV-A Escala constante", B="IV-B Escala variable",
              C="IV-C Ángulos constantes", D="IV-D Ángulos variables")


def load(name):
    with open(os.path.join(ROOT, "plans", f"plan_{name}.json")) as f:
        return json.load(f)


def load_log(name):
    path = os.path.join(ROOT, "logs", f"log_{name}.csv")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def plot(name):
    p = load(name)
    log = load_log(name)
    t = np.array(p["t"])
    tx, ty, phi = (np.array(p["target"][k]) for k in ("x", "y", "phi"))
    d = np.array(p["d"])
    th = np.array(p["theta"])
    beta = np.degrees(np.array(p["beta_planned"]))
    b = p["params"]["beta_deg"]
    N = th.shape[0]
    cols = plt.cm.tab10(np.arange(N))

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(TITLES[name] + ("  (líneas finas: Webots)" if log else ""))
    a = ax[0, 0]
    a.plot(tx, ty, "k", lw=2, label="objetivo")
    for i in range(N):
        rx = tx + d * np.cos(phi + th[i])
        ry = ty + d * np.sin(phi + th[i])
        a.plot(rx, ry, color=cols[i], lw=1, label=f"robot {i + 1}")
        if log is not None and f"x{i + 1}" in log:
            a.plot(log[f"x{i + 1}"], log[f"y{i + 1}"], ":", color=cols[i])
    for k in range(0, len(t), 250):
        px = tx[k] + d[k] * np.cos(phi[k] + th[:, k])
        py = ty[k] + d[k] * np.sin(phi[k] + th[:, k])
        a.fill(px, py, fill=False, ec="gray", lw=0.6)
    a.set_aspect("equal"); a.set_xlabel("x (m)"); a.set_ylabel("y (m)")
    a.legend(fontsize=7)

    a = ax[0, 1]
    if name in ("none", "A", "B"):
        a.plot(t, 1 / d, "b", label="κ usado")
        if "kappa_wc" in p["extra"]:
            a.plot(t, p["extra"]["kappa_wc"], "r--", label="κ_wc (límite FOV)")
        if "kappa_L" in p["extra"]:
            a.axhline(p["extra"]["kappa_L"], color="g", label="κ_L")
        a.set_ylabel("κ = 1/d (1/m)"); a.legend(fontsize=8)
    else:
        for i in range(N):
            a.plot(t, np.degrees(th[i]), color=cols[i])
            a.axhline(p["theta0"][i] * 180 / np.pi, color=cols[i], ls=":")
        a.set_ylabel("θ_i (deg)  (punteado: θ0i)")
    a.set_xlabel("t (s)")

    a = ax[0, 2]
    for i in range(N):
        a.plot(t, beta[i], color=cols[i])
        if log is not None and f"beta{i + 1}" in log:
            a.plot(log["t"], log[f"beta{i + 1}"], color=cols[i], lw=0.5,
                   alpha=0.7)
    a.axhline(b, color="k", ls="--"); a.axhline(-b, color="k", ls="--")
    a.set_ylabel("β_ti (deg)"); a.set_xlabel("t (s)")

    a = ax[1, 0]
    for i in range(N):
        a.plot(t, p["vr"][i], color=cols[i], lw=1)
    a.plot(t, p["target"]["vt"], "k", lw=2)
    a.set_ylabel("v (m/s)"); a.set_xlabel("t (s)")

    a = ax[1, 1]
    for i in range(N):
        a.plot(t, np.degrees(p["wr"][i]), color=cols[i], lw=1)
    a.plot(t, np.degrees(p["target"]["wt"]), "k", lw=2)
    a.set_ylabel("ω (deg/s)"); a.set_xlabel("t (s)")

    a = ax[1, 2]
    a.axis("off")
    txt = [f"Estrategia: {name}", f"β = ±{b} deg, d0 = {p['params']['d0']} m",
           f"max|β| planificado = {np.abs(beta).max():.2f} deg",
           f"d en [{d.min():.2f}, {d.max():.2f}] m"]
    for k, v in p["extra"].items():
        if k != "kappa_wc":
            txt.append(f"{k}: {v}")
    if log is not None:
        bs = np.array([log[f"beta{i + 1}"] for i in range(N)])
        vis = np.mean(np.abs(bs) <= b, axis=1) * 100
        txt.append("Webots max|β| = %.2f deg" % np.abs(bs).max())
        txt.append("Webots % tiempo en FOV: " +
                   ", ".join(f"{v:.0f}" for v in vis))
    a.text(0, 1, "\n".join(txt), va="top", fontsize=9, family="monospace",
           wrap=True)
    fig.tight_layout()
    out = os.path.join(ROOT, "figures", f"fig_{name}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("->", out)


if __name__ == "__main__":
    for n in (sys.argv[1:] or ["none", "A", "B", "C", "D"]):
        plot(n)
