#!/usr/bin/env python3
"""Figuras y tablas del artículo para Robotics and Autonomous Systems.
Lee ../results/mc_S*.csv (mc_study.py) y escribe ../paper/figures/*.pdf y
../paper/tables/*.tex. Requiere numpy, pandas, scipy, matplotlib."""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mc_core as mc  # noqa: E402
import formation_planner as fp  # noqa: E402

ROOT = os.path.join(HERE, "..")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper", "figures")
TAB = os.path.join(ROOT, "paper", "tables")
os.makedirs(OUT, exist_ok=True)
os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.grid": True,
                     "grid.alpha": .3, "lines.linewidth": 1.0, "legend.fontsize": 7,
                     "figure.dpi": 150})
COL = {"rigid": "#7f7f7f", "A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c", "D": "#d62728",
       "CBF": "#8c564b", "E1": "#e377c2", "E": "#9467bd"}
LBL = {"rigid": "Rigid", "A": "A", "B": "B", "C": "C", "D": "D", "CBF": "Myopic CBF",
       "E1": "E (no smoothing)", "E": "E (proposed)"}
W1, W2 = 3.5, 7.16


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)
    print("->", name)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0, c - h), min(1, c + h)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def load(name):
    d = pd.read_csv(os.path.join(RES, f"mc_{name}.csv"))
    d["succ"] = d["pct_vis"] >= 99.999
    return d


# ----------------------------------------------------------- static safe set
def fig_safeset():
    beta_s = math.radians(27)
    th0 = math.radians(108)
    dev = np.radians(np.linspace(-60, 60, 361))
    ds = np.linspace(0.3, 8, 300)
    DV, DS = np.meshgrid(dev, ds)
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    cols = ["#9ecae1", "#4292c6", "#08519c"]
    for kap, c in zip((0.05, 0.10, 0.20), cols):
        b = fp.static_beta(1.0, kap, DS, th0 + DV, th0)
        ok = (np.abs(b) <= beta_s).astype(float)
        ax.contourf(np.degrees(DV), DS, ok, levels=[0.5, 1.5], colors=[c], alpha=0.45)
        ax.contour(np.degrees(DV), DS, ok, levels=[0.5], colors=[c], linewidths=0.8)
        ax.axhline(math.sin(beta_s) / kap, color=c, ls="--", lw=0.8)
        ax.plot([], [], color=c, lw=4, alpha=.6, label=f"$\\kappa_t={kap}$ m$^{{-1}}$")
    ax.set_xlabel(r"$\theta-\theta_0$ (deg)")
    ax.set_ylabel(r"$d$ (m)")
    ax.set_ylim(0.3, 8)
    ax.legend(loc="upper right", framealpha=.9)
    save(fig, "fig_safeset.pdf")


# --------------------------------------------------------------- S1
ORDER1 = ["rigid", "A", "B", "C", "D", "CBF", "E1", "E"]


def s1():
    d = load("S1")
    f = d[d.feasible == 1]
    # tabla
    rows = []
    e = d[d.strategy == "E"].set_index("seed")
    metrics = ["pct_vis", "margin_deg", "mean_dev_d", "mean_dev_th_deg", "max_w_deg",
               "min_dist_robots"]
    pv = {}
    for s in ORDER1:
        x = d[d.strategy == s].set_index("seed")
        n_feas = int(x.feasible.sum())
        xf = x[x.feasible == 1]
        k = int(xf.succ.sum())
        p, lo, hi = wilson(k, len(x))
        med = {m: (xf[m].median(), xf[m].quantile(.25), xf[m].quantile(.75)) for m in metrics}
        if s != "E":
            common = xf.index.intersection(e.index)
            try:
                pv[s] = stats.wilcoxon(e.loc[common, "pct_vis"], xf.loc[common, "pct_vis"],
                                       zero_method="zsplit").pvalue
            except ValueError:
                pv[s] = 1.0
        rows.append((s, n_feas, k, p, lo, hi, med))
    keys = [s for s in ORDER1 if s != "E"]
    adj = dict(zip(keys, holm([pv[s] for s in keys])))
    with open(os.path.join(TAB, "tab_s1.tex"), "w") as fo:
        for s, n_feas, k, p, lo, hi, med in rows:
            def m(key, fmt="{:.1f}"):
                a, b, c = med[key]
                return f"{fmt.format(a)} [{fmt.format(b)}, {fmt.format(c)}]"
            pstr = "--" if s == "E" else ("$<10^{-3}$" if adj[s] < 1e-3 else f"{adj[s]:.3f}")
            fo.write(f"{LBL[s]} & {n_feas} & {100 * p:.0f} ({100 * lo:.0f}--{100 * hi:.0f}) & "
                     f"{m('pct_vis')} & {m('margin_deg')} & {m('mean_dev_d', '{:.2f}')} & "
                     f"{m('mean_dev_th_deg')} & {m('max_w_deg')} & {pstr}\\\\\n")
    print("S1 table written; holm p:", {k: f"{v:.2g}" for k, v in adj.items()})
    # figura de cajas
    fig, ax = plt.subplots(2, 2, figsize=(W2, 4.2))
    spec = [("pct_vis", r"$\%_{\mathrm{vis}}$ (all robots)", (0, 101)),
            ("margin_deg", r"margin $\min(\beta-|\beta_i|)$ (deg)", (-60, 12)),
            ("mean_dev_d", r"mean $|d-d_0|$ (m)", None),
            ("max_w_deg", r"max robot turn rate (deg/s)", (0, 80))]
    for a, (m, lab, yl) in zip(ax.flat, spec):
        data = [f[f.strategy == s][m].values for s in ORDER1]
        bp = a.boxplot(data, sym="", widths=.6, patch_artist=True)
        for patch, s in zip(bp["boxes"], ORDER1):
            patch.set_facecolor(COL[s]); patch.set_alpha(.55)
        for i, (s, x) in enumerate(zip(ORDER1, data)):
            a.scatter(np.full(len(x), i + 1) + np.random.default_rng(0).uniform(-.18, .18, len(x)),
                      x, s=2, color=COL[s], alpha=.5)
        a.set_xticks(range(1, len(ORDER1) + 1), [LBL[s].replace(" (proposed)", "").replace(" (no smoothing)", "\nno smooth.") for s in ORDER1], fontsize=6.5)
        a.set_ylabel(lab)
        if yl:
            a.set_ylim(*yl)
        if m == "margin_deg":
            a.axhline(0, color="k", lw=.6)
    fig.tight_layout()
    save(fig, "fig_mc_s1.pdf")
    # envolvente
    bins = [0.05, 0.09, 0.13, 0.17, 0.21, 0.25]
    d["bin"] = pd.cut(d.kmax, bins, include_lowest=True)
    fig, ax = plt.subplots(figsize=(W1, 2.5))
    centers = 0.5 * (np.array(bins[:-1]) + np.array(bins[1:]))
    for j, s in enumerate(["rigid", "A", "B", "C", "D", "CBF", "E"]):
        ps, los, his = [], [], []
        for b in d["bin"].cat.categories:
            x = d[(d.strategy == s) & (d["bin"] == b)]
            p, lo, hi = wilson(int((x.succ & (x.feasible == 1)).sum()), len(x))
            ps.append(p); los.append(p - lo); his.append(hi - p)
        off = (j - 3) * 0.003
        ax.errorbar(centers + off, 100 * np.array(ps), yerr=np.clip(100 * np.array([los, his]), 0, None),
                    color=COL[s], marker="o", ms=3, capsize=2, lw=1.2 if s == "E" else .8,
                    label=LBL[s].replace(" (proposed)", ""))
    ax.axvline(math.sin(math.radians(27)) / 5.0, color="k", ls=":", lw=.8)
    ax.text(0.093, 50, r"$\sin\beta_s/d_0$", rotation=90, fontsize=6.5, va="center")
    ax.set_xlabel(r"curvature bound $\bar\kappa$ of the target path (m$^{-1}$)")
    ax.set_ylabel("success rate (%)")
    ax.legend(ncol=2, fontsize=6, loc="lower left")
    save(fig, "fig_envelope.pdf")
    # resumen numérico para el texto
    E = d[d.strategy == "E"]
    print("E success by bin:", E.groupby("bin", observed=False).succ.mean().round(2).to_dict())
    ok = E[E.succ].seed
    for s in ("A", "B", "E"):
        x = d[(d.strategy == s) & d.seed.isin(ok)]
        print(f"  on E-success paths {s}: dev_d median {x.mean_dev_d.median():.2f}, "
              f"min_dist_target {x.min_dist_target.median():.2f}")
    print("E hard infeasible % median/IQR", E.hard_infeas_pct.median(), E.hard_infeas_pct.quantile([.25, .75]).tolist(),
          "cpu ms", E.cpu_ms_step.median())
    c = d[d.strategy == "CBF"]
    print("CBF hard infeasible % median", c.hard_infeas_pct.median())


# ----------------------------------------------------------- S5 (elipse)
def s5():
    d = load("S5").set_index("strategy")
    with open(os.path.join(TAB, "tab_s5.tex"), "w") as fo:
        for s in ORDER1:
            r = d.loc[s]
            if r.feasible != 1:
                fo.write(f"{LBL[s]} & -- & -- & -- & -- \\\\\n")
                continue
            fo.write(f"{LBL[s]} & {r.pct_vis:.1f} & {r.margin_deg:.1f} & {r.mean_dev_d:.2f} & {r.max_w_deg:.1f}\\\\\n")
    print(d[["pct_vis", "margin_deg", "max_w_deg", "mean_dev_d", "mean_dev_th_deg"]].round(2))


def fig_myopic():
    tr = mc.ellipse_trajectory()
    out = {}
    for s in ("CBF", "E"):
        out[s] = mc.simulate(tr, s, seed=7918, return_logs=True)["logs"]
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.3))
    for s, L in out.items():
        ax[0].plot(L["t"], np.degrees(np.abs(L["beta"]).max(1)), color=COL[s], label=LBL[s])
        ax[1].plot(L["t"], np.degrees(np.abs(fp.wrap(L["th"] - L["th0"][None, :])).max(1)),
                   color=COL[s], label=LBL[s])
    ax[0].axhline(30, color="k", ls="--", lw=.7)
    ax[0].set_ylabel(r"$\max_i|\beta_i|$ (deg)")
    ax[1].axhline(45, color="k", ls=":", lw=.7)
    ax[1].set_ylabel(r"$\max_i|\theta_i-\theta_{0,i}|$ (deg)")
    for a in ax:
        a.set_xlabel("t (s)")
        a.legend(loc="upper left")
    ax[0].set_ylim(0, 100)
    save(fig, "fig_myopic.pdf")


# --------------------------------------------------------------- S2 ruido
def s2():
    d = load("S2")
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.3))
    for s in ("A", "B", "D", "CBF", "E"):
        x = d[(d.strategy == s) & (d.feasible == 1)]
        g = x.groupby("sigma")
        sig = sorted(x.sigma.unique())
        med = g.margin_deg.median().values
        q1, q3 = g.margin_deg.quantile(.25).values, g.margin_deg.quantile(.75).values
        ax[0].plot(sig, med, marker="o", ms=3, color=COL[s], label=LBL[s])
        ax[0].fill_between(sig, q1, q3, color=COL[s], alpha=.12)
        sr = [100 * wilson(int(gg.succ.sum()), len(d[(d.strategy == s) & (d.sigma == k)]))[0]
              for k, gg in g]
        ax[1].plot(sig, sr, marker="o", ms=3, color=COL[s], label=LBL[s])
        print("S2", s, "median margin", dict(zip(sig, np.round(med, 2))), "success", np.round(sr, 0))
    ax[0].axhline(0, color="k", lw=.6)
    ax[0].set_ylim(-15, 8)
    ax[0].set_ylabel("visibility margin (deg)")
    ax[1].set_ylabel("success rate (%)")
    for a in ax:
        a.set_xlabel(r"noise level $\sigma$")
    ax[1].legend(fontsize=6)
    save(fig, "fig_noise_mc.pdf")


# ------------------------------------------------------------ S3 retardo
def s3():
    d = load("S3")
    d["tau_hat"] = d.get("tau_hat", np.nan)
    r = d[d.seed != -1]
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.3))
    for s in ("A", "B", "D", "E"):
        for pred, ls in ((False, "--"), (True, "-")):
            x = r[(r.strategy == s) & (r.feasible == 1) & ((r.predictor == pred) | (r.tau == 0))
                  & (r.tau_hat.isna())]
            g = x.groupby("tau")
            taus = sorted(x.tau.unique())
            sr = [100 * gg.succ.mean() for _, gg in g]
            ax[0].plot(taus, sr, ls=ls, marker="o", ms=2.5, color=COL[s],
                       label=f"{s}{' + pred.' if pred else ''}")
            ax[1].plot(taus, g.margin_deg.median().values, ls=ls, marker="o", ms=2.5, color=COL[s])
            print("S3", s, "pred" if pred else "nopred", "success", np.round(sr, 0),
                  "median margin", np.round(g.margin_deg.median().values, 2))
    ax[0].set_ylabel("success rate (%)")
    ax[1].set_ylabel("median margin (deg)")
    ax[1].axhline(0, color="k", lw=.6)
    ax[1].set_ylim(-40, 8)
    ax[0].legend(fontsize=5.5, ncol=2)
    for a in ax[:2]:
        a.set_xlabel(r"delay $\tau$ (s)")
    # cota de la Proposición 3 frente al error real (elipse)
    tr = mc.ellipse_trajectory(dt=0.01)
    av = np.abs(np.gradient(tr["vt"], 0.01)).max()
    aw = np.abs(np.gradient(tr["wt"], 0.01)).max()
    vb = tr["vt"].max()
    taus = np.linspace(0, 5, 51)
    dmin = 3.1
    b0 = np.degrees(np.arcsin(np.minimum(1, vb * taus / dmin)))
    b1 = np.degrees(np.arcsin(np.minimum(1, (0.5 * av * taus ** 2 + vb * aw * taus ** 3 / 6) / dmin)))
    emp0, emp1 = [], []
    for tau in taus:
        s_ = int(round(tau / 0.01))
        e0 = e1 = 0.0
        for k in range(s_, len(tr["t"]), 100):
            j = k - s_
            e0 = max(e0, math.hypot(tr["x"][k] - tr["x"][j], tr["y"][k] - tr["y"][j]))
            x, y, _, _, _ = mc.predict_pose(tr["x"][j], tr["y"][j], tr["phi"][j], tr["vt"][j],
                                            tr["wt"][j], 0, 0, tau, nsub=40)
            e1 = max(e1, math.hypot(tr["x"][k] - x, tr["y"][k] - y))
        emp0.append(math.degrees(math.asin(min(1, e0 / dmin))))
        emp1.append(math.degrees(math.asin(min(1, e1 / dmin))))
    ax[2].plot(taus, b0, "k--", label="bound, no pred.")
    ax[2].plot(taus, emp0, color="0.5", lw=2.5, alpha=.5, label="actual, no pred.")
    ax[2].plot(taus, b1, "k-", label="bound, pred.")
    ax[2].plot(taus, emp1, color="C2", lw=2.5, alpha=.5, label="actual, pred.")
    ax[2].axhline(3, color="r", ls=":", lw=.8)
    ax[2].set_yscale("log")
    ax[2].set_ylim(1e-2, 100)
    ax[2].set_xlabel(r"delay $\tau$ (s)")
    ax[2].set_ylabel(r"$\arcsin(\|e_t\|/d_{\min})$ (deg)")
    ax[2].legend(fontsize=5.5)
    fig.tight_layout()
    save(fig, "fig_delay_mc.pdf")
    m = r[(r.strategy == "E") & r.tau_hat.notna()]
    for th, g in m.groupby("tau_hat"):
        print(f"S3 mismatch tau=2 tau_hat={th}: success {100 * g.succ.mean():.0f}% median margin {g.margin_deg.median():.2f}")
    el = d[d.seed == -1]
    print(el[el.tau_hat.isna()].pivot_table(index="tau", columns=["strategy", "predictor"],
                                            values="pct_vis").round(1))


# ------------------------------------------------------------- S4 escala
def s4():
    d = load("S4")
    db = load("S4b")
    panels = [("rigid", d, "Rigid"), ("A", d, "A (oracle)"), ("D", d, "D (oracle)"),
              ("E", d, "E, aligned"), ("E", db, "E, staggered")]
    fig, ax = plt.subplots(1, 5, figsize=(W2, 1.85), sharey=True)
    for a, (s, src, title) in zip(ax, panels):
        x = src[src.strategy == s]
        P = x.assign(ok=x.succ & (x.feasible == 1)).pivot_table(index="N", columns="beta_deg",
                                                                values="ok", aggfunc="mean")
        im = a.imshow(100 * P.values, vmin=0, vmax=100, cmap="viridis", aspect="auto",
                      origin="lower")
        for i in range(P.shape[0]):
            for j in range(P.shape[1]):
                a.text(j, i, f"{100 * P.values[i, j]:.0f}", ha="center", va="center", fontsize=6,
                       color="w" if P.values[i, j] < .6 else "k")
        a.set_xticks(range(P.shape[1]), [f"{int(b)}" for b in P.columns])
        a.set_yticks(range(P.shape[0]), [str(n) for n in P.index])
        a.set_title(title, fontsize=7.5)
        a.set_xlabel(r"$\beta$ (deg)")
        a.grid(False)
        print("S4", title, (100 * P).round(0).to_dict())
    ax[0].set_ylabel("N")
    fig.colorbar(im, ax=ax, shrink=.9, label="success (%)")
    save(fig, "fig_scal.pdf")
    E = d[d.strategy == "E"]
    print("S4 E cpu ms by N", E.groupby("N").cpu_ms_step.median().round(3).to_dict())
    Eb = db[db.strategy == "E"]
    ok = Eb[Eb.succ]
    print("staggered E dev_d med", ok.mean_dev_d.median(), "min dist robots by N", ok.groupby("N").min_dist_robots.median().round(2).to_dict())


if __name__ == "__main__":
    todo = sys.argv[1:] or ["safeset", "s5", "s1", "myopic", "s2", "s3", "s4"]
    fn = dict(safeset=fig_safeset, s5=s5, s1=s1, myopic=fig_myopic, s2=s2, s3=s3, s4=s4)
    for t in todo:
        fn[t]()
