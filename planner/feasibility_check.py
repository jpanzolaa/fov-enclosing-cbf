#!/usr/bin/env python3
"""Verificación empírica de la Proposición 2 (factibilidad recursiva fuera de
una capa límite): en cada paso se prueba el candidato desplazado
mu' = (1 - Delta/H) mu_k en el problema del paso k+1."""
import csv, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mc_core as mc, formation_planner as fp

def check(tr, gamma=0.3):
    sub = mc.subsample(tr)
    th0 = np.radians(fp.P["theta0_deg"])
    cbf = mc.CBFBatch(th0, 5.0, math.radians(30)); cbf.warm_start(sub["vt"][0], sub["wt"][0])
    rows = []
    prev = None
    for k in range(len(sub["t"])):
        kk = max(k - 5, 0)
        dv = (sub["vt"][k] - sub["vt"][kk]) / ((k - kk) * 0.1) if k > kk else 0.0
        dw = (sub["wt"][k] - sub["wt"][kk]) / ((k - kk) * 0.1) if k > kk else 0.0
        if prev is not None:
            mu_s = prev * (1 - 0.1 / cbf.H)
            v = cbf.hard_violation(sub["vt"][k], sub["wt"][k], dv, dw, 0.1, mu_s)
            hplus = v["h0"]       # h(xi_{k+1}, mu_k)
            for i in range(cbf.N):
                tot = v["a"][i] + v["b"][i] + v["c"][i] + v["rate"][i]
                rows.append((math.degrees(hplus[i]), tot <= 1e-10, math.degrees(v["a"][i]),
                             math.degrees(v["b"][i]), math.degrees(v["c"][i]), v["rate"][i] > 0,
                             np.hypot(prev[i, 0], cbf.d[i] * prev[i, 1])))
        cbf.step(sub["vt"][k], sub["wt"][k], dv, dw, 0.1)
        prev = cbf.u.copy()
    return rows

if __name__ == "__main__":
    out = []
    for seed in [-1] + list(range(1001, 1051)):
        tr = mc.ellipse_trajectory() if seed < 0 else mc.random_trajectory(seed, krange=(0.06, 0.15))
        for r in check(tr):
            out.append((seed,) + r)
    with open(os.path.join(HERE, "..", "results", "feasibility_shifted.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["seed", "h_plus_deg", "shifted_feasible", "viol_a_deg", "viol_b_deg", "viol_c_deg", "rate_viol", "mu_norm"])
        w.writerows(out)
    a = np.array([(r[1], r[2]) for r in out], dtype=float)
    print("steps", len(a), "shifted feasible %", 100 * a[:, 1].mean())
    for thr in (0.25, 0.5, 1.0, 2.0):
        m = a[:, 0] >= thr
        print(f"h+ >= {thr} deg: {m.sum()} steps, shifted feasible {100 * a[m, 1].mean():.2f}%")
    bad = a[a[:, 1] == 0]
    if len(bad):
        print("h+ in infeasible steps: median", np.median(bad[:, 0]), "p95", np.percentile(bad[:, 0], 95))
