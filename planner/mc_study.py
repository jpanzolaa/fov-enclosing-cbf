#!/usr/bin/env python3
"""
Estudio Monte Carlo (lazo cerrado cinemático) para el artículo.

  S1  trayectorias aleatorias, condiciones nominales, todas las estrategias
  S2  ruido de medida sigma in {0, 2.5, 5, 10}
  S3  retardo tau in {0, 0.5, 1, 2, 3, 5} s, con y sin predictor (+ tau_hat erróneo)
  S4  escalabilidad: N in {3,4,5,6,8} y beta in {20,30,45} deg
  S5  caso base (elipse) con las mismas métricas

Uso: python mc_study.py [S1 S2 S3 S4 S5] [--n 100] [--jobs 4]
Salida: ../results/mc_<escenario>.csv (una fila por corrida) y ../results/mc_cache/
"""
import argparse
import csv
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mc_core as mc  # noqa: E402
import formation_planner as fp  # noqa: E402

RES = os.path.join(HERE, "..", "results")
CACHE = os.path.join(RES, "mc_cache")
os.makedirs(CACHE, exist_ok=True)
BETA = math.radians(30.0)
MARGIN = math.radians(3.0)        # mismo margen para todos (planes A-D y filtro E)
D0 = 5.0


def th0_ring(N):
    return np.array([fp.wrap(np.pi + 2 * np.pi * k / N) for k in range(N)])


K_MOD = (0.06, 0.15)     # S2-S4: maniobras moderadas (semillas >= 1000)


def get_traj(seed):
    if seed < 0:
        return mc.ellipse_trajectory()
    if seed >= 1000:
        return mc.random_trajectory(seed, krange=K_MOD)
    return mc.random_trajectory(seed)          # S1: kappa_max ~ U(0.05, 0.25)


def get_plans(seed, N=5, beta=BETA):
    """Planes A-D (oráculo: trayectoria verdadera) con margen de 3 deg, en caché."""
    tag = f"s{seed}_N{N}_b{int(round(math.degrees(beta)))}"
    path = os.path.join(CACHE, tag + ".npz")
    th0 = np.radians(fp.P["theta0_deg"]) if (N == 5) else th0_ring(N)
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return z["plans"].item(), th0
    tr = mc.subsample(get_traj(seed))
    plans = mc.plan_offline(tr, beta - MARGIN, th0, D0)
    np.savez(path, plans=np.array(plans, dtype=object))
    return plans, th0


def run_job(job):
    sc, seed, strat, kw = job
    N = kw.pop("N", 5)
    beta = kw.pop("beta", BETA)
    tr = get_traj(seed)
    plans, th0 = get_plans(seed, N, beta) if strat in "ABCD" or strat == "rigid" else (None, None)
    if th0 is None:
        th0 = np.radians(fp.P["theta0_deg"]) if N == 5 else th0_ring(N)
    plan = plans.get(strat) if plans else None
    base = dict(scenario=sc, seed=seed, strategy=strat, kmax=round(tr["kmax"], 4), N=N,
                beta_deg=round(math.degrees(beta)), **{k: v for k, v in kw.items()})
    if strat in "ABCD" and plan is None:
        base.update(feasible=0)
        return base
    t0 = time.perf_counter()
    m = mc.simulate(tr, strat, plan=plan, beta=beta, th0=th0, d0=D0, seed=seed + 7919,
                    **kw)
    base.update(feasible=1, wall_s=round(time.perf_counter() - t0, 2),
                **{k: round(v, 4) for k, v in m.items()})
    return base


def write(name, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(RES, f"mc_{name}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"-> mc_{name}.csv ({len(rows)} filas)")


def jobs_S1(n):
    return [("S1", s, st, {}) for s in range(1, n + 1)
            for st in ("rigid", "A", "B", "C", "D", "CBF", "E1", "E")]


def jobs_S5():
    return [("S5", -1, st, {}) for st in ("rigid", "A", "B", "C", "D", "CBF", "E1", "E")]


def jobs_S2(n):
    return [("S2", s, st, dict(sigma=sg)) for s in range(1001, n + 1001)
            for sg in (0.0, 2.5, 5.0, 10.0) for st in ("A", "B", "D", "CBF", "E")]


def jobs_S3(n):
    J = []
    for s in list(range(1001, n + 1001)) + [-1]:
        for tau in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0):
            for pred in (False, True):
                if tau == 0 and pred:
                    continue
                for st in ("A", "B", "D", "E"):
                    J.append(("S3", s, st, dict(tau=tau, predictor=pred)))
        for f in (0.5, 1.5):          # predictor con tau mal estimado (tau = 2 s)
            J.append(("S3", s, "E", dict(tau=2.0, predictor=True, tau_hat=2.0 * f)))
    return J


def jobs_S4(n):
    J = []
    for s in range(1001, n + 1001):
        for N in (3, 4, 5, 6, 8):
            for b in (20, 30, 45):
                for st in ("rigid", "A", "D", "E"):
                    J.append(("S4", s, st, dict(N=N, beta=math.radians(b))))
    return J


def prewarm(seeds, N=5, beta=BETA):
    get_plans(seeds, N, beta)
    return seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", default=["S5", "S1", "S2", "S3", "S4"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--n2", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    with Pool(a.jobs) as pool:
        for sc in a.which:
            t0 = time.time()
            if sc == "S1":
                J = jobs_S1(a.n)
                pool.map(prewarm, range(1, a.n + 1))
            elif sc == "S5":
                J = jobs_S5()
            elif sc == "S2":
                J = jobs_S2(a.n2)
                pool.map(prewarm, range(1001, a.n2 + 1001))
            elif sc == "S3":
                J = jobs_S3(a.n2)
                pool.map(prewarm, list(range(1001, a.n2 + 1001)) + [-1])
            elif sc == "S4":
                n4 = min(a.n2, 30)
                J = jobs_S4(n4)
                pool.starmap(get_plans, [(s, N, math.radians(b)) for s in range(1001, n4 + 1001)
                                         for N in (3, 4, 5, 6, 8) for b in (20, 30, 45)])
            rows = pool.map(run_job, J, chunksize=4)
            write(sc, rows)
            print(sc, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
