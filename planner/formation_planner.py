#!/usr/bin/env python3
"""
Planificador de formaciones adaptativas (replica de López-Nicolás, Aranda y
Mezouar, "Adaptive Multirobot Formation Planning to Enclose and Track a Target
with Motion and Visibility Constraints", IEEE T-RO 36(1), 2020).

Calcula, para un objetivo uniciclo con trayectoria elíptica y N robots en
formación circular (pentágono por defecto), las referencias d(t) y theta_i(t)
de cada estrategia:

  none : formación rígida d = d0, theta = theta0 (Fig. 3, viola el FOV)
  A    : escala constante  d = dc = 1/kappa_L        (Sec. IV-A)
  B    : escala variable   d = dr(t)                 (Sec. IV-B)
  C    : ángulos constantes theta = theta_ci, d = d0 (Sec. IV-C)
  D    : ángulos variables  theta = theta_ri(t)      (Sec. IV-D)

Las funciones "tipo gaussiana" de B y D se implementan como una envolvente
(filtro de máximo) suavizada con un núcleo gaussiano; sus parámetros (a, c) se
eligen por búsqueda en rejilla verificando numéricamente |beta_ri| <= beta con
las derivadas incluidas. Es una implementación propia en el espíritu del
artículo, no una copia del código Matlab original.

Uso:  python formation_planner.py            (escribe ../plans/plan_*.json)
Requiere numpy.
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PLANS = os.path.join(HERE, "..", "plans")

# ---------------------------------------------------------------- parámetros
P = dict(
    T=200.0,          # duración (s) = una vuelta a la elipse
    dt=0.1,           # paso (s), como en el artículo
    A=25.5,           # semieje x de la elipse (m)
    B=12.8,           # semieje y (m)  -> vt max ~0.8 m/s, wt max ~3.6 deg/s
    beta_deg=30.0,    # semiángulo del FOV de la cámara (FOV total 60 deg)
    beta_plan_deg=30.0,  # semiángulo usado para planificar (< beta_deg = margen)
    d0=5.0,           # escala deseada (m)
    theta0_deg=[-108.0, -36.0, 36.0, 108.0, 180.0],  # pentágono
)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def target_trajectory(p):
    t = np.arange(0.0, p["T"] + 1e-9, p["dt"])
    w = 2 * np.pi / p["T"]
    A, B = p["A"], p["B"]
    s, c = np.sin(w * t), np.cos(w * t)
    x, y = A * c, B * s
    xd, yd = -A * w * s, B * w * c
    vt = np.hypot(xd, yd)
    wt = w * A * B / (A**2 * s**2 + B**2 * c**2)
    phi = np.unwrap(np.arctan2(yd, xd))
    return dict(t=t, x=x, y=y, phi=phi, vt=vt, wt=wt)


def ddt(f, dt):
    return np.gradient(f, dt)


def evaluate(tr, d, theta, theta0, dt):
    """d: (T,) ; theta: (N,T). Devuelve beta (N,T), vr, wr (N,T)."""
    vt, wt = tr["vt"], tr["wt"]
    dd = np.gradient(d, dt, axis=-1)          # d: (T,) común o (N,T) por robot
    th_d = np.gradient(theta, dt, axis=1)
    vx = vt + dd * np.cos(theta) - d * (wt + th_d) * np.sin(theta)
    vy = dd * np.sin(theta) + d * (wt + th_d) * np.cos(theta)
    rel = np.unwrap(np.arctan2(vy, vx), axis=1)       # phi_ri - phi_t
    beta = wrap(theta - theta0[:, None] - rel)          # beta_ti
    vr = np.hypot(vx, vy)
    wr = wt + np.gradient(rel, dt, axis=1)
    return beta, vr, wr


def static_beta(vt, wt, d, theta, theta0):
    """beta con d y theta congelados (sin derivadas)."""
    rel = np.arctan2(d * wt * np.cos(theta), vt - d * wt * np.sin(theta))
    return wrap(theta - theta0 - rel)


def gauss_smooth(f, sigma_s, dt, periodic=True):
    if sigma_s <= 0:
        return f.copy()
    n = int(4 * sigma_s / dt)
    k = np.exp(-0.5 * (np.arange(-n, n + 1) * dt / sigma_s) ** 2)
    k /= k.sum()
    if periodic:
        fp = np.concatenate([f[-n - 1:-1], f, f[1:n + 1]])
        return np.convolve(fp, k, mode="valid")
    return np.convolve(np.pad(f, n, mode="edge"), k, mode="valid")


def max_filter(f, half_s, dt):
    n = int(round(half_s / dt))
    if n <= 0:
        return f.copy()
    fp = np.concatenate([f[-n - 1:-1], f, f[1:n + 1]])
    out = np.full_like(f, -np.inf)
    for k in range(2 * n + 1):
        out = np.maximum(out, fp[k:k + len(f)])
    return out


# ------------------------------------------------------------- estrategias
def beta_eff(beta, d, R=0.0):
    """Sec. IV-F: FOV útil (beta - beta_R) con un objetivo de radio R."""
    if R <= 0:
        return np.full(np.shape(d), beta, dtype=float) if np.ndim(d) else beta
    return beta - np.arcsin(np.minimum(1.0, R / np.asarray(d, dtype=float)))


def kappa_wc(tr, beta, theta0, R=0.0, d_floor=0.05):
    """Peor caso (Case 1/2, d_dot = 0): kappa mínimo que respeta el FOV.
    Con R > 0 el conjunto factible no empieza en 0, así que se busca desde
    d_floor (la solución de la estrategia A, factible siempre)."""
    ds = np.linspace(d_floor, 120.0, 2400)
    vt, wt = tr["vt"][None, :], tr["wt"][None, :]
    dmax = np.full(len(tr["t"]), ds[-1])
    lim = beta_eff(beta, ds, R)[:, None]
    for th0 in theta0:
        ok = np.abs(static_beta(vt, wt, ds[:, None], th0, th0)) <= lim
        first_bad = np.where(~ok.all(axis=0), np.argmin(ok, axis=0), len(ds))
        dm = np.where(first_bad > 0, ds[np.maximum(first_bad - 1, 0)], ds[0])
        dmax = np.minimum(dmax, dm)
    return 1.0 / dmax


def strategy_A(tr, beta, R=0.0):
    kL = np.max(np.abs(tr["wt"] / (tr["vt"] * np.sin(beta))))  # ec. (22)
    for _ in range(50):                    # Sec. IV-F: beta -> beta - beta_R(d)
        b = beta_eff(beta, 1.0 / kL, R)
        kL = np.max(np.abs(tr["wt"] / (tr["vt"] * np.sin(b))))
    return 1.0 / kL, kL


def strategy_B(tr, beta, theta0, kL, R=0.0, quick=False):
    dt = tr["t"][1] - tr["t"][0]
    kwc = kappa_wc(tr, beta, theta0, R, d_floor=1.0 / kL if R > 0 else 0.05)
    best = None
    st = 2 if quick else 1
    for w in np.arange(0, 30.1, 2.0 * st):       # semiventana del máximo (s)
        for c in np.arange(2.0, 20.1, 2.0 * st): # sigma gaussiana (s)
            for a in np.arange(0.0, 0.051, 0.005 * st):
                kr = gauss_smooth(np.minimum(kL, max_filter(kwc, w, dt) + a),
                                  c, dt)
                d = 1.0 / kr
                th = np.repeat(theta0[:, None], len(d), axis=1)
                b, _, _ = evaluate(tr, d, th, theta0, dt)
                if np.all(np.abs(b) <= beta_eff(beta, d, R) + 1e-9):
                    cost = np.mean(kL - kr)       # maximizar área kL - kr
                    if best is None or cost > best[0]:
                        best = (cost, w, c, a, kr)
    if best is None:
        raise RuntimeError("Estrategia B sin solución")
    _, w, c, a, kr = best
    return 1.0 / kr, kwc, dict(window=float(w), sigma=float(c), offset=float(a))


def feasible_grid(tr, beta, th0, d0, span=180.0, step=0.01):
    grid = th0 + np.radians(np.arange(-span, span, step))
    ok = np.abs(static_beta(tr["vt"][None, :], tr["wt"][None, :], d0,
                            grid[:, None], th0)) <= beta
    return grid, ok


def strategy_C(tr, beta, theta0, d0, span=180.0, step=0.01):
    thc = []
    for th0 in theta0:
        grid, ok = feasible_grid(tr, beta, th0, d0, span, step)
        allok = ok.all(axis=1)
        if not allok.any():
            raise RuntimeError("Estrategia C sin solución (Remark 2)")
        cand = grid[allok]
        thc.append(cand[np.argmin(np.abs(wrap(cand - th0)))])
    return np.array(thc)


def strategy_D(tr, beta, theta0, d0, quick=False):
    """d0 puede ser escalar o un array d(t) (estrategia mixta, ec. 43)."""
    dt = tr["t"][1] - tr["t"][0]
    n = len(tr["t"])
    darr = np.broadcast_to(np.asarray(d0, dtype=float), (n,)).copy()
    st = 2 if quick else 1
    E = np.zeros((len(theta0), n))       # desplazamiento mínimo requerido
    for i, th0 in enumerate(theta0):
        grid, ok = feasible_grid(tr, beta, th0, darr, 90.0, 0.02 if quick else 0.01)
        dev = wrap(grid - th0)
        for k in range(n):
            if ok[np.argmin(np.abs(dev)), k]:
                continue
            cand = dev[ok[:, k]]
            E[i, k] = cand[np.argmin(np.abs(cand))]
    params = []
    theta_r = np.zeros_like(E)
    for i, th0 in enumerate(theta0):
        best = None
        ep, en = np.maximum(E[i], 0), np.maximum(-E[i], 0)
        for w in np.arange(0, 30.1, 2.0 * st):
            for c in np.arange(2.0, 20.1, 2.0 * st):
                for a in np.arange(0.0, 0.31, 0.02 * st):
                    sp = gauss_smooth(max_filter(ep, w, dt) * (1 + a), c, dt)
                    sn = gauss_smooth(max_filter(en, w, dt) * (1 + a), c, dt)
                    th = th0 + sp - sn
                    b, _, _ = evaluate(tr, darr, th[None, :],
                                       np.array([th0]), dt)
                    if np.max(np.abs(b)) <= beta:
                        cost = np.mean(np.abs(th - th0))
                        if best is None or cost < best[0]:
                            best = (cost, w, c, a, th)
        if best is None:
            raise RuntimeError(f"Estrategia D sin solución para robot {i}")
        theta_r[i] = best[4]
        params.append(dict(window=float(best[1]), sigma=float(best[2]), gain=float(best[3])))
    return theta_r, E, params


# ------------------------------------------------------------------ salida
def save_plan(name, tr, d, theta, theta0, beta, extra):
    dt = tr["t"][1] - tr["t"][0]
    b, vr, wr = evaluate(tr, d, theta, theta0, dt)
    plan = dict(
        strategy=name, params=P, extra=extra,
        t=tr["t"].round(4).tolist(),
        target=dict(x=tr["x"].tolist(), y=tr["y"].tolist(),
                    phi=tr["phi"].tolist(), vt=tr["vt"].tolist(),
                    wt=tr["wt"].tolist()),
        theta0=theta0.tolist(),
        d=d.tolist(),
        d_dot=np.gradient(d, dt, axis=-1).tolist(),
        theta=theta.tolist(),
        theta_dot=np.gradient(theta, dt, axis=1).tolist(),
        beta_planned=b.tolist(), vr=vr.tolist(), wr=wr.tolist(),
    )
    os.makedirs(PLANS, exist_ok=True)
    with open(os.path.join(PLANS, f"plan_{name}.json"), "w") as f:
        json.dump(plan, f)
    print(f"[{name}] max|beta| = {np.degrees(np.abs(b).max()):6.2f} deg, "
          f"d en [{d.min():.2f}, {d.max():.2f}] m, "
          f"max vr = {vr.max():.2f} m/s, max|wr| = "
          f"{np.degrees(np.abs(wr).max()):.1f} deg/s  {extra}")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--beta-plan", type=float, default=P["beta_plan_deg"],
                    help="semiángulo (deg) para planificar; p. ej. 28 deja 2 deg "
                         "de margen frente a ruido y retardos (Sec. IV-E)")
    P["beta_plan_deg"] = ap.parse_args().beta_plan
    tr = target_trajectory(P)
    beta = math.radians(P["beta_plan_deg"])
    th0 = np.radians(P["theta0_deg"])
    n = len(tr["t"])
    rep = lambda th: np.repeat(th[:, None], n, axis=1)
    print(f"Objetivo: vt max {tr['vt'].max():.2f} m/s, wt max "
          f"{np.degrees(tr['wt'].max()):.2f} deg/s, "
          f"kappa_t max {np.max(tr['wt'] / tr['vt']):.4f} 1/m")

    save_plan("none", tr, np.full(n, P["d0"]), rep(th0), th0, beta, {})

    dc, kL = strategy_A(tr, beta)
    save_plan("A", tr, np.full(n, dc), rep(th0), th0, beta,
              dict(dc=round(float(dc), 3), kappa_L=round(float(kL), 4)))

    dr, kwc, pb = strategy_B(tr, beta, th0, kL)
    pb["kappa_wc"] = kwc.tolist()
    save_plan("B", tr, dr, rep(th0), th0, beta, pb)

    thc = strategy_C(tr, beta, th0, P["d0"])
    save_plan("C", tr, np.full(n, P["d0"]), rep(thc), th0, beta,
              dict(theta_c_deg=np.degrees(thc).round(2).tolist()))

    thr, E, pd = strategy_D(tr, beta, th0, P["d0"])
    save_plan("D", tr, np.full(n, P["d0"]), thr, th0, beta,
              dict(params=pd))


if __name__ == "__main__":
    main()
