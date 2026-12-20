#!/usr/bin/env python3
"""
Experimentos del artículo (simulación cinemática, como en el artículo, que usa
Matlab) y planes extra para Webots.

  fig4    efecto de la escala d0 en el % de tiempo con el objetivo en el FOV
  fig56   límites kappa_wc / kappa_L (Fig. 5) y límites de theta (Fig. 6)
  fig9    ruido gaussiano en vt, wt (sigma = 0..10, 100 repeticiones)
  fig10   retardos tau = 0..10 s
  secF    Sec. IV-F: tamaño del objetivo (R) y evitación de colisiones
  mixed   estrategia mixta escala + ángulos ponderada con alpha (ec. 43)

Uso:  python experiments.py [fig4 fig56 fig9 fig10 secF mixed]
Salida: ../figures/exp_*.png, ../results/*.csv, ../plans/plan_<extra>.json
Requiere numpy y matplotlib.
"""
import csv
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import formation_planner as fp  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "controllers"))
from cbf_formation import CBFFormation  # noqa: E402

ROOT = os.path.join(fp.HERE, "..")
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

P = fp.P
TR = fp.target_trajectory(P)
BETA = math.radians(P["beta_deg"])
TH0 = np.radians(P["theta0_deg"])
N, NT = len(TH0), len(TR["t"])
DT = P["dt"]
COLS = plt.cm.tab10(np.arange(N))
LAB = [f"θ0={int(round(math.degrees(t)))}°" for t in TH0]


def rep(th):
    return np.repeat(np.asarray(th)[:, None], NT, axis=1)


def save_csv(name, header, rows):
    with open(os.path.join(RES, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


_cache = {}


def base_plans():
    """Planes ideales (sigma = 0) de las cuatro estrategias."""
    if "A" not in _cache:
        dc, kL = fp.strategy_A(TR, BETA)
        dr, kwc, _ = fp.strategy_B(TR, BETA, TH0, kL)
        thc = fp.strategy_C(TR, BETA, TH0, P["d0"])
        thr, E, _ = fp.strategy_D(TR, BETA, TH0, P["d0"])
        _cache.update(
            A=(np.full(NT, dc), rep(TH0)), B=(dr, rep(TH0)),
            C=(np.full(NT, P["d0"]), rep(thc)), D=(np.full(NT, P["d0"]), thr),
            dc=dc, kL=kL, kwc=kwc, thc=thc)
    return _cache


# ------------------------------------------------------------------ Fig. 4
def fig4():
    d0s = np.arange(0.5, 80.01, 0.5)
    pct = np.zeros((N, len(d0s)))
    for k, d0 in enumerate(d0s):
        b, _, _ = fp.evaluate(TR, np.full(NT, d0), rep(TH0), TH0, DT)
        pct[:, k] = 100 * np.mean(np.abs(b) <= BETA + 1e-9, axis=1)
    plt.figure(figsize=(7, 4))
    for i in range(N):
        plt.plot(d0s, pct[i], color=COLS[i], label=LAB[i])
    plt.xlabel("Escala de la formación d0 (m)")
    plt.ylabel("% tiempo con el objetivo en el FOV")
    plt.title("Fig. 4: efecto de la escala (formación rígida)")
    plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "exp_fig4_escala.png"), dpi=110); plt.close()
    save_csv("fig4_escala.csv", ["d0"] + LAB,
             [[d] + list(pct[:, k].round(2)) for k, d in enumerate(d0s)])
    print("fig4: d0 máx. con 100 % en todos =",
          d0s[np.all(pct >= 100, axis=0)].max(), "m")


# --------------------------------------------------------------- Fig. 5 y 6
def fig56():
    c = base_plans()
    t = TR["t"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    a = ax[0]
    a.plot(t, c["kwc"], "r--", label="κ_wc (ec. 18): por debajo se viola el FOV")
    a.axhline(c["kL"], color="g", label=f"κ_L = {c['kL']:.3f} (dc = {c['dc']:.2f} m)")
    a.axhline(1 / P["d0"], color="b", label="κ0 = 1/d0 = 0.2")
    a.set_xlabel("t (s)"); a.set_ylabel("κ (1/m)"); a.legend(fontsize=8)
    a.set_title("Fig. 5")
    a = ax[1]
    for i, th0 in enumerate(TH0):
        grid, ok = fp.feasible_grid(TR, BETA, th0, P["d0"], 90.0, 0.05)
        lo = np.array([grid[ok[:, k]].min() if ok[:, k].any() else np.nan
                       for k in range(NT)])
        hi = np.array([grid[ok[:, k]].max() if ok[:, k].any() else np.nan
                       for k in range(NT)])
        a.plot(t, np.degrees(lo), ":", color=COLS[i])
        a.plot(t, np.degrees(hi), "--", color=COLS[i])
        a.axhline(np.degrees(th0), color=COLS[i], label=LAB[i])
    a.set_xlabel("t (s)"); a.set_ylabel("θ (deg)"); a.legend(fontsize=7)
    a.set_title("Fig. 6: límites inferior (punteado) y superior (rayado) de θ")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "exp_fig5_fig6_limites.png"), dpi=110)
    plt.close(fig)
    print("fig56: ok")


# ------------------------------------------------- estrategia E (propuesta)
E1_KW = dict(margin_deg=1.0, a_d=0.25, a_th=math.radians(4.0),
             w_turn_max=None, w_smooth=0.0)          # versión 1 (ablación)


def run_E(vt_meas, wt_meas, R=0.0, beta=None, **kw):
    """Filtro CBF en línea: cada robot usa solo la medida actual de vt, wt y
    su tendencia (diferencia finita en 0,5 s)."""
    beta = BETA if beta is None else beta
    fs = [CBFFormation(float(a), P["d0"], beta, R=R, **kw) for a in TH0]
    for f in fs:
        f.warm_start(vt_meas[0], wt_meas[0])
    D, TH = np.zeros((N, NT)), np.zeros((N, NT))
    for k in range(NT):
        kk = max(k - 5, 0)
        dv = (vt_meas[k] - vt_meas[kk]) / ((k - kk) * DT) if k > kk else 0.0
        dw = (wt_meas[k] - wt_meas[kk]) / ((k - kk) * DT) if k > kk else 0.0
        for i, f in enumerate(fs):
            D[i, k], TH[i, k] = f.d, f.th
            f.step(float(vt_meas[k]), float(wt_meas[k]), dv, dw, DT)
    return D, TH


def planE():
    D, TH = run_E(TR["vt"], TR["wt"])
    fp.save_plan("E", TR, D, TH, TH0, BETA, dict(online="CBF v2"))
    _cache["E"] = (D, TH)
    D, TH = run_E(TR["vt"], TR["wt"], **E1_KW)
    fp.save_plan("E1", TR, D, TH, TH0, BETA, dict(online="CBF v1"))
    _cache["E1"] = (D, TH)


def get_E(name="E"):
    if name not in _cache:
        path = os.path.join(ROOT, "plans", f"plan_{name}.json")
        import json
        p = json.load(open(path))
        _cache[name] = (np.array(p["d"]), np.array(p["theta"]))
    return _cache[name]


def fig9E(reps=10):
    """Ruido para E: el filtro en línea recibe vt, wt ruidosos y se evalúa
    con el movimiento real (equivale a los casos (a) y (c))."""
    rng = np.random.default_rng(1)
    rows = []
    for sgm in (0, 2, 4, 6, 8, 10):
        m, m1 = [], []
        for _ in range(reps if sgm else 1):
            tn = noisy_tr(sgm, rng)
            D, TH = run_E(tn["vt"], tn["wt"])
            m.append(margin(TR, D, TH))
            D, TH = run_E(tn["vt"], tn["wt"], **E1_KW)
            m1.append(margin(TR, D, TH))
        rows.append([sgm, round(float(np.median(m)), 4), round(float(np.min(m)), 4),
                     round(float(np.median(m1)), 4), round(float(np.min(m1)), 4)])
        print("fig9E", rows[-1])
    save_csv("fig9_ruido_E.csv", ["sigma", "mediana_margen_E_deg", "min_margen_E_deg",
                                   "mediana_margen_E1_deg", "min_margen_E1_deg"], rows)


def compare():
    """Tabla y figura comparativa de las cinco estrategias (cinemático)."""
    c = base_plans()
    plans = dict(A=c["A"], B=c["B"], C=c["C"], D=c["D"], E1=get_E("E1"), E=get_E())
    know = dict(A="κt máx.", B="trayectoria completa", C="κt máx.",
                D="trayectoria completa", E1="nada (en línea)", E="nada (en línea)")
    rows = []
    for k, (d, th) in plans.items():
        D = np.broadcast_to(d, th.shape)
        b, vr, wr = fp.evaluate(TR, d, th, TH0, DT)
        dt_min, dij = collision_stats(d, th)
        bp = [math.degrees(np.abs(delayed_beta_pose(d, th, tau)).max()) for tau in (1, 2)]
        rows.append([k, know[k], round(math.degrees(np.abs(b).max()), 2),
                     round(float(D.min()), 2), round(float(D.max()), 2),
                     round(float(np.degrees(np.abs(th - TH0[:, None]).max())), 1),
                     round(float(np.degrees(np.abs(wr).max())), 1),
                     round(float(vr.max()), 2), round(dij, 2),
                     round(bp[0], 1), round(bp[1], 1)])
    hdr = ["estrategia", "conocimiento_previo", "max_abs_beta_deg", "d_min", "d_max",
           "max_desv_theta_deg", "max_abs_w_robot_deg_s", "max_v_robot",
           "dist_min_robots", "max_beta_retardo_1s", "max_beta_retardo_2s"]
    save_csv("comparacion_estrategias.csv", hdr, rows)
    for r in rows:
        print("compare", r)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    t = TR["t"]
    for k, (d, th) in plans.items():
        D = np.broadcast_to(d, th.shape)
        b, _, _ = fp.evaluate(TR, d, th, TH0, DT)
        ax[0].plot(t, np.degrees(np.abs(b).max(0)), label=k)
        ax[1].plot(t, D.mean(0), label=k)
        ax[2].plot(t, np.degrees(np.abs(th - TH0[:, None]).max(0)), label=k)
    ax[0].axhline(30, color="k", ls="--", lw=.7)
    ax[0].set_ylabel("máx_i |β_i| (deg)"); ax[1].set_ylabel("d medio (m)")
    ax[2].set_ylabel("máx_i |θ_i − θ0_i| (deg)")
    for a in ax:
        a.set_xlabel("t (s)"); a.legend(fontsize=8)
    fig.suptitle("Comparación A–D (artículo) y E (CBF en línea, propuesta)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "exp_comparacion_estrategias.png"), dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 9
def noisy_tr(sigma, rng):
    tr = dict(TR)
    tr["vt"] = TR["vt"] + rng.normal(0, sigma / 1e3, NT)
    tr["wt"] = TR["wt"] + rng.normal(0, sigma / 1e4, NT)
    return tr


def margin(tr_eval, d, th):
    b, _, _ = fp.evaluate(tr_eval, d, th, TH0, DT)
    return math.degrees(np.min(BETA - np.abs(b)))


def fig9(reps=100):
    c = base_plans()
    rng = np.random.default_rng(0)
    sig = list(range(11))
    out = {k: [] for k in "abcdef"}
    rows = []
    for s in sig:
        va, vb, vc, vd, ve, vf = [], [], [], [], [], []
        for _ in range(reps):
            tn = noisy_tr(s, rng)
            # (a)(b) escala constante calculada con datos ruidosos
            dc, _ = fp.strategy_A(tn, BETA)
            va.append(margin(TR, np.full(NT, dc), rep(TH0)))
            vb.append(c["dc"] - dc)
            # (c)(d) ángulos constantes calculados con datos ruidosos
            thc = fp.strategy_C(tn, BETA, TH0, P["d0"], span=30.0, step=0.05)
            vc.append(margin(TR, np.full(NT, P["d0"]), rep(thc)))
            vd.append(math.degrees(np.max(np.abs(fp.wrap(thc - c["thc"])))))
            # (e)(f) estrategias variables con datos ideales y objetivo ruidoso
            ve.append(margin(tn, *c["B"]))
            vf.append(margin(tn, *c["D"]))
        for k, v in zip("abcdef", (va, vb, vc, vd, ve, vf)):
            out[k].append(v)
        rows.append([s] + [round(float(np.median(v)), 4)
                           for v in (va, vb, vc, vd, ve, vf)])
        print(f"fig9 sigma={s}: medianas", rows[-1][1:])
    save_csv("fig9_ruido_medianas.csv",
             ["sigma", "a_margen_A_deg", "b_reduccion_dc_m", "c_margen_C_deg",
              "d_cambio_thc_deg", "e_margen_B_deg", "f_margen_D_deg"], rows)
    titles = {
        "a": "(a) Escala constante: mín(β − |β_ri|) (deg)",
        "b": "(b) Escala constante: dc(0) − dc(σ) (m)",
        "c": "(c) Ángulos constantes: mín(β − |β_ri|) (deg)",
        "d": "(d) Ángulos constantes: máx|θci(0) − θci(σ)| (deg)",
        "e": "(e) Escala variable (plan ideal): mín(β − |β_ri|)",
        "f": "(f) Ángulos variables (plan ideal): mín(β − |β_ri|)"}
    fig, ax = plt.subplots(3, 2, figsize=(12, 11))
    for a, k in zip(ax.flat, "abcdef"):
        a.boxplot(out[k], sym="+"); a.set_xticks(range(1, len(sig) + 1), sig)
        a.axhline(0, color="k", lw=.6)
        a.set_title(titles[k], fontsize=10); a.set_xlabel("σ")
    fig.suptitle(f"Fig. 9: ruido gaussiano en vt (σ/10³) y ωt (σ/10⁴), {reps} repeticiones")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "exp_fig9_ruido.png"), dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------- Fig. 10
def delayed_beta_pose(d, th, tau):
    """Modelo 1 (el de los mundos Webots exp_delay_*): toda la estimación del
    objetivo (pose y velocidades) llega con tau s de retardo, así que cada robot
    va donde debía estar hace tau s: q_ri(t) = q_ri_ideal(t - tau)."""
    dd = np.gradient(d, DT, axis=-1)
    thd = np.gradient(th, DT, axis=1)
    vt, wt, phi = TR["vt"], TR["wt"], TR["phi"]
    vx = vt + dd * np.cos(th) - d * (wt + thd) * np.sin(th)
    vy = dd * np.sin(th) + d * (wt + thd) * np.cos(th)
    rel = np.arctan2(vy, vx)
    xr = TR["x"] + d * np.cos(phi + th)
    yr = TR["y"] + d * np.sin(phi + th)
    phr = phi + rel
    s = int(round(tau / DT))
    idx = (np.arange(NT) - s) % (NT - 1)
    xr, yr, phr = xr[:, idx], yr[:, idx], phr[:, idx]
    bearing = np.arctan2(TR["y"] - yr, TR["x"] - xr)
    return fp.wrap(bearing - phr - (TH0[:, None] + np.pi))


def delayed_beta(d, th, tau):
    """Retardo tau en la estimación de las velocidades del objetivo (vt, wt),
    que es lo que usan las estrategias (ecs. 11-13): la orientación de
    referencia de cada robot se calcula con vt(t - tau), wt(t - tau) y la
    posición relativa sigue siendo la de la formación. beta_ri = phi_t -
    phi_ri + theta_i - theta_0i (ec. 15)."""
    s = int(round(tau / DT))
    idx = (np.arange(NT) - s) % (NT - 1)          # régimen periódico
    vt, wt = TR["vt"][idx], TR["wt"][idx]
    dd = np.gradient(d, DT, axis=-1)
    thd = np.gradient(th, DT, axis=1)
    vx = vt + dd * np.cos(th) - d * (wt + thd) * np.sin(th)
    vy = dd * np.sin(th) + d * (wt + thd) * np.cos(th)
    rel = np.arctan2(vy, vx)                      # phi_ri - phi_t estimado
    return fp.wrap(th - TH0[:, None] - rel)


def fig10():
    rows = []
    for model, fn in (("pose", delayed_beta_pose), ("velocidades", delayed_beta)):
        _fig10(model, fn, rows)
    save_csv("fig10_retardos.csv",
             ["modelo", "estrategia", "tau_s", "max_abs_beta_deg",
              "pct_tiempo_en_FOV"], rows)
    print("fig10: ok")


def _fig10(model, fn, rows):
    c = dict(base_plans())
    c["E"] = get_E()
    taus = list(range(11))
    fig, ax = plt.subplots(2, 3, figsize=(17, 8))
    ax.flat[-1].axis("off")
    for a, (k, name) in zip(ax.flat, [("A", "(a) Escala constante"),
                                      ("B", "(b) Escala variable"),
                                      ("C", "(c) Ángulos constantes"),
                                      ("D", "(d) Ángulos variables"),
                                      ("E", "(e) E: CBF en línea (propuesta)")]):
        b0 = fn(*c[k], 0)
        data, mx = [], []
        for tau in taus:
            b = fn(*c[k], tau)
            data.append(np.degrees(np.abs(b0 - b)).ravel())
            mx.append(math.degrees(np.abs(b).max()))
            rows.append([model, k, tau, round(mx[-1], 3),
                         round(100 * float(np.mean(np.abs(b) <= BETA)), 2)])
        a.boxplot(data, sym=""); a.set_xticks(range(1, len(taus) + 1), taus)
        a2 = a.twinx()
        a2.plot(range(1, len(taus) + 1), mx, "r.-")
        a2.axhline(30, color="r", ls="--", lw=.6)
        a2.set_ylabel("máx |β_ri| (deg)", color="r")
        a.set_title(name); a.set_xlabel("τ (s)")
        a.set_ylabel("|β_ri(0) − β_ri(τ)| (deg)")
    fig.suptitle(f"Fig. 10: retardos (modelo: retardo en {model} del objetivo)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"exp_fig10_retardos_{model}.png"), dpi=110)
    plt.close(fig)


# --------------------------------------------------------------- Sec. IV-F
RT = 0.4     # radio del objetivo (m): cilindro de 0.8 m de diámetro
RR = 0.3     # radio de seguridad de un Pioneer 3-DX (m)


def collision_stats(d, th):
    """Distancia mínima robot-objetivo y entre robots (geometría)."""
    D = np.broadcast_to(d, th.shape)
    dmin_t = float(np.min(D))
    dij = []
    for a in range(N):
        for b in range(a + 1, N):
            dij.append(np.min(np.sqrt(D[a] ** 2 + D[b] ** 2 - 2 * D[a] * D[b]
                                      * np.cos(th[a] - th[b]))))
    return dmin_t, float(np.min(dij))


def secF():
    rows = []
    dc, kL = fp.strategy_A(TR, BETA, R=RT)
    kU = math.sin(BETA) / RT
    print(f"secF: R={RT} m -> dc={dc:.3f} m (sin R: {base_plans()['dc']:.3f}),"
          f" kappa_U={kU:.2f} (d>= {1 / kU:.2f} m)")
    dr, kwc, pb = fp.strategy_B(TR, BETA, TH0, kL, R=RT)
    b_eff0 = float(fp.beta_eff(BETA, P["d0"], RT))
    thc = fp.strategy_C(TR, b_eff0, TH0, P["d0"])
    thr, _, pd = fp.strategy_D(TR, b_eff0, TH0, P["d0"])
    plans = dict(A_R=(np.full(NT, dc), rep(TH0)), B_R=(dr, rep(TH0)),
                 C_R=(np.full(NT, P["d0"]), rep(thc)),
                 D_R=(np.full(NT, P["d0"]), thr),
                 E_R=run_E(TR["vt"], TR["wt"], R=RT))
    for k, (d, th) in plans.items():
        b, _, _ = fp.evaluate(TR, d, th, TH0, DT)
        lim = fp.beta_eff(BETA, d, RT)
        full = 100 * float(np.mean(np.abs(b) <= lim + 1e-9))
        dt_min, dij = collision_stats(d, th)
        ok = dt_min >= RT + RR and dij >= 2 * RR
        rows.append([k, round(float(d.min()), 3), round(float(d.max()), 3),
                     round(math.degrees(np.abs(b).max()), 3),
                     round(math.degrees(float(np.min(lim))), 3), round(full, 2),
                     round(dt_min, 3), round(dij, 3), "sí" if ok else "NO"])
        fp.save_plan(k, TR, d, th, TH0, BETA,
                     dict(target_radius=RT, robot_radius=RR))
    save_csv("secF_tamano_colisiones.csv",
             ["plan", "d_min", "d_max", "max_abs_beta_deg", "beta_eff_min_deg",
              "pct_objetivo_completo_en_FOV", "dist_min_robot_objetivo",
              "dist_min_entre_robots", "sin_colision"], rows)
    for r in rows:
        print("secF", r)


# ---------------------------------------------------------- mixta (ec. 43)
def mixed(alphas=(0.0, 0.25, 0.5, 0.75, 1.0)):
    c = base_plans()
    d0 = P["d0"]
    # la escala solo se reduce; mínimo suavizado para no crear picos en d_dot
    dB = fp.gauss_smooth(np.minimum(c["B"][0], d0), 4.0, DT)
    cand = []
    for g in np.linspace(0, 1, 11):           # g: cuánto se adapta la escala
        d = (1 - g) * d0 + g * dB
        try:
            th, _, _ = fp.strategy_D(TR, BETA, TH0, d, quick=True)
        except RuntimeError:
            continue
        b, _, _ = fp.evaluate(TR, d, th, TH0, DT)
        if np.abs(b).max() > BETA + 1e-6:
            continue
        Js = float(np.mean(np.abs(1 / d - 1 / d0)) / (1 / dB.min() - 1 / d0))
        Ja = float(np.mean(np.abs(th - TH0[:, None])) / math.radians(30))
        cand.append((g, d, th, Js, Ja))
        print(f"mixed g={g:.1f}: J_escala={Js:.3f}, J_ángulos={Ja:.3f}")
    sJs = max(x[3] for x in cand) or 1.0
    sJa = max(x[4] for x in cand) or 1.0
    rows = []
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for al in alphas:
        g, d, th, Js, Ja = min(cand, key=lambda x: al * x[3] / sJs
                               + (1 - al) * x[4] / sJa)
        name = f"M{int(round(al * 100)):03d}"
        fp.save_plan(name, TR, d, th, TH0, BETA, dict(alpha=al, gamma=float(g)))
        rows.append([al, g, round(float(d.min()), 3),
                     round(float(np.degrees(np.abs(th - TH0[:, None]).max())), 2),
                     round(Js, 4), round(Ja, 4)])
        ax[0].plot(TR["t"], d, label=f"α={al}")
        ax[1].plot(TR["t"], np.degrees(np.abs(th - TH0[:, None]).max(0)),
                   label=f"α={al}")
    ax[0].set_ylabel("d (m)"); ax[1].set_ylabel("máx |θ − θ0| (deg)")
    for a in ax:
        a.set_xlabel("t (s)"); a.legend(fontsize=8)
    fig.suptitle("Estrategia mixta (ec. 43): α pesa la escala y (1−α) los ángulos")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "exp_mixta_alpha.png"), dpi=110)
    plt.close(fig)
    save_csv("mixta_alpha.csv", ["alpha", "gamma_escala", "d_min",
                                 "max_desv_theta_deg", "J_escala", "J_angulos"], rows)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["fig4", "fig56", "planE", "fig10", "secF", "mixed",
                            "compare", "fig9", "fig9E"]
    for name in todo:
        globals()[name]()
