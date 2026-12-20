#!/usr/bin/env python3
"""
Núcleo del estudio Monte Carlo (simulación cinemática en lazo cerrado).

- Trayectorias aleatorias del objetivo (uniciclo con curvatura acotada y giros
  a ambos lados) además de la elipse del caso base.
- Robots uniciclo (Pioneer 3-DX: límite de rueda 12.3 rad/s) con el mismo
  controlador de Kanayama que en Webots, cámara fija a theta0_i + pi.
- Estimación del objetivo con retardo tau y ruido; filtro de primer orden en
  (vt, wt) y predictor opcional (integración del uniciclo durante tau).
- Estrategias: rigid (encierro rígido), A, B, C, D (planificación fuera de
  línea con la trayectoria real = oráculo), CBF (filtro CBF miope de la
  literatura), E (filtro CBF predictivo, propuesto). Sufijo "+P": predictor.
- CBFBatch: versión vectorizada (numpy) exacta de controllers/cbf_formation.py.
"""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "controllers"))
import formation_planner as fp  # noqa: E402

WHEEL_R, AXLE, MAX_WHEEL = 0.0975, 0.33, 12.3
KX, KY, KTH = 0.8, 1.5, 2.5
DT_PLAN = 0.1          # paso de planificación / control de alto nivel
DT_SIM = 0.05          # paso de integración de los robots


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ------------------------------------------------------------ trayectorias
def smooth_signal(rng, t, n_comp=4, fmin=0.004, fmax=0.03):
    s = np.zeros_like(t)
    for _ in range(n_comp):
        f = rng.uniform(fmin, fmax)
        s += rng.uniform(0.5, 1.0) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    return s / np.max(np.abs(s))


def integrate_unicycle(t, vt, wt, x0=0.0, y0=0.0, phi0=0.0):
    dt = t[1] - t[0]
    phi = phi0 + np.concatenate([[0.0], np.cumsum(0.5 * (wt[1:] + wt[:-1]) * dt)])
    x = x0 + np.concatenate([[0.0], np.cumsum(0.5 * (vt[1:] * np.cos(phi[1:]) + vt[:-1] * np.cos(phi[:-1])) * dt)])
    y = y0 + np.concatenate([[0.0], np.cumsum(0.5 * (vt[1:] * np.sin(phi[1:]) + vt[:-1] * np.sin(phi[:-1])) * dt)])
    return x, y, phi


def random_trajectory(seed, T=200.0, dt=DT_SIM, kmax=None, krange=(0.05, 0.25)):
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, T + 1e-9, dt)
    kmax = rng.uniform(*krange) if kmax is None else kmax
    vt = 0.65 + 0.25 * smooth_signal(rng, t)                 # [0.40, 0.90] m/s
    kap = kmax * smooth_signal(rng, t)                        # ambos sentidos
    wt = kap * vt
    x, y, phi = integrate_unicycle(t, vt, wt)
    return dict(t=t, x=x, y=y, phi=phi, vt=vt, wt=wt, kmax=float(np.max(np.abs(kap))),
                name=f"rand{seed}")


def ellipse_trajectory(dt=DT_SIM):
    p = dict(fp.P)
    p["dt"] = dt
    tr = fp.target_trajectory(p)
    tr["kmax"] = float(np.max(tr["wt"] / tr["vt"]))
    tr["name"] = "ellipse"
    return tr


def subsample(tr, dt=DT_PLAN):
    k = int(round(dt / (tr["t"][1] - tr["t"][0])))
    return {key: (v[::k] if isinstance(v, np.ndarray) else v) for key, v in tr.items()}


# ---------------------------------------------- planes fuera de línea (A-D)
def _gauss(f, sigma_s, dt):
    return fp.gauss_smooth(f, sigma_s, dt, periodic=False)


def _maxf(f, half_s, dt):
    n = int(round(half_s / dt))
    if n <= 0:
        return f.copy()
    fp_ = np.pad(f, n, mode="edge")
    out = np.full_like(f, -np.inf)
    for k in range(2 * n + 1):
        out = np.maximum(out, fp_[k:k + len(f)])
    return out


def plan_offline(tr, beta, th0, d0):
    """Planes A-D con la trayectoria completa (no periódica). Devuelve dict
    nombre -> (d (T,), theta (N,T)) o None si la estrategia no tiene solución."""
    dt = tr["t"][1] - tr["t"][0]
    n = len(tr["t"])
    rep = lambda th: np.repeat(np.asarray(th)[:, None], n, axis=1)
    out = {}
    dc, kL = fp.strategy_A(tr, beta)
    out["A"] = (np.full(n, min(dc, d0)), rep(th0))     # sin agrandar por encima de d0
    # B (escala variable): envolvente del peor caso suavizada (no periódica)
    kwc = fp.kappa_wc(tr, beta, th0)
    best = None
    for w in np.arange(0, 30.1, 4.0):
        for c in np.arange(2.0, 20.1, 3.0):
            for a in np.arange(0.0, 0.051, 0.01):
                kr = _gauss(np.clip(_maxf(kwc, w, dt) + a, 1.0 / d0, kL), c, dt)
                d = 1.0 / kr
                b, _, _ = fp.evaluate(tr, d, rep(th0), th0, dt)
                if np.all(np.abs(b) <= beta + 1e-9):
                    cost = np.mean(kL - kr)
                    if best is None or cost > best[0]:
                        best = (cost, d)
    out["B"] = (best[1], rep(th0)) if best is not None else out["A"]
    # C (ángulos constantes): puede no tener solución (Remark 2 del original)
    try:
        thc = fp.strategy_C(tr, beta, th0, d0, span=180.0, step=0.05)
        out["C"] = (np.full(n, d0), rep(thc))
    except RuntimeError:
        out["C"] = None
    # D (ángulos variables), versión no periódica
    try:
        out["D"] = (np.full(n, d0), _strategy_D(tr, beta, th0, d0))
    except RuntimeError:
        out["D"] = None
    return out


def _strategy_D(tr, beta, th0s, d0):
    dt = tr["t"][1] - tr["t"][0]
    n = len(tr["t"])
    th_r = np.zeros((len(th0s), n))
    for i, th0 in enumerate(th0s):
        grid, ok = fp.feasible_grid(tr, beta, th0, np.full(n, d0), 90.0, 0.05)
        dev = wrap(grid - th0)
        j0 = np.argmin(np.abs(dev))
        E = np.zeros(n)
        for k in range(n):
            if ok[j0, k]:
                continue
            cand = dev[ok[:, k]]
            if cand.size == 0:
                raise RuntimeError("D sin solución")
            E[k] = cand[np.argmin(np.abs(cand))]
        ep, en = np.maximum(E, 0), np.maximum(-E, 0)
        best = None
        for w in np.arange(0, 30.1, 4.0):
            for c in np.arange(2.0, 20.1, 3.0):
                for a in np.arange(0.0, 0.31, 0.05):
                    th = th0 + _gauss(_maxf(ep, w, dt) * (1 + a), c, dt) \
                        - _gauss(_maxf(en, w, dt) * (1 + a), c, dt)
                    b, _, _ = fp.evaluate(tr, np.full(n, d0), th[None, :],
                                          np.array([th0]), dt)
                    if np.max(np.abs(b)) <= beta:
                        cost = np.mean(np.abs(th - th0))
                        if best is None or cost < best[0]:
                            best = (cost, th)
        if best is None:
            raise RuntimeError("D sin solución")
        th_r[i] = best[1]
    return th_r


# --------------------------------------------- filtro CBF vectorizado (E)
class CBFBatch:
    """Misma lógica que cbf_formation.CBFFormation.step, para N robots a la vez."""

    def __init__(self, theta0, d0, beta, R=0.0, margin_deg=3.0, gamma=0.3,
                 horizon=3.0, d_min=1.0, d_max=8.0, dev_max=math.radians(45.0),
                 a_d=0.15, a_th=math.radians(2.5), v_d=1.0, v_th=math.radians(12.0),
                 k_d=0.15, k_th=0.15, w_d=1.0, grid=21,
                 w_turn_max=math.radians(3.0), w_smooth=20.0, terminal=True,
                 u_min=0.0, w_unc=0.0):
        self.th0 = np.asarray(theta0, float)
        self.u_min = u_min      # velocidad mínima de referencia (rumbo bien definido)
        self.w_unc = w_unc      # incertidumbre de wt en t+H (rad/s): terminal robusto
        self.N = len(self.th0)
        self.d0, self.beta, self.R = d0, beta, R
        self.margin = math.radians(margin_deg)
        self.gamma, self.H = gamma, horizon
        self.d_min, self.d_max, self.dev_max = d_min, d_max, dev_max
        self.a_d, self.a_th, self.v_d, self.v_th = a_d, a_th, v_d, v_th
        self.k_d, self.k_th = k_d, k_th
        self.w_d, self.w_th = w_d, d0 * d0
        self.n = grid
        self.w_turn_max, self.w_smooth, self.terminal = w_turn_max, w_smooth, terminal
        self.d = np.full(self.N, d0)
        self.th = self.th0.copy()
        self.u = np.zeros((self.N, 2))
        self.rel_last = None
        self.n_steps = 0
        self.n_hard_infeasible = 0      # robots-paso sin punto que cumpla lo duro
        self.n_soft = 0                 # robots-paso con relajación (duro o giro)
        self.max_hard_viol = 0.0
        self.cpu = 0.0

    def rel(self, vt, wt, d, th, dd, thd):
        vx = vt + dd * np.cos(th) - d * (wt + thd) * np.sin(th)
        vy = dd * np.sin(th) + d * (wt + thd) * np.cos(th)
        return np.arctan2(vy, vx), np.hypot(vx, vy)

    def beta_safe(self, d):
        b = self.beta - self.margin
        if self.R > 0:
            b = b - np.arcsin(np.minimum(1.0, self.R / np.maximum(d, 1e-6)))
        return b

    def h(self, vt, wt, d, th, dd, thd, th0):
        r, _ = self.rel(vt, wt, d, th, dd, thd)
        return self.beta_safe(d) - np.abs(wrap(th - th0 - r))

    def warm_start(self, vt, wt):
        for i in range(self.N):
            ds = self.d_min + (self.d0 - self.d_min) * np.arange(141) / 140.0
            ths = self.th0[i] + np.radians(0.5 * np.arange(-90, 91))
            D, TH = np.meshgrid(ds, ths, indexing="ij")
            ok = self.h(vt, wt, D, TH, 0.0, 0.0, self.th0[i]) >= self.margin
            c = self.w_d * (D - self.d0) ** 2 + self.w_th * (TH - self.th0[i]) ** 2
            c = np.where(ok, c, np.inf)
            k = np.unravel_index(np.argmin(c), c.shape)
            if np.isfinite(c[k]):
                self.d[i], self.th[i] = D[k], TH[k]
        self.u[:] = 0.0

    def hard_violation(self, vt, wt, dvt, dwt, dt, mu):
        """Violación de las restricciones duras (a)-(c) y de las cotas de
        aceleración para una entrada dada mu (N,2), sin avanzar el estado."""
        d, th, th0 = self.d, self.th, self.th0
        a, b = mu[:, 0], mu[:, 1]
        h0 = self.h(vt, wt, d, th, self.u[:, 0], self.u[:, 1], th0)
        hn = self.h(vt, wt, d, th, a, b, th0)
        h1 = self.h(vt + dvt * dt, wt + dwt * dt, d + a * dt, th + b * dt, a, b, th0)
        dH = np.clip(d + a * self.H, self.d_min, self.d_max)
        hH = self.h(vt + dvt * self.H, wt + dwt * self.H, dH, th + b * self.H, 0, 0, th0)
        rate = np.maximum(0, np.abs(a - self.u[:, 0]) - self.a_d * dt - 1e-12) + \
            np.maximum(0, np.abs(b - self.u[:, 1]) - self.a_th * dt - 1e-12)
        return dict(a=np.maximum(0, -hn), b=np.maximum(0, (1 - self.gamma) * np.minimum(h0, 0.2) - h1),
                    c=np.maximum(0, -hH), rate=rate, h0=h0)

    def step(self, vt, wt, dvt, dwt, dt):
        t0 = time.perf_counter()
        d, th, th0 = self.d, self.th, self.th0
        up_d, up_t = self.u[:, 0], self.u[:, 1]
        nom_d = np.clip(-self.k_d * (d - self.d0), -self.v_d, self.v_d)
        nom_t = np.clip(-self.k_th * wrap(th - th0), -self.v_th, self.v_th)
        lo_d = np.maximum(-self.v_d, up_d - self.a_d * dt)
        hi_d = np.minimum(self.v_d, up_d + self.a_d * dt)
        lo_t = np.maximum(-self.v_th, up_t - self.a_th * dt)
        hi_t = np.minimum(self.v_th, up_t + self.a_th * dt)
        lo_d = np.maximum(lo_d, np.minimum(hi_d, -self.gamma * (d - self.d_min) / dt))
        hi_d = np.minimum(hi_d, np.maximum(lo_d, self.gamma * (self.d_max - d) / dt))
        e = wrap(th - th0)
        lo_t = np.maximum(lo_t, np.minimum(hi_t, -self.gamma * (self.dev_max + e) / dt))
        hi_t = np.minimum(hi_t, np.maximum(lo_t, self.gamma * (self.dev_max - e) / dt))
        h0 = self.h(vt, wt, d, th, up_d, up_t, th0)
        vt1, wt1 = vt + dvt * dt, wt + dwt * dt
        vtH, wtH = vt + dvt * self.H, wt + dwt * self.H
        g = np.arange(self.n) / (self.n - 1)
        A = (lo_d[:, None] + (hi_d - lo_d)[:, None] * g[None, :])[:, :, None]   # (N,n,1)
        B = (lo_t[:, None] + (hi_t - lo_t)[:, None] * g[None, :])[:, None, :]   # (N,1,n)
        dN, thN, th0N = d[:, None, None], th[:, None, None], th0[:, None, None]
        hn = self.h(vt, wt, dN, thN, A, B, th0N)
        h1 = self.h(vt1, wt1, dN + A * dt, thN + B * dt, A, B, th0N)
        hard = np.maximum(0.0, -hn) + np.maximum(
            0.0, (1 - self.gamma) * np.minimum(h0, 0.2)[:, None, None] - h1)
        if self.terminal:
            dH = np.clip(dN + A * self.H, self.d_min, self.d_max)
            hH = self.h(vtH, wtH, dH, thN + B * self.H, 0.0, 0.0, th0N)
            if self.w_unc > 0:
                for sgn in (-1.0, 1.0):
                    hH = np.minimum(hH, self.h(vtH, wtH + sgn * self.w_unc, dH,
                                               thN + B * self.H, 0.0, 0.0, th0N))
            hard = hard + 0.5 * np.maximum(0.0, -hH)
            if self.u_min > 0:
                _, UH = self.rel(vtH, wtH, dH, thN + B * self.H, 0.0, 0.0)
                hard = hard + np.maximum(0.0, self.u_min - UH)
        if self.u_min > 0:
            _, Un = self.rel(vt, wt, dN, thN, A, B)
            hard = hard + np.maximum(0.0, self.u_min - Un)
        viol = hard
        if self.w_turn_max is not None and self.rel_last is not None:
            r, _ = self.rel(vt, wt, dN, thN, A, B)
            viol = viol + 0.2 * np.maximum(
                0.0, np.abs(wrap(r - self.rel_last[:, None, None])) / dt - self.w_turn_max)
        cost = (self.w_d * (A - nom_d[:, None, None]) ** 2
                + self.w_th * (B - nom_t[:, None, None]) ** 2
                + self.w_smooth * (self.w_d * (A - up_d[:, None, None]) ** 2
                                   + self.w_th * (B - up_t[:, None, None]) ** 2))
        feas = viol <= 1e-12
        flat_c = np.where(feas, cost, np.inf).reshape(self.N, -1)
        flat_v = viol.reshape(self.N, -1)
        flat_cv = (flat_v * 1e6 + cost.reshape(self.N, -1) * 1e-6)
        has = feas.reshape(self.N, -1).any(axis=1)
        idx = np.where(has, np.argmin(flat_c, axis=1), np.argmin(flat_cv, axis=1))
        hard_min = hard.reshape(self.N, -1).min(axis=1)
        self.n_hard_infeasible += int(np.sum(hard_min > 1e-12))
        self.n_soft += int(np.sum(~has))
        self.n_steps += self.N
        ia, ib = np.unravel_index(idx, (self.n, self.n))
        a = A[np.arange(self.N), ia, 0]
        b = B[np.arange(self.N), 0, ib]
        hsel = hard.reshape(self.N, -1)[np.arange(self.N), idx]
        self.max_hard_viol = max(self.max_hard_viol, float(hsel.max()))
        self.u = np.stack([a, b], axis=1)
        self.rel_last, _ = self.rel(vt, wt, d, th, a, b)
        self.d = np.clip(d + a * dt, self.d_min, self.d_max)
        self.th = th + b * dt
        self.cpu += time.perf_counter() - t0
        return self.d, self.th, a, b


E_KW = dict()
E1_KW = dict(margin_deg=1.0, a_d=0.25, a_th=math.radians(4.0), w_turn_max=None, w_smooth=0.0)
# CBF-QP miope (literatura: Agrawal & Sreenath 2017; Wang et al. 2017): misma
# barrera y margen, sin conjunto terminal, sin cota de giro ni suavizado.
CBF_KW = dict(margin_deg=3.0, a_d=0.25, a_th=math.radians(4.0), w_turn_max=None,
              w_smooth=0.0, terminal=False)
ONLINE = dict(E=E_KW, E1=E1_KW, CBF=CBF_KW)


# ------------------------------------------------------ simulación cerrada
def predict_pose(x, y, phi, v, w, dv, dw, tau, nsub=10):
    """Predictor: integra el uniciclo del objetivo durante tau segundos con
    (v, w) y su tendencia (dv, dw)."""
    if tau <= 0:
        return x, y, phi, v, w
    h = tau / nsub
    for k in range(nsub):
        s = (k + 0.5) * h
        vv, ww = v + dv * s, w + dw * s
        ph = phi + ww * h / 2
        x, y, phi = x + vv * math.cos(ph) * h, y + vv * math.sin(ph) * h, phi + ww * h
    return x, y, phi, v + dv * tau, w + dw * tau


def simulate(tr, strategy, plan=None, beta=math.radians(30.0), th0=None, d0=5.0,
             tau=0.0, sigma=0.0, predictor=False, tau_hat=None, seed=0, R=0.0,
             init_pert=True, ekw=None, return_logs=False):
    """Lazo cerrado. tr: trayectoria a DT_SIM. plan: (d (Tp,), th (N,Tp)) a
    DT_PLAN para estrategias fuera de línea. Devuelve dict de métricas."""
    rng = np.random.default_rng(seed)
    th0 = np.radians(fp.P["theta0_deg"]) if th0 is None else np.asarray(th0)
    N = len(th0)
    t = tr["t"]
    nT = len(t)
    ratio = int(round(DT_PLAN / DT_SIM))
    s_del = int(round(tau / DT_SIM))
    tau_hat = tau if tau_hat is None else tau_hat
    online = strategy in ONLINE
    if online:
        kw = dict(ONLINE[strategy])
        if ekw:
            kw.update(ekw)
        cbf = CBFBatch(th0, d0, beta, R=R, **kw)
        cbf.warm_start(tr["vt"][0], tr["wt"][0])
    elif strategy == "rigid":
        plan = (np.full(nT // ratio + 1, d0), np.repeat(th0[:, None], nT // ratio + 1, axis=1))
    pd, pth = (plan if not online else (None, None))
    if not online:
        pdd = np.gradient(pd, DT_PLAN)
        pthd = np.gradient(pth, DT_PLAN, axis=1)
        nP = len(pd)
    # estado de los robots
    def plan_at(tq):
        kq = min(max(tq / DT_PLAN, 0.0), nP - 1.000001)
        k = int(kq)
        a = kq - k
        L = lambda arr: arr[..., k] * (1 - a) + arr[..., k + 1] * a
        return L(pd), L(pth), L(pdd), L(pthd)
    # ruido de medida (se re-muestrea cada DT_PLAN y se mantiene)
    sp, sph, sv, sw = 0.01 * sigma, math.radians(0.1 * sigma), sigma / 1e3, sigma / 1e4
    vf, wf = tr["vt"][0], tr["wt"][0]
    alpha = DT_SIM / 0.5                      # filtro de 1er orden, 0.5 s
    hist = []
    # referencias iniciales
    if online:
        d, th, dd, thd = cbf.d.copy(), cbf.th.copy(), np.zeros(N), np.zeros(N)
    else:
        d, th, dd, thd = plan_at(0.0)
        d = np.broadcast_to(d, (N,)).copy()
    xt, yt, pt = tr["x"][0], tr["y"][0], tr["phi"][0]
    rel0, _ = _rel(tr["vt"][0], tr["wt"][0], d, th, dd, thd)
    X = xt + d * np.cos(pt + th)
    Y = yt + d * np.sin(pt + th)
    PH = pt + rel0
    if init_pert:
        X = X + rng.normal(0, 0.1, N); Y = Y + rng.normal(0, 0.1, N)
        PH = PH + rng.normal(0, math.radians(2), N)
    rel_prev = None
    meas = None
    beta_log = np.zeros((nT, N))
    full_ok = np.zeros(nT, bool)
    dist_t = np.zeros((nT, N))
    dij_min = np.inf
    wmax = 0.0
    W_log = np.zeros((nT, N))
    dev_d = np.zeros(nT)
    dev_th = np.zeros(nT)
    D_log = np.zeros((nT, N))
    TH_log = np.zeros((nT, N))
    for k in range(nT):
        tk = t[k]
        # ---- medida del objetivo (retardada, con ruido), cada DT_PLAN
        if k % ratio == 0 or meas is None:
            kd = max(k - s_del, 0)
            meas = (tr["x"][kd] + rng.normal(0, sp) if sigma else tr["x"][kd],
                    tr["y"][kd] + rng.normal(0, sp) if sigma else tr["y"][kd],
                    tr["phi"][kd] + rng.normal(0, sph) if sigma else tr["phi"][kd],
                    tr["vt"][kd] + rng.normal(0, sv) if sigma else tr["vt"][kd],
                    tr["wt"][kd] + rng.normal(0, sw) if sigma else tr["wt"][kd],
                    t[kd])
        mx, my, mph, mv, mw, mts = meas
        vf += alpha * (mv - vf)
        wf += alpha * (mw - wf)
        if k % ratio == 0:
            hist.append((tk, vf, wf))
            while len(hist) > 1 and hist[0][0] < tk - 0.5 - 1e-9:
                hist.pop(0)
        h0 = hist[0]
        span = tk - h0[0]
        dv = (vf - h0[1]) / span if span > 0 else 0.0
        dw = (wf - h0[2]) / span if span > 0 else 0.0
        # ---- predictor (compensación del retardo)
        if predictor and tau_hat > 0:
            ex, ey, eph, ev, ew = predict_pose(mx, my, mph, vf, wf, dv, dw, tau_hat)
            t_ref = tk
        else:
            ex, ey, eph, ev, ew = mx, my, mph, vf, wf
            t_ref = mts
        # ---- referencia de la formación
        if online:
            if k % ratio == 0:
                cbf.step(ev, ew, dv, dw, DT_PLAN)
            lag = DT_PLAN - (k % ratio) * DT_SIM
            d = cbf.d - cbf.u[:, 0] * lag
            th = cbf.th - cbf.u[:, 1] * lag
            dd, thd = cbf.u[:, 0], cbf.u[:, 1]
        else:
            d, th, dd, thd = plan_at(t_ref)
            d = np.broadcast_to(d, (N,))
            dd = np.broadcast_to(dd, (N,))
        rel, vr = _rel(ev, ew, d, th, dd, thd)
        wr = ew + (wrap(rel - rel_prev) / DT_SIM if rel_prev is not None else 0.0)
        rel_prev = rel
        xr = ex + d * np.cos(eph + th)
        yr = ey + d * np.sin(eph + th)
        phr = eph + rel
        # ---- Kanayama + saturación de ruedas
        dx, dy = xr - X, yr - Y
        exx = np.cos(PH) * dx + np.sin(PH) * dy
        eyy = -np.sin(PH) * dx + np.cos(PH) * dy
        eth = wrap(phr - PH)
        v = vr * np.cos(eth) + KX * exx
        w = wr + vr * (KY * eyy + KTH * np.sin(eth))
        l = (v - w * AXLE / 2) / WHEEL_R
        r = (v + w * AXLE / 2) / WHEEL_R
        s = np.maximum(1.0, np.maximum(np.abs(l), np.abs(r)) / MAX_WHEEL)
        v, w = v / s, w / s
        # ---- métricas con la verdad
        xt, yt = tr["x"][k], tr["y"][k]
        bear = np.arctan2(yt - Y, xt - X)
        b = wrap(bear - (PH + th0 + np.pi))
        dist = np.hypot(xt - X, yt - Y)
        beta_log[k] = b
        dist_t[k] = dist
        lim = beta - (np.arcsin(np.minimum(1, R / dist)) if R > 0 else 0.0)
        full_ok[k] = np.all(np.abs(b) <= lim)
        if k > 20:
            wmax = max(wmax, float(np.max(np.abs(w))))
        W_log[k] = w
        dX = X[:, None] - X[None, :]
        dY = Y[:, None] - Y[None, :]
        Dm = np.hypot(dX, dY) + np.eye(N) * 1e9
        dij_min = min(dij_min, float(Dm.min()))
        D_log[k] = d
        TH_log[k] = th
        dev_d[k] = np.mean(np.abs(d - d0))
        dev_th[k] = np.mean(np.abs(wrap(th - th0)))
        # ---- integración
        X = X + v * np.cos(PH + w * DT_SIM / 2) * DT_SIM
        Y = Y + v * np.sin(PH + w * DT_SIM / 2) * DT_SIM
        PH = PH + w * DT_SIM
    k0 = int(round(5.0 / DT_SIM))           # 5 s de transitorio inicial
    ab = np.abs(beta_log[k0:])
    vis = np.all(ab <= beta, axis=1)
    # racha más larga de pérdida
    lost = ~vis
    longest = 0
    cur = 0
    for x in lost:
        cur = cur + 1 if x else 0
        longest = max(longest, cur)
    wsm = np.abs(np.diff(W_log[k0:], axis=0)).mean() / DT_SIM
    out = dict(
        pct_vis=100.0 * float(np.mean(vis)),
        pct_full=100.0 * float(np.mean(full_ok[k0:])),
        margin_deg=math.degrees(beta - float(ab.max())),
        p95_beta_deg=math.degrees(float(np.percentile(ab.max(axis=1), 95))),
        longest_loss_s=longest * DT_SIM,
        min_dist_target=float(dist_t[k0:].min()),
        min_dist_robots=dij_min,
        max_w_deg=math.degrees(wmax),
        mean_abs_wdot=math.degrees(float(wsm)),
        mean_dev_d=float(dev_d[k0:].mean()),
        mean_dev_th_deg=math.degrees(float(dev_th[k0:].mean())),
    )
    if online:
        out.update(cpu_ms_step=1e3 * cbf.cpu / max(1, cbf.n_steps / N),
                   hard_infeas_pct=100.0 * cbf.n_hard_infeasible / max(1, cbf.n_steps),
                   soft_pct=100.0 * cbf.n_soft / max(1, cbf.n_steps),
                   max_hard_viol_deg=math.degrees(cbf.max_hard_viol))
    if return_logs:
        out["logs"] = dict(t=t, beta=beta_log, d=D_log, th=TH_log, w=W_log, th0=th0)
    return out


def _rel(vt, wt, d, th, dd, thd):
    vx = vt + dd * np.cos(th) - d * (wt + thd) * np.sin(th)
    vy = dd * np.sin(th) + d * (wt + thd) * np.cos(th)
    return np.arctan2(vy, vx), np.hypot(vx, vy)
