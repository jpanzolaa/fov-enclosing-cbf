"""
Estrategia E (propuesta, no está en el artículo): filtro de seguridad en línea
basado en funciones de barrera de control (CBF) en tiempo discreto con
predicción.

Cada robot i adapta EN LÍNEA su propia escala d_i y su ángulo theta_i usando
solo la medida actual de la velocidad del objetivo (vt, wt) y su tendencia
(dvt, dwt). No necesita conocer de antemano la trayectoria del objetivo (las
estrategias B y D sí) ni su curvatura máxima (A y C sí).

Entrada de control  u = (d_dot, theta_dot).
Barrera de visibilidad  h = beta_s - |beta_i(u)|, con beta_s = beta - margen
(y menos beta_R si el objetivo tiene radio R, Sec. IV-F). Restricciones:
  (1) h(t) >= 0                                  (FOV ahora)
  (2) h(t + dt) >= (1 - gamma) h(t)              (condición CBF discreta)
  (3) h(t + H) >= 0 con u = 0 en t + H           (conjunto terminal, horizonte H)
  (4) d_min <= d,  |u - u_prev| <= a_max dt      (colisión y suavidad)
Objetivo: min W_d (d_dot - d_dot_nom)^2 + W_t (theta_dot - theta_dot_nom)^2,
con el nominal que devuelve la formación a (d0, theta0).
El QP de 2 variables se resuelve de forma exacta por muestreo de una rejilla
dentro de la caja de velocidades admisibles (sin linealizar).

Solo biblioteca estándar, para poder usarlo dentro de Webots.
"""
import math


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class CBFFormation:
    def __init__(self, theta0, d0, beta, R=0.0, margin_deg=3.0, gamma=0.3,
                 horizon=3.0, d_min=1.0, d_max=8.0,
                 dev_max=math.radians(45.0), a_d=0.15,
                 a_th=math.radians(2.5), v_d=1.0, v_th=math.radians(12.0),
                 k_d=0.15, k_th=0.15, w_d=1.0, grid=21,
                 w_turn_max=math.radians(3.0), w_smooth=20.0, terminal=True):
        """Versión 2 (por defecto): margen de 3 deg y giros suavizados.
        w_turn_max: cota del giro extra del robot respecto al objetivo,
        |d/dt (phi_ri - phi_t)| <= w_turn_max (restricción blanda);
        w_smooth: penaliza el cambio de u entre pasos (suavidad).
        Para la versión 1: margin_deg=1, a_d=0.25, a_th=4 deg/s^2,
        w_turn_max=None, w_smooth=0."""
        self.th0 = theta0
        self.d0 = d0
        self.beta = beta
        self.R = R
        self.margin = math.radians(margin_deg)
        self.gamma = gamma
        self.H = horizon
        self.d_min, self.d_max = d_min, d_max
        self.dev_max = dev_max
        self.a_d, self.a_th = a_d, a_th
        self.v_d, self.v_th = v_d, v_th
        self.k_d, self.k_th = k_d, k_th
        self.w_d, self.w_th = w_d, d0 * d0     # pesos comparables (m/s)
        self.n = grid
        self.w_turn_max = w_turn_max
        self.w_smooth = w_smooth
        self.terminal = terminal   # False: CBF-QP miope (literatura, sin horizonte)
        self.n_soft = 0            # pasos en que se usó la relajación blanda
        self.rel_last = None
        self.d = d0
        self.th = theta0
        self.u = (0.0, 0.0)
        self.h_now = None

    # --- geometría -------------------------------------------------------
    def rel(self, vt, wt, d, th, dd, thd):
        """phi_ri - phi_t (dirección de avance del robot respecto al objetivo)."""
        vx = vt + dd * math.cos(th) - d * (wt + thd) * math.sin(th)
        vy = dd * math.sin(th) + d * (wt + thd) * math.cos(th)
        return math.atan2(vy, vx), math.hypot(vx, vy)

    def beta_of(self, vt, wt, d, th, dd, thd):
        r, _ = self.rel(vt, wt, d, th, dd, thd)
        return _wrap(th - self.th0 - r)

    def beta_safe(self, d):
        b = self.beta - self.margin
        if self.R > 0:
            b -= math.asin(min(1.0, self.R / max(d, 1e-6)))
        return b

    def h(self, vt, wt, d, th, dd, thd):
        return self.beta_safe(d) - abs(self.beta_of(vt, wt, d, th, dd, thd))

    # --- un paso del filtro ---------------------------------------------
    def step(self, vt, wt, dvt, dwt, dt, advance=True):
        d, th = self.d, self.th
        up_d, up_t = self.u
        nom_d = max(-self.v_d, min(self.v_d, -self.k_d * (d - self.d0)))
        nom_t = max(-self.v_th, min(self.v_th, -self.k_th * _wrap(th - self.th0)))
        lo_d = max(-self.v_d, up_d - self.a_d * dt)
        hi_d = min(self.v_d, up_d + self.a_d * dt)
        lo_t = max(-self.v_th, up_t - self.a_th * dt)
        hi_t = min(self.v_th, up_t + self.a_th * dt)
        # CBF de colisión con el objetivo: d_dot >= -gamma (d - d_min) / dt
        lo_d = max(lo_d, min(hi_d, -self.gamma * (d - self.d_min) / dt))
        hi_d = min(hi_d, max(lo_d, self.gamma * (self.d_max - d) / dt))
        # límite de deformación |theta - theta0| <= dev_max (barrera en theta)
        e = _wrap(th - self.th0)
        lo_t = max(lo_t, min(hi_t, -self.gamma * (self.dev_max + e) / dt))
        hi_t = min(hi_t, max(lo_t, self.gamma * (self.dev_max - e) / dt))
        h0 = self.h(vt, wt, d, th, up_d, up_t)
        vt1, wt1 = vt + dvt * dt, wt + dwt * dt
        vtH, wtH = vt + dvt * self.H, wt + dwt * self.H
        best, best_viol = None, None
        n = self.n
        for i in range(n):
            a = lo_d + (hi_d - lo_d) * i / (n - 1)
            for j in range(n):
                b = lo_t + (hi_t - lo_t) * j / (n - 1)
                hn = self.h(vt, wt, d, th, a, b)
                h1 = self.h(vt1, wt1, d + a * dt, th + b * dt, a, b)
                dH = min(self.d_max, max(self.d_min, d + a * self.H))
                # conjunto terminal: en t+H la configuración debe ser factible
                # en reposo (u = 0), para no "sostener" el FOV moviéndose
                hH = self.h(vtH, wtH, dH, th + b * self.H, 0.0, 0.0)
                viol = (max(0.0, -hn) + max(0.0, (1 - self.gamma) * min(h0, 0.2) - h1)
                        + (0.5 * max(0.0, -hH) if self.terminal else 0.0))
                if self.w_turn_max is not None and self.rel_last is not None:
                    r, _ = self.rel(vt, wt, d, th, a, b)
                    viol += 0.2 * max(0.0, abs(_wrap(r - self.rel_last)) / dt
                                      - self.w_turn_max)
                cost = (self.w_d * (a - nom_d) ** 2 + self.w_th * (b - nom_t) ** 2
                        + self.w_smooth * (self.w_d * (a - up_d) ** 2
                                           + self.w_th * (b - up_t) ** 2))
                if viol <= 1e-12:
                    if best is None or cost < best[0]:
                        best = (cost, a, b)
                elif best is None:
                    key = (viol, cost)
                    if best_viol is None or key < best_viol[0]:
                        best_viol = (key, a, b)
        if best is None:
            self.n_soft += 1
        _, a, b = best if best is not None else best_viol
        self.u = (a, b)
        self.h_now = self.h(vt, wt, d, th, a, b)
        self.rel_last, _ = self.rel(vt, wt, d, th, a, b)
        if advance:
            self.d = min(self.d_max, max(self.d_min, d + a * dt))
            self.th = th + b * dt
        return self.d, self.th, a, b

    def warm_start(self, vt, wt, dt=0.1, steps=0):
        """Configuración inicial factible (el artículo supone que la formación
        arranca bien configurada): la (d, theta) estática más cercana a
        (d0, theta0) que cumple el FOV con el objetivo en su estado inicial."""
        best = None
        for i in range(0, 141):
            d = self.d_min + (self.d0 - self.d_min) * i / 140.0
            for j in range(-90, 91):
                th = self.th0 + math.radians(0.5 * j)
                if self.h(vt, wt, d, th, 0.0, 0.0) < self.margin:
                    continue
                c = self.w_d * (d - self.d0) ** 2 + self.w_th * (th - self.th0) ** 2
                if best is None or c < best[0]:
                    best = (c, d, th)
        if best is not None:
            self.d, self.th = best[1], best[2]
        self.u = (0.0, 0.0)
