"""Utilidades compartidas por los controladores (solo biblioteca estándar)."""
import json
import math
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# Pioneer 3-DX (valores del PROTO de Webots)
WHEEL_RADIUS = 0.0975
AXLE = 0.33
MAX_WHEEL = 12.3  # rad/s


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def strategy_from_args(default="A"):
    for a in sys.argv[1:]:
        if a.startswith("strategy="):
            return a.split("=", 1)[1]
    return default


def arg_int(name, default=0):
    for a in sys.argv[1:]:
        if a.startswith(name + "="):
            return int(a.split("=", 1)[1])
    return default


class Plan:
    def __init__(self, strategy):
        path = os.path.join(ROOT, "plans", f"plan_{strategy}.json")
        with open(path) as f:
            p = json.load(f)
        self.raw = p
        self.strategy = strategy
        self.t = p["t"]
        self.dt = self.t[1] - self.t[0]
        self.T = self.t[-1]
        self.n = len(self.t)
        self.tg = p["target"]
        self.theta0 = p["theta0"]
        self.d = p["d"]
        self.theta = p["theta"]
        self.beta = p["beta_planned"]
        self.vr = p["vr"]
        self.wr = p["wr"]
        self.beta_lim = math.radians(p["params"]["beta_deg"])

    def idx(self, t):
        """Índice e interpolación lineal (la trayectoria es periódica)."""
        tm = t % self.T
        k = int(tm / self.dt)
        k = min(k, self.n - 2)
        a = (tm - self.t[k]) / self.dt
        return k, a

    @staticmethod
    def lerp(arr, k, a):
        return arr[k] * (1 - a) + arr[k + 1] * a

    def target_ref(self, t):
        k, a = self.idx(t)
        L = self.lerp
        # phi está "unwrapped": interpolar y luego envolver
        return (L(self.tg["x"], k, a), L(self.tg["y"], k, a),
                wrap(L(self.tg["phi"], k, a)),
                L(self.tg["vt"], k, a), L(self.tg["wt"], k, a))

    def robot_ref(self, i, t):
        """d, theta_i, (phi_ri - phi_t), v_ri, w_ri en el instante t."""
        k, a = self.idx(t)
        L = self.lerp
        d = L(self.d[i], k, a) if isinstance(self.d[0], list) else L(self.d, k, a)
        th = L(self.theta[i], k, a)
        b = L(self.beta[i], k, a)
        rel = th - self.theta0[i] - b          # phi_ri - phi_t
        return d, th, rel, L(self.vr[i], k, a), L(self.wr[i], k, a)


def tracking_control(x, y, phi, xr, yr, phir, vr, wr,
                     kx=0.8, ky=1.5, kth=2.5):
    """Controlador de seguimiento de Kanayama para uniciclo."""
    dx, dy = xr - x, yr - y
    ex = math.cos(phi) * dx + math.sin(phi) * dy
    ey = -math.sin(phi) * dx + math.cos(phi) * dy
    eth = wrap(phir - phi)
    v = vr * math.cos(eth) + kx * ex
    w = wr + vr * (ky * ey + kth * math.sin(eth))
    return v, w


def wheel_speeds(v, w):
    l = (v - w * AXLE / 2.0) / WHEEL_RADIUS
    r = (v + w * AXLE / 2.0) / WHEEL_RADIUS
    s = max(1.0, abs(l) / MAX_WHEEL, abs(r) / MAX_WHEEL)
    return l / s, r / s
