"""Supervisor que mide, con la pose real de Webots, el ángulo beta_ti del
objetivo en la cámara de cada robot y lo guarda en logs/log_<estrategia>.csv.
Al terminar una vuelta (T s) escribe el resumen y pausa la simulación."""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from controller import Supervisor  # noqa: E402
from common_plan import ROOT, Plan, strategy_from_args, wrap  # noqa: E402

sup = Supervisor()
ts = int(sup.getBasicTimeStep())
strategy = strategy_from_args()
plan = Plan(strategy)
tag = strategy
for a in sys.argv[1:]:
    if a.startswith("tag="):
        tag = a.split("=", 1)[1]
skip = 2.0      # s iniciales que no cuentan en el resumen (arranque)
for a in sys.argv[1:]:
    if a.startswith("skip="):
        skip = float(a.split("=", 1)[1])
K = int(round(skip / 0.1))
R = float(plan.raw.get("extra", {}).get("target_radius", 0.0))
N = len(plan.theta0)
tgt = sup.getFromDef("TARGET")
fol = [sup.getFromDef(f"F{i + 1}") for i in range(N)]
mount = [wrap(th0 + math.pi) for th0 in plan.theta0]   # cámara respecto al avance

os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
path = os.path.join(ROOT, "logs", f"log_{tag}.csv")
f = open(path, "w")
cols = ["t", "xt", "yt", "phit"]
for i in range(N):
    cols += [f"x{i + 1}", f"y{i + 1}", f"phi{i + 1}", f"d{i + 1}", f"beta{i + 1}"]
f.write(",".join(cols) + "\n")

def pose(node):
    p = node.getPosition()
    R = node.getOrientation()
    return p[0], p[1], math.atan2(R[3], R[0])

VIDEO = os.environ.get("FORMATION_VIDEO")   # carpeta: vista 3D que sigue al objetivo cada 0.2 s
vid_k = 0
if VIDEO:
    os.makedirs(VIDEO, exist_ok=True)
    vp = None
    ch = sup.getRoot().getField("children")
    for k in range(ch.getCount()):
        if ch.getMFNode(k).getTypeName() == "Viewpoint":
            vp = ch.getMFNode(k)
    vp_pos = vp.getField("position")
    vp.getField("follow").setSFString("") if vp.getField("follow") else None
    # misma orientación del mundo (mira hacia +y, 47 grados hacia abajo), más cerca
    OFF = (0.0, -23.0, 24.9)   # alejada para que quepan los 5 robots (±5 m) en la vista 3D

betas = [[] for _ in range(N)]
full = [[] for _ in range(N)]   # objetivo completo (radio R) dentro del FOV
dmin_t = float("inf")
dmin_rr = float("inf")
next_log = 0.0
done = False
while sup.step(ts) != -1:
    t = sup.getTime()
    if VIDEO and not done:
        xt_, yt_, _ = pose(tgt)
        vp_pos.setSFVec3f([xt_ + OFF[0], yt_ + OFF[1], OFF[2]])
        if t + 1e-9 >= 0.2 * vid_k:
            sup.exportImage(os.path.join(VIDEO, f"view_{vid_k:05d}.jpg"), 85)
            vid_k += 1
    if done or t + 1e-9 < next_log:
        continue
    next_log += 0.1
    xt, yt, pt = pose(tgt)
    row = [t, xt, yt, math.degrees(pt)]
    for i, n in enumerate(fol):
        x, y, ph = pose(n)
        bearing = math.atan2(yt - y, xt - x)
        b = math.degrees(wrap(bearing - (ph + mount[i])))
        betas[i].append(b)
        dist = math.hypot(xt - x, yt - y)
        bR = math.degrees(math.asin(min(1.0, R / dist))) if R > 0 else 0.0
        full[i].append(abs(b) + bR <= math.degrees(plan.beta_lim))
        if t > skip:
            dmin_t = min(dmin_t, dist)
        row += [x, y, math.degrees(ph), dist, b]
    if t > skip:
        ps = [n.getPosition() for n in fol]
        for a in range(N):
            for c in range(a + 1, N):
                dmin_rr = min(dmin_rr, math.hypot(ps[a][0] - ps[c][0], ps[a][1] - ps[c][1]))
    f.write(",".join(f"{v:.4f}" for v in row) + "\n")
    if t >= plan.T:
        f.close()
        lim = math.degrees(plan.beta_lim)
        lines = [f"Experimento {tag} (plan {strategy}): una vuelta completada ({plan.T:.0f} s)"]
        for i in range(N):
            bi = betas[i][K:]          # se descarta el arranque (skip)
            inside = 100.0 * sum(abs(b) <= lim for b in bi) / len(bi)
            lines.append(f"  robot {i + 1}: max|beta| = {max(abs(b) for b in bi):6.2f} deg,"
                         f" en FOV {inside:5.1f} % del tiempo")
        if R > 0:
            lines.append("  objetivo completo (R=%.2f m) en FOV: " % R + ", ".join(
                "%.1f %%" % (100.0 * sum(fi[K:]) / len(fi[K:])) for fi in full))
        lines.append(f"  distancia mínima robot-objetivo {dmin_t:.2f} m, entre robots {dmin_rr:.2f} m")
        txt = "\n".join(lines)
        import json
        summ = dict(tag=tag, plan=strategy, beta_lim=math.degrees(plan.beta_lim),
                    max_abs_beta=[max(abs(b) for b in bi[K:]) for bi in betas],
                    pct_fov=[100.0 * sum(abs(b) <= math.degrees(plan.beta_lim) for b in bi[K:]) / len(bi[K:]) for bi in betas],
                    pct_full_target=[100.0 * sum(fi[K:]) / len(fi[K:]) for fi in full],
                    dmin_target=dmin_t, dmin_robots=dmin_rr, target_radius=R)
        with open(os.path.join(ROOT, "logs", f"summary_{tag}.json"), "w") as js:
            json.dump(summ, js, indent=1)
        print(txt)
        with open(os.path.join(ROOT, "logs", f"summary_{tag}.txt"), "w") as s:
            s.write(txt + "\n")
        done = True
        if os.environ.get("FORMATION_AUTOQUIT"):      # ejecución por lotes
            sup.simulationQuit(0)
        else:
            sup.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)
