"""Robot de la formación (Pioneer 3-DX con cámara fija).
controllerArgs: strategy=<none|A|B|C|D> index=<0..N-1>
Referencia: q_ri = q_t + d(t) [cos(phi_t+theta_i), sin(phi_t+theta_i)],
phi_ri = phi_t + (phi_ri - phi_t)_plan, velocidades v_ri, w_ri del plan
(ecs. 9-13 del artículo) como prealimentación + control de Kanayama."""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from controller import Robot  # noqa: E402
from common_plan import (Plan, arg_int, strategy_from_args, tracking_control,  # noqa: E402
                         wheel_speeds, wrap)
from cbf_formation import CBFFormation  # noqa: E402

robot = Robot()
ts = int(robot.getBasicTimeStep())
plan = Plan(strategy_from_args())
i = arg_int("index")
delay = 0.0
pred = False
for a in sys.argv[1:]:
    if a.startswith("delay="):
        delay = float(a.split("=", 1)[1])   # retardo de la estimación (Fig. 10)
    if a.startswith("pred="):
        pred = a.split("=", 1)[1] not in ("0", "", "false")   # predictor del retardo


def predict(x, y, phi, v, w, dv, dw, tau, nsub=10):
    """Integra el uniciclo del objetivo durante tau s (compensación del retardo)."""
    h = tau / nsub
    for k in range(nsub):
        s = (k + 0.5) * h
        vv, ww = v + dv * s, w + dw * s
        ph = phi + ww * h / 2
        x, y, phi = x + vv * math.cos(ph) * h, y + vv * math.sin(ph) * h, phi + ww * h
    return x, y, wrap(phi), v + dv * tau, w + dw * tau


phist = []        # (t_msg, vt, wt) para la tendencia usada por el predictor

gps = robot.getDevice("gps"); gps.enable(ts)
imu = robot.getDevice("imu"); imu.enable(ts)
rx = robot.getDevice("receiver"); rx.enable(ts)
cam = robot.getDevice("camera"); cam.enable(4 * ts)   # solo para visualizar
VIDEO = os.environ.get("FORMATION_VIDEO")   # carpeta: guarda la imagen de la cámara cada 0.2 s
if VIDEO:
    cam.enable(ts)
    os.makedirs(VIDEO, exist_ok=True)
vid_k = 0
lm = robot.getDevice("left wheel"); rm = robot.getDevice("right wheel")
for m in (lm, rm):
    m.setPosition(float("inf")); m.setVelocity(0.0)

# Estrategia E (propuesta): filtro CBF en línea con la medida de vt, wt
online = plan.strategy.startswith("E")
if online:
    R = float(plan.raw.get("extra", {}).get("target_radius", 0.0))
    kw = {}
    if plan.strategy.startswith("E1"):            # versión 1 (ablación)
        kw = dict(margin_deg=1.0, a_d=0.25, a_th=math.radians(4.0),
                  w_turn_max=None, w_smooth=0.0)
    cbf = CBFFormation(plan.theta0[i], plan.raw["params"]["d0"], plan.beta_lim, R=R, **kw)
    cbf.d = plan.d[i][0] if isinstance(plan.d[0], list) else plan.d[0]
    cbf.th = plan.theta[i][0]
    hist = []                      # (t, vt, wt) para estimar la tendencia
    next_ctl, rel_prev, w_ff = 0.0, None, 0.0
CTL_DT = 0.1

buf = []          # mensajes del objetivo; se usa el de hace `delay` s
while robot.step(ts) != -1:
    if VIDEO and robot.getTime() + 1e-9 >= 0.2 * vid_k:
        cam.saveImage(os.path.join(VIDEO, f"cam{i + 1}_{vid_k:05d}.jpg"), 85)
        vid_k += 1
    while rx.getQueueLength() > 0:
        buf.append(json.loads(rx.getString() if hasattr(rx, "getString")
                              else rx.getData().decode()))
        rx.nextPacket()
    if not buf:
        continue
    t = robot.getTime()
    while len(buf) > 1 and buf[1][0] <= t - delay:
        buf.pop(0)
    target = buf[0]
    # con retardo, toda la referencia (pose del objetivo y plan) llega tarde
    tref = max(0.0, t - delay) if delay > 0 else t
    tmsg, xt, yt, phit, vtm, wtm = target
    if pred and delay > 0:
        if not phist or phist[-1][0] < tmsg:
            phist.append((tmsg, vtm, wtm))
            while len(phist) > 1 and phist[0][0] < tmsg - 0.5:
                phist.pop(0)
        sp = phist[-1][0] - phist[0][0]
        pdv = (phist[-1][1] - phist[0][1]) / sp if sp > 0 else 0.0
        pdw = (phist[-1][2] - phist[0][2]) / sp if sp > 0 else 0.0
        xt, yt, phit, vtm, wtm = predict(xt, yt, phit, vtm, wtm, pdv, pdw, t - tmsg)
        tref = t
    if online:
        if t + 1e-9 >= next_ctl:
            next_ctl += CTL_DT
            hist.append((t, vtm, wtm))
            while len(hist) > 1 and hist[0][0] < t - 0.5:
                hist.pop(0)
            h0 = hist[0]
            span = t - h0[0]
            dv = (vtm - h0[1]) / span if span > 0 else 0.0
            dw = (wtm - h0[2]) / span if span > 0 else 0.0
            cbf.step(vtm, wtm, dv, dw, CTL_DT, advance=True)
            r, vr_ff = cbf.rel(vtm, wtm, cbf.d, cbf.th, *cbf.u)
            w_ff = wtm + (wrap(r - rel_prev) / CTL_DT if rel_prev is not None else 0.0)
            rel_prev = r
        lag = max(0.0, next_ctl - t)          # interpolar dentro del paso de control
        d, th = cbf.d - cbf.u[0] * lag, cbf.th - cbf.u[1] * lag
        rel, vr = cbf.rel(vtm, wtm, d, th, *cbf.u)
        wr = w_ff
    else:
        d, th, rel, vr, wr = plan.robot_ref(i, tref)
    xr = xt + d * math.cos(phit + th)
    yr = yt + d * math.sin(phit + th)
    phir = wrap(phit + rel)
    x, y = gps.getValues()[0:2]
    phi = imu.getRollPitchYaw()[2]
    v, w = tracking_control(x, y, phi, xr, yr, phir, vr, wr)
    l, r = wheel_speeds(v, w)
    lm.setVelocity(l); rm.setVelocity(r)
