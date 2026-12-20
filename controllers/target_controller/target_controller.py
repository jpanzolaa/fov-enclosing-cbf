"""Objetivo (Pioneer 3-DX) que recorre la elipse del artículo.
Sigue su trayectoria de referencia con GPS + InertialUnit y difunde su pose
(como si fuera la medida relativa que obtendrían los robots) por el Emitter."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from controller import Robot  # noqa: E402
from common_plan import Plan, strategy_from_args, tracking_control, wheel_speeds  # noqa: E402

robot = Robot()
ts = int(robot.getBasicTimeStep())
plan = Plan(strategy_from_args())

gps = robot.getDevice("gps"); gps.enable(ts)
imu = robot.getDevice("imu"); imu.enable(ts)
em = robot.getDevice("emitter")
lm = robot.getDevice("left wheel"); rm = robot.getDevice("right wheel")
for m in (lm, rm):
    m.setPosition(float("inf")); m.setVelocity(0.0)

while robot.step(ts) != -1:
    t = robot.getTime()
    x, y = gps.getValues()[0:2]
    phi = imu.getRollPitchYaw()[2]
    xr, yr, phir, vt, wt = plan.target_ref(t)
    v, w = tracking_control(x, y, phi, xr, yr, phir, vt, wt)
    l, r = wheel_speeds(v, w)
    lm.setVelocity(l); rm.setVelocity(r)
    em.send(json.dumps([t, x, y, phi, vt, wt]).encode())
