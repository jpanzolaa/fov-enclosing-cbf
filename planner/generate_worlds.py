#!/usr/bin/env python3
"""Genera ../worlds/formation_<estrategia>.wbt a partir de ../plans/plan_*.json
(poses iniciales = referencias en t = 0). Solo biblioteca estándar."""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
V = "R2025a"
PROTO = "https://raw.githubusercontent.com/cyberbotics/webots/" + V + "/projects"

HEADER = f"""#VRML_SIM {V} utf8

EXTERNPROTO "{PROTO}/objects/backgrounds/protos/TexturedBackground.proto"
EXTERNPROTO "{PROTO}/objects/backgrounds/protos/TexturedBackgroundLight.proto"
EXTERNPROTO "{PROTO}/objects/floors/protos/RectangleArena.proto"
EXTERNPROTO "{PROTO}/robots/adept/pioneer3/protos/Pioneer3dx.proto"

WorldInfo {{
  info [ "Replica de Lopez-Nicolas, Aranda, Mezouar, IEEE T-RO 2020"
         "Estrategia: {{S}}" ]
  title "Formacion adaptativa - estrategia {{S}}"
  basicTimeStep 16
}}
Viewpoint {{
  orientation -0.3722 0.3722 0.8502 1.7324
  position 0 -48 52
}}
TexturedBackground {{ }}
TexturedBackgroundLight {{ }}
RectangleArena {{
  floorSize 80 60
  floorTileSize 2 2
  floorAppearance PBRAppearance {{
    baseColor 0.82 0.85 0.88
    roughness 1
    metalness 0
  }}
  wallHeight 0.3
}}
Robot {{
  name "logger"
  controller "logger_supervisor"
  controllerArgs [ "strategy={{S}}" {{LOGARGS}} ]
  supervisor TRUE
}}
"""

SENSORS = """      GPS {{ name "gps" translation 0 0 0.3 }}
      InertialUnit {{ name "imu" translation 0 0 0.3 }}
"""


def target_node(s, x, y, phi, radius=0.25):
    return f"""DEF TARGET Pioneer3dx {{
  translation {x:.4f} {y:.4f} 0.0975
  rotation 0 0 1 {phi:.6f}
  name "target"
  controller "target_controller"
  controllerArgs [ "strategy={s}" ]
  extensionSlot [
{SENSORS.format()}      Emitter {{ name "emitter" channel 1 range -1 }}
      Pose {{
        translation 0 0 0.95
        children [ Shape {{
          appearance PBRAppearance {{ baseColor 0.9 0.1 0.1 roughness 1 metalness 0 }}
          geometry Cylinder {{ height 1.6 radius {radius} }}
        }} ]
      }}
  ]
}}
"""


COLORS = ["0.12 0.47 0.71", "1 0.5 0.05", "0.17 0.63 0.17", "0.84 0.15 0.16",
          "0.58 0.4 0.74", "0.55 0.34 0.29", "0.89 0.47 0.76", "0.5 0.5 0.5"]


def follower_node(s, i, x, y, phi, mount, beta, delay=0.0, pred=0):
    return f"""DEF F{i + 1} Pioneer3dx {{
  translation {x:.4f} {y:.4f} 0.0975
  rotation 0 0 1 {phi:.6f}
  name "robot{i + 1}"
  controller "follower_controller"
  controllerArgs [ "strategy={s}" "index={i}" "delay={delay}" "pred={pred}" ]
  extensionSlot [
{SENSORS.format()}      Receiver {{ name "receiver" channel 1 }}
      Camera {{
        name "camera"
        translation 0 0 0.35
        rotation 0 0 1 {mount:.6f}
        fieldOfView {2 * beta:.6f}
        width 320
        height 240
        children [ Shape {{
          appearance PBRAppearance {{ baseColor {COLORS[i % 8]} roughness 1 metalness 0 }}
          geometry Box {{ size 0.12 0.08 0.08 }}
        }} ]
      }}
      Pose {{
        translation 0 0 0.5
        children [ Shape {{
          appearance PBRAppearance {{ baseColor {COLORS[i % 8]} roughness 1 metalness 0 }}
          geometry Cylinder {{ height 0.2 radius 0.12 }}
        }} ]
      }}
  ]
}}
"""


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def make_world(s, fname, tag=None, delay=0.0, radius=0.25, skip=2.0, pred=0):
    with open(os.path.join(ROOT, "plans", f"plan_{s}.json")) as f:
        p = json.load(f)
    tg = p["target"]
    xt, yt, pt = tg["x"][0], tg["y"][0], tg["phi"][0]
    beta = math.radians(p["params"]["beta_deg"])
    logargs = f'"tag={tag or s}" "skip={skip}"'
    out = HEADER.replace("{S}", s).replace("{LOGARGS}", logargs)
    if tag:
        out = out.replace(f'"Estrategia: {s}"', f'"Estrategia: {s}, experimento {tag}"')
    out += target_node(s, xt, yt, wrap(pt), radius)
    for i, th0 in enumerate(p["theta0"]):
        d = p["d"][i][0] if isinstance(p["d"][0], list) else p["d"][0]
        th = p["theta"][i][0]
        rel = th - th0 - p["beta_planned"][i][0]
        x = xt + d * math.cos(pt + th)
        y = yt + d * math.sin(pt + th)
        out += follower_node(s, i, x, y, wrap(pt + rel),
                             wrap(th0 + math.pi), beta, delay, pred)
    path = os.path.join(ROOT, "worlds", fname)
    with open(path, "w") as f:
        f.write(out)
    print("->", path)


def main():
    os.makedirs(os.path.join(ROOT, "worlds"), exist_ok=True)
    for s in ("none", "A", "B", "C", "D", "E", "E1"):
        if os.path.exists(os.path.join(ROOT, "plans", f"plan_{s}.json")):
            make_world(s, f"formation_{s}.wbt")
    # --- experimentos adicionales (Sec. IV-E, IV-F y ec. 43) ---
    for s in ("A", "B", "C", "D", "E"):
        if not os.path.exists(os.path.join(ROOT, "plans", f"plan_{s}.json")):
            continue
        for tau in (2, 5, 10):                       # Fig. 10: retardos
            make_world(s, f"exp_delay_{s}_tau{tau}.wbt", f"delay_{s}_tau{tau}",
                       delay=float(tau), skip=tau + 5.0)
            # con predictor del retardo (compensación, artículo RAS)
            make_world(s, f"exp_delayP_{s}_tau{tau}.wbt", f"delayP_{s}_tau{tau}",
                       delay=float(tau), skip=tau + 5.0, pred=1)
        rp = os.path.join(ROOT, "plans", f"plan_{s}_R.json")
        if os.path.exists(rp):                       # Sec. IV-F: objetivo R
            with open(rp) as f:
                R = json.load(f)["extra"]["target_radius"]
            make_world(f"{s}_R", f"exp_size_{s}.wbt", f"size_{s}", radius=R)
    for m in ("M000", "M050", "M100"):               # ec. 43: mixta
        if os.path.exists(os.path.join(ROOT, "plans", f"plan_{m}.json")):
            make_world(m, f"exp_mixed_{m}.wbt", f"mixed_{m}")


if __name__ == "__main__":
    main()
