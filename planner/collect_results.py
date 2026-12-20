#!/usr/bin/env python3
"""Reúne logs/summary_*.json de Webots en results/webots_resumen.csv (stdlib).
Añade el giro máximo de los robots, calculado de logs/log_<exp>.csv."""
import csv, glob, json, math, os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def max_turn(tag, skip=2.0):
    p = os.path.join(ROOT, "logs", f"log_{tag}.csv")
    if not os.path.exists(p):
        return float("nan")
    with open(p) as f:
        rows = list(csv.DictReader(f))
    n = sum(1 for k in rows[0] if k.startswith("phi") and k != "phit")
    best = 0.0
    for i in range(1, n + 1):
        prev = None
        for r in rows:
            t, ph = float(r["t"]), float(r[f"phi{i}"])
            if prev and t > skip and t - prev[0] > 0:
                d = (ph - prev[1] + 180.0) % 360.0 - 180.0
                best = max(best, abs(d) / (t - prev[0]))
            prev = (t, ph)
    return best


rows = []
for p in sorted(glob.glob(os.path.join(ROOT, "logs", "summary_*.json"))):
    s = json.load(open(p))
    rows.append([s["tag"], s["plan"], round(max(s["max_abs_beta"]), 2),
                 round(min(s["pct_fov"]), 1), round(min(s["pct_full_target"]), 1),
                 round(s["dmin_target"], 2), round(s["dmin_robots"], 2),
                 round(max_turn(s["tag"]), 1)])
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
out = os.path.join(ROOT, "results", "webots_resumen.csv")
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["experimento", "plan", "max_abs_beta_deg", "min_pct_tiempo_en_FOV",
                "min_pct_objetivo_completo", "dist_min_objetivo_m", "dist_min_robots_m",
                "max_giro_robot_deg_s"])
    w.writerows(rows)
for r in rows:
    print(*r, sep="\t")
print("->", out)
