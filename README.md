# FOV-constrained enclosing of a moving target with a predictive CBF filter

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25445785.svg)](https://doi.org/10.5281/zenodo.25445785)

Code and data for the study *"Keeping a maneuvering target in view: a predictive
control-barrier-function filter for enclosing formations of fixed-camera
unicycle robots"* (manuscript under review).

A team of differential-drive robots, each carrying a camera rigidly mounted on
its chassis (horizontal half-angle β), encloses and follows a moving target.
Each robot adapts its own formation radius `d_i` and angular position `θ_i`
online with a predictive discrete-time control-barrier-function (CBF) filter
(strategy **E**), so that the target stays inside every camera's field of view.

The repository contains:

* the proposed filter (`controllers/cbf_formation.py`, pure Python; a
  vectorized NumPy version is in `planner/mc_core.py`);
* baselines: rigid encirclement, a myopic CBF filter, and our implementation
  of the four offline adaptive planners (A–D) described by López-Nicolás,
  Aranda and Mezouar, IEEE T-RO 36(1), 2020, doi:10.1109/TRO.2019.2943059
  (implemented from the paper's description; this is not the authors' code);
* a closed-loop kinematic simulator and the Monte Carlo study (studies S1–S5);
* Webots worlds and controllers (Pioneer 3-DX) for physics-based runs,
  including a delay predictor for latency compensation;
* result tables (`results/*.csv`);
* the supplementary video (`media/supplementary_video.mp4`) and the scripts
  that produce it.

## Layout

| Folder | Content |
|---|---|
| `controllers/` | Webots controllers: `target_controller`, `follower_controller` (strategies A–E, `delay=`, `pred=` arguments), `logger_supervisor` (ground-truth bearing logger), shared `common_plan.py` and `cbf_formation.py` |
| `planner/` | `formation_planner.py` (offline plans A–D), `experiments.py` (kinematic experiments on the elliptic path), `generate_worlds.py`, `mc_core.py` + `mc_study.py` + `mc_s4b.py` (Monte Carlo), `feasibility_check.py`, `ras_figures.py` / `paper_figures.py` (figures), `collect_results.py` |
| `plans/` | Precomputed references `plan_*.json` read by the Webots controllers |
| `worlds/` | Webots worlds: `formation_*.wbt` (base scenario), `exp_delay_*` (delayed estimate), `exp_delayP_*` (delayed estimate + predictor), `exp_size_*` (target of radius 0.4 m), `exp_mixed_*` |
| `results/` | Monte Carlo results `mc_S*.csv` (one row per run) and kinematic experiment tables |

## Requirements

* Python ≥ 3.10 with `pip install -r requirements.txt`
  (the Webots controllers themselves use only the standard library).
* Webots R2025a or later (tested with R2027a) for the physics-based runs.

## Usage

```bash
# offline plans A-D and the online plan E on the elliptic path
python planner/formation_planner.py
python planner/experiments.py planE
python planner/generate_worlds.py

# Monte Carlo study (about 1 h on 4 cores)
python planner/mc_study.py S5 S1 S2 S3 S4 --n 100 --n2 50 --jobs 4
python planner/mc_s4b.py
python planner/feasibility_check.py

# figures and LaTeX tables (written to paper/figures and paper/tables)
python planner/ras_figures.py
```

Webots batch runs on Windows (finds `webots.exe`, runs in fast mode and
collects `results/webots_resumen.csv`):

```powershell
powershell -ExecutionPolicy Bypass -File run_experiments.ps1 -Pattern "formation_*"
powershell -ExecutionPolicy Bypass -File run_experiments.ps1 -Pattern "exp_delayP_*"
```

Or open any world in `worlds/` in Webots and press play; logs go to `logs/`.

Some comments and file names are in Spanish.

## Supplementary video

[`media/supplementary_video.mp4`](media/supplementary_video.mp4) (3 min 38 s,
1080p) shows Webots runs of the rigid encirclement, offline planner A, the
proposed filter E, and E with a 5 s delay in the target estimate: the 3-D view,
the five on-board camera images, a top view with the camera FOVs, the bearings
and distances of all robots, and running visibility metrics.

To rebuild it: `record_video.ps1` (Windows, Webots) saves the 3-D view and the
camera images every 0.2 s (environment variable `FORMATION_VIDEO`);
`planner/make_video.py` and `planner/make_cards.py` (Python, matplotlib,
ffmpeg) compose the clips.

## Citation

Please cite the archived release: doi:[10.5281/zenodo.25445785](https://doi.org/10.5281/zenodo.25445785) (see `CITATION.cff`).

## License

MIT, see `LICENSE`.
