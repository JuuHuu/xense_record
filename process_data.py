from pathlib import Path
import cv2
import numpy as np
import sys

from xensesdk import Sensor

# ----------------- Paths -----------------
SCRIPT_DIR = Path(__file__).resolve().parent
SAVE_DIR = SCRIPT_DIR / "saved_data"         # root of captured data
SAVE_DIR.mkdir(parents=True, exist_ok=True)

PROCESSED_DIR = SAVE_DIR / "processed"       # root of processed outputs
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# -------------- Config -------------------
SENSOR_ID = "OG000261"  # used to guess runtime dir name if needed
# -----------------------------------------

def _natural_frame_key(p: Path):
    """
    Sort frames by the numeric suffix in 'OG000261_000.png'.
    Falls back to name if parsing fails.
    """
    stem = p.stem
    try:
        n = int(stem.split("_")[-1])
    except Exception:
        n = stem
    return n

def _find_runtime_dir(run_dir: Path):
    """
    Look for a per-session runtime directory exported by exportRuntimeConfig(run_dir).
    Typical name: 'runtime_<sensor_id>'.
    """
    candidates = [d for d in run_dir.iterdir() if d.is_dir() and d.name.startswith("runtime_")]
    if not candidates:
        # Try the canonical name if present
        cand = run_dir / f"runtime_{SENSOR_ID}"
        return cand if cand.exists() else None
    if len(candidates) == 1:
        return candidates[0]
    # If multiple, prefer the one matching sensor id
    for d in candidates:
        if d.name == f"runtime_{SENSOR_ID}":
            return d
    # Else pick the first deterministically
    return sorted(candidates)[0]

def _process_run(run_dir: Path):
    runtime_dir = _find_runtime_dir(run_dir)
    if runtime_dir is None:
        print(f"[WARN] No runtime_* directory found in {run_dir}. Skipping this run.")
        return

    pngs = sorted(run_dir.glob("*.png"), key=_natural_frame_key)
    if not pngs:
        print(f"[WARN] No PNG frames found in {run_dir}. Skipping.")
        return

    out_dir = PROCESSED_DIR / run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Processing {run_dir.name}: {len(pngs)} frames")
    sensor_solver = Sensor.createSolver(runtime_dir)

    try:
        for p in pngs:
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is None:
                print(f"  [WARN] Failed to read {p.name}; skipping.")
                continue

            # Ask SDK to compute from rectified image
            depth, force, diff = sensor_solver.selectSensorInfo(
                Sensor.OutputType.Depth,
                Sensor.OutputType.Force,
                Sensor.OutputType.Difference,
                rectify_image=img
            )

            # Depth → 8-bit visualization
            depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
            depth_vis = np.uint8(depth_norm)

            # Save depth preview
            out_depth = out_dir / f"{p.stem}_depth.png"
            if not cv2.imwrite(str(out_depth), depth_vis):
                print(f"  [WARN] Failed to write {out_depth.name}")

            # (Optional) Save raw arrays for later analysis
            # np.save(out_dir / f"{p.stem}_depth.npy", depth)
            # np.save(out_dir / f"{p.stem}_force.npy", force)
            # np.save(out_dir / f"{p.stem}_diff.npy", diff)

        print(f"[OK] Finished {run_dir.name} -> {out_dir}")
    finally:
        sensor_solver.release()

def replay_data():
    """
    Process all sessions under saved_data/ (folders named 'run_*').
    """
    run_dirs = [d for d in SAVE_DIR.iterdir() if d.is_dir() and d.name.startswith("run_")]
    if not run_dirs:
        # Backward compat: process flat PNGs in SAVE_DIR using a single runtime in SAVE_DIR
        print("[INFO] No run_* subfolders found. Falling back to flat layout in saved_data/.")
        fallback_runtime = _find_runtime_dir(SAVE_DIR)
        if fallback_runtime is None:
            print("[ERROR] No runtime_* directory found in saved_data/. Nothing to do.")
            return
        # Create a synthetic run directory view
        synthetic_run = SAVE_DIR
        _process_run(synthetic_run)
        return

    # Sort runs numerically (run_001, run_002, …)
    run_dirs = sorted(run_dirs, key=lambda d: int(d.name.split("_")[-1]) if d.name.split("_")[-1].isdigit() else d.name)
    for run_dir in run_dirs:
        _process_run(run_dir)

if __name__ == "__main__":
    replay_data()
    print("Data replayed successfully.")
