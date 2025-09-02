from pathlib import Path
import time
import sys
import cv2
import numpy as np

from xensesdk import Sensor

# -------- Config --------
SENSOR_ID = 'OG000261'
FPS = 30
DURATION_SEC = 3    # per session
ROOT_DIRNAME = "saved_data"
# ------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
SAVE_DIR = SCRIPT_DIR / ROOT_DIRNAME
SAVE_DIR.mkdir(parents=True, exist_ok=True)

def ensure_image_u8(img):
    """Best-effort conversion to uint8 BGR image for cv2.imwrite."""
    if img is None:
        raise ValueError("Sensor returned None frame.")
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        # Normalize/clip if needed; here we just clip to 0..255 and cast
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    # If grayscale, keep as 2D; if >3 channels, try to take first 3
    if arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[:, :, :3]
    return arr

def capture_session(sensor: Sensor, session_dir: Path, fps: int, duration: int):
    session_dir.mkdir(parents=True, exist_ok=True)
    frame_interval = 1.0 / fps
    total_frames = int(fps * duration)

    print(f"[{session_dir.name}] Capturing {duration}s @ {fps} FPS ({total_frames} frames)…")
    for i in range(total_frames):
        start_time = time.time()

        # Acquire one rectified frame from sensor
        rec = sensor.selectSensorInfo(Sensor.OutputType.Rectify)
        rec = ensure_image_u8(rec)

        filename = session_dir / f"{SENSOR_ID}_{i:03d}.png"
        ok = cv2.imwrite(str(filename), rec)
        if not ok:
            raise RuntimeError(f"cv2.imwrite failed on {filename}")
        if i % max(1, total_frames // 10) == 0:
            print(f"  -> saved {filename.name}")

        # Maintain target FPS
        elapsed = time.time() - start_time
        sleep_time = frame_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    # Export runtime config alongside frames
    try:
        sensor.exportRuntimeConfig(session_dir)
        print(f"[{session_dir.name}] Config exported.")
    except Exception as e:
        print(f"[{session_dir.name}] Warning: exportRuntimeConfig failed: {e}")

    print(f"[{session_dir.name}] Done.\n")

def make_session_dir(base_dir: Path, idx: int) -> Path:
    return base_dir / f"run_{idx:03d}"

def main():
    print("Initializing sensor…")
    sensor = Sensor.create(SENSOR_ID)
    print(f"Sensor {SENSOR_ID} ready.")
    session_idx = 1

    try:
        print("\nControls:")
        print("  • Press Enter to start a new capture session")
        print("  • Type 'q' then Enter to quit\n")

        while True:
            user_in = input(f"Ready for session run_{session_idx:03d}. Press Enter to start (or 'q' + Enter to quit): ").strip().lower()
            if user_in == 'q':
                print("Quitting.")
                break

            session_dir = make_session_dir(SAVE_DIR, session_idx)
            try:
                capture_session(sensor, session_dir, FPS, DURATION_SEC)
            except Exception as e:
                print(f"[{session_dir.name}] ERROR: {e}")
                # Optional: remove incomplete folder, comment out if you want to keep partial data
                # import shutil; shutil.rmtree(session_dir, ignore_errors=True)
            session_idx += 1

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        try:
            sensor.release()
        except Exception:
            pass

if __name__ == '__main__':
    main()
