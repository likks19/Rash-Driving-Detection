import numpy as np
import pandas as pd
from pathlib import Path

from src.data_loader import load_trip, parse_trip_name

WIN, STEP, DT = 40, 20, 0.1          # 4 s windows, 2 s step, at 10 Hz


def window_features(w: pd.DataFrame) -> dict:
    ax, ay, az = w["ax"].values, w["ay"].values, w["az"].values
    yaw, spd = w["yaw_rate"].values, w["speed"].values
    mag = np.sqrt(ax**2 + ay**2 + az**2)
    jerk = np.gradient(ax, DT)
    return {
        "speed_mean": spd.mean(), "speed_max": spd.max(), "speed_std": spd.std(),
        "ax_min": ax.min(), "ax_max": ax.max(), "ax_std": ax.std(),
        "ay_absmax": np.abs(ay).max(), "ay_std": ay.std(),
        "az_std": az.std(),
        "jerk_absmax": np.abs(jerk).max(),
        "yaw_absmax": np.abs(yaw).max(), "yaw_std": yaw.std(),
        "mag_mean": mag.mean(), "mag_std": mag.std(), "mag_max": mag.max(),
        "turn_aggr": (spd * np.abs(yaw)).max(),   # speed x yaw rate
    }


def trip_to_windows(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for start in range(0, len(df) - WIN + 1, STEP):
        w = df.iloc[start:start + WIN]
        if w["speed"].mean() < 1.0:               # skip stationary windows
            continue
        rows.append(window_features(w))
    out = pd.DataFrame(rows)
    for col in ["trip_id", "driver", "road", "label"]:
        out[col] = df[col].iloc[0]
    return out


def build_dataset(root) -> pd.DataFrame:
    root = Path(root)
    frames = []
    for trip_dir in sorted(root.glob("D[1-6]/*")):
        if not trip_dir.is_dir():
            continue
        info = parse_trip_name(trip_dir)
        if info["label"] == "DROWSY":             # not "rash", so we leave it out
            continue
        frames.append(trip_to_windows(load_trip(trip_dir)))
    data = pd.concat(frames, ignore_index=True)
    data["y"] = (data["label"] == "AGGRESSIVE").astype(int)   # 1 = rash, 0 = safe
    return data