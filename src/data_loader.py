import re
from pathlib import Path

import numpy as np
import pandas as pd

ACC_COLS = ["t", "active", "ax", "ay", "az", "ax_kf", "ay_kf", "az_kf", "roll", "pitch", "yaw"]
GPS_COLS = ["t", "speed_kmh", "lat", "lon", "alt", "v_acc", "h_acc", "course", "d_course", "u1", "u2", "u3"]
G = 9.81
TRIP_PATTERN = re.compile(r"-(D\d)-(NORMAL|AGGRESSIVE|DROWSY)\d*-(MOTORWAY|SECONDARY)$")


def parse_trip_name(trip_dir: Path) -> dict:
    """Pull driver, behaviour label and road type out of the folder name."""
    m = TRIP_PATTERN.search(trip_dir.name)
    if m is None:
        raise ValueError(f"Unexpected trip folder name: {trip_dir.name}")
    driver, label, road = m.groups()
    return {"trip_id": trip_dir.name, "driver": driver, "label": label, "road": road}


def load_trip(trip_dir) -> pd.DataFrame:
    """Return one trip as a table on a regular 10 Hz grid, in SI units."""
    trip_dir = Path(trip_dir)
    acc = pd.read_csv(trip_dir / "RAW_ACCELEROMETERS.txt", sep=r"\s+", header=None, names=ACC_COLS)
    gps = pd.read_csv(trip_dir / "RAW_GPS.txt", sep=r"\s+", header=None, names=GPS_COLS)

    t0 = max(acc["t"].min(), gps["t"].min())
    t1 = min(acc["t"].max(), gps["t"].max())
    t = np.arange(t0, t1, 0.1)

    out = pd.DataFrame({"t": t})
    for col in ["ax_kf", "ay_kf", "az_kf"]:
        out[col.replace("_kf", "")] = np.interp(t, acc["t"], acc[col]) * G

    yaw = np.unwrap(np.deg2rad(np.interp(t, acc["t"], acc["yaw"])))
    out["yaw_rate"] = np.rad2deg(np.gradient(yaw, t))

    out["speed"] = np.interp(t, gps["t"], gps["speed_kmh"]) / 3.6
    out["lat"] = np.interp(t, gps["t"], gps["lat"])
    out["lon"] = np.interp(t, gps["t"], gps["lon"])

    for key, value in parse_trip_name(trip_dir).items():
        out[key] = value
    return out