"""OpenMHC first-pass aggregate QA. Run only in a DUA-approved environment.
No participant-level output, data download, or artifact upload.
This script uses the documented benchmark iterator, not the unfiltered source.
"""
import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path
import numpy as np
import openmhc

CHANNELS = (
    "iphone_steps", "iphone_distance", "iphone_flights", "watch_steps",
    "watch_distance", "watch_hr", "watch_energy", "sleep_asleep",
    "sleep_inbed", "workout_walking", "workout_cycling", "workout_running",
    "workout_other", "workout_mixed_cardio", "workout_strength",
    "workout_elliptical", "workout_hiit", "workout_functional", "workout_yoga",
)

def audit(version, split):
    metadata = openmhc.load_sample_metadata(split, version=version)
    keys = Counter((str(r["user_id"]), date.fromisoformat(str(r["date"])[:10])) for r in metadata)
    counts = Counter()
    observed = np.zeros(19, dtype=np.int64)
    invalid = np.zeros(19, dtype=np.int64)
    positive = np.zeros(19, dtype=np.int64)
    days_with_observation = np.zeros(19, dtype=np.int64)
    workout_hr_minutes = np.zeros(10, dtype=np.int64)
    workout_hr_days = np.zeros(10, dtype=np.int64)
    for data, mask in openmhc.iter_split_data(split, version=version):
        x = np.asarray(data)
        m = np.asarray(mask)
        if x.ndim != 3 or x.shape[1:] != (19, 1440) or m.shape != x.shape:
            raise ValueError("Unexpected shape; inspect release schema before continuing.")
        if not np.isin(m, [0, 1]).all():
            raise ValueError("Unexpected observation mask encoding.")
        obs = m == 1
        valid = obs & np.isfinite(x)
        # Conservative validity flags, not a claim of clinical plausibility.
        valid[:, :7] &= x[:, :7] >= 0
        valid[:, 5] &= x[:, 5] > 0
        valid[:, 7:] &= np.isin(x[:, 7:], [0, 1])
        observed += obs.sum(axis=(0, 2))
        invalid += (obs & ~valid).sum(axis=(0, 2))
        positive += (valid & (x > 0)).sum(axis=(0, 2))
        days_with_observation += valid.any(axis=2).sum(axis=0)
        workout = valid[:, 9:] & (x[:, 9:] == 1)
        hr_workout = workout & valid[:, 5:6]
        workout_hr_minutes += hr_workout.sum(axis=(0, 2))
        workout_hr_days += hr_workout.any(axis=2).sum(axis=0)
        counts["tensor_days"] += len(x)
        counts["days_any_workout"] += int(workout.any(axis=(1, 2)).sum())
        counts["days_sleep_and_workout"] += int(((valid[:, 7] & (x[:, 7] == 1)).any(axis=1) & workout.any(axis=(1, 2))).sum())
        counts["overlapping_workout_minutes"] += int((workout.sum(axis=1) > 1).sum())
    n = counts["tensor_days"]
    if n != len(metadata):
        raise ValueError("Metadata and tensor counts disagree; stop before joining.")
    return {
        "version": version,
        "split": split,
        "scope": "post-QA benchmark iterator, not entire enrolled cohort",
        "users": len({k[0] for k in keys}),
        "duplicate_user_days": sum(v - 1 for v in keys.values()),
        "counts": dict(counts),
        "channels": [{
            "channel": c, "observed_minutes": int(observed[i]),
            "missing_fraction": float(1 - observed[i] / (1440*n)) if n else None,
            "invalid_observed_minutes": int(invalid[i]),
            "positive_valid_minutes": int(positive[i]),
            "days_with_valid_observation": int(days_with_observation[i]),
        } for i,c in enumerate(CHANNELS)],
        "workout_hr_overlap": [{
            "channel": c, "minutes": int(workout_hr_minutes[i]),
            "days": int(workout_hr_days[i]),
        } for i,c in enumerate(CHANNELS[9:])],
    }

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", choices=["xs", "full"], default="xs")
    p.add_argument("--split", choices=["train", "val", "test"], default="train")
    p.add_argument("--output", type=Path, required=True,
                   help="Path inside approved private storage, outside the git repository")
    a = p.parse_args()
    if tuple(openmhc.SENSOR_CHANNELS) != CHANNELS:
        raise ValueError("Channel schema differs from expected; inspect official schema.")
    result = audit(a.version, a.split)
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
