"""Generate synthetic eye-tracking recordings for trying out the pipeline.

This is NOT real data. The differences between the groups are assumptions set in
GROUPS below, so scores on it show that the code works, not that it can detect autism.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SCREEN = (1280, 1024)
FACE = (640, 400)  # centre of the face in each made-up image
SAMPLE_MS = 1000 / 30
TRIAL_SECONDS = 30
TRIALS = 3
PEOPLE_PER_FILE = 5

# Assumed group averages. Each person varies around them, so the groups overlap.
GROUPS = {
    "TD": {"face_share": 0.55, "fixation_ms": 330},
    "ASD": {"face_share": 0.40, "fixation_ms": 290},
}
PERSON_SPREAD = {"face_share": 0.12, "fixation_ms": 50}


def make_person(rng, group):
    """Pick one person's viewing habits."""
    means = GROUPS[group]
    return {
        "face_share": np.clip(
            rng.normal(means["face_share"], PERSON_SPREAD["face_share"]), 0.05, 0.95
        ),
        "fixation_ms": max(
            120, rng.normal(means["fixation_ms"], PERSON_SPREAD["fixation_ms"])
        ),
        "blinks_per_second": rng.uniform(0.1, 0.4),
        "noise_px": rng.uniform(4, 12),
    }


def next_target(rng, person):
    if rng.random() < person["face_share"]:
        return rng.normal(FACE, 70)
    return rng.uniform((60, 60), (SCREEN[0] - 60, SCREEN[1] - 60))


def make_trial(rng, person):
    """Alternate fixations with quick jumps, and add blinks."""
    count = int(TRIAL_SECONDS * 1000 / SAMPLE_MS)
    points, states = [], []
    position = next_target(rng, person)
    while len(points) < count:
        duration = rng.gamma(4, person["fixation_ms"] / 4)
        for _ in range(max(2, round(duration / SAMPLE_MS))):
            points.append(position)
            states.append("Fixation")
        target = next_target(rng, person)
        points.append((position + target) / 2)
        states.append("Saccade")
        position = target
        if rng.random() < person["blinks_per_second"] * duration / 1000:
            for _ in range(rng.integers(3, 7)):
                points.append((np.nan, np.nan))
                states.append("Blink")
    points = np.array(points[:count]) + rng.normal(0, person["noise_px"], (count, 2))
    return points, states[:count]


def make_recording(rng, participant, person):
    trials = []
    clock = rng.uniform(1000, 5000)
    for number in range(1, TRIALS + 1):
        points, states = make_trial(rng, person)
        time = clock + np.arange(len(points)) * SAMPLE_MS
        clock = time[-1] + 2000
        columns = {
            "RecordingTime [ms]": time.round(1),
            "Trial": f"Trial{number:03d}",
            "Stimulus": f"image_{number}.jpg",
            "Participant": participant,
            "Category Right": states,
            "Category Left": states,
        }
        for eye in ("Right", "Left"):
            seen = points + rng.normal(0, 3, points.shape)
            for axis, name in enumerate("XY"):
                columns[f"Point of Regard {eye} {name} [px]"] = seen[:, axis].round(1)
        trials.append(pd.DataFrame(columns))
    return pd.concat(trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="synthetic_data")
    parser.add_argument("--people", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)

    people = pd.DataFrame(
        {
            "ParticipantID": range(1, args.people + 1),
            # Same ranges in both groups, and the model never sees them
            "Gender": rng.choice(["M", "F"], args.people),
            "Age": rng.uniform(2.7, 12.9, args.people).round(1),
            "Class": rng.permutation(np.resize(["ASD", "TD"], args.people)),
        }
    )
    recordings = [
        make_recording(rng, row.ParticipantID, make_person(rng, row.Class))
        for row in people.itertuples()
    ]
    for start in range(0, args.people, PEOPLE_PER_FILE):
        path = folder / f"synthetic_{start // PEOPLE_PER_FILE + 1:02d}.csv"
        group = pd.concat(recordings[start : start + PEOPLE_PER_FILE])
        group.to_csv(path, index=False, na_rep="-")
    people.to_csv(folder / "Participants.csv", index=False)
    print(f"Wrote {args.people} synthetic participants to {folder}/")


if __name__ == "__main__":
    main()
