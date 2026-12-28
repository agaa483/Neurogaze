"""Turn raw eye-tracker exports into fixed-length gaze sequences."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

STEP_MS = 100  # 10 samples per second, the same rate as the web app
WINDOW_STEPS = 100  # 10 seconds, the time the web app shows each image
WINDOW_STRIDE = 50
MAX_GAP_MS = 1000  # a longer pause starts a new recording
MAX_MISSING = 0.5  # drop windows where the eyes were lost more than this

FEATURES = ["x", "y", "speed", "fixation", "saccade", "blink"]

# Column names with case, units and punctuation removed
RAW_COLUMNS = {
    "participant": ["participant", "participantid"],
    "trial": ["trial"],
    "time": ["recordingtime"],
    "right_x": ["pointofregardrightx"],
    "right_y": ["pointofregardrighty"],
    "left_x": ["pointofregardleftx"],
    "left_y": ["pointofregardlefty"],
    "right_state": ["categoryright"],
    "left_state": ["categoryleft"],
}
OPTIONAL = {"trial", "left_x", "left_y", "left_state"}


@dataclass
class Windows:
    """Gaze windows with the label and participant each one came from."""

    x: np.ndarray  # (windows, WINDOW_STEPS, len(FEATURES))
    y: np.ndarray  # 1 = ASD, 0 = typically developing
    participant: np.ndarray

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return Windows(self.x[index], self.y[index], self.participant[index])


def _simplify(name):
    return re.sub(r"[^a-z0-9]", "", re.sub(r"\[.*?\]", "", str(name).lower()))


def _participant_id(values):
    """Make 7, 7.0, "7" and " 7 " compare equal."""
    return values.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def _find_columns(columns, wanted, optional=()):
    simplified = {_simplify(column): column for column in columns}
    found = {}
    for key, names in wanted.items():
        match = next((simplified[name] for name in names if name in simplified), None)
        if match is not None:
            found[key] = match
        elif key not in optional:
            raise ValueError(f"No column for '{key}'. Found: {list(columns)}")
    return found


def load_labels(path):
    """Read the participant table as {participant id: 1 for ASD, 0 for TD}."""
    table = pd.read_csv(path)
    columns = _find_columns(
        table.columns,
        {"participant": ["participantid", "participant", "id"], "label": ["class"]},
    )
    ids = _participant_id(table[columns["participant"]])
    labels = table[columns["label"]].astype(str).str.strip().str.upper()
    labels = labels.map({"ASD": 1, "TD": 0})
    return {i: int(label) for i, label in zip(ids, labels) if pd.notna(label)}


def read_recording_file(path):
    """Read one export, keeping only the columns the model needs."""
    header = pd.read_csv(path, nrows=0).columns
    columns = _find_columns(header, RAW_COLUMNS, OPTIONAL)
    raw = pd.read_csv(path, usecols=list(columns.values()), low_memory=False)
    raw = raw.rename(columns={name: key for key, name in columns.items()})
    raw["participant"] = _participant_id(raw["participant"])
    for key in ("time", "right_x", "right_y", "left_x", "left_y"):
        if key in raw:
            raw[key] = pd.to_numeric(raw[key], errors="coerce")
    return raw.dropna(subset=["time"])


def _gaze_position(recording, axis):
    """Average both eyes. (0, 0) is how the tracker reports a lost eye."""
    eyes = []
    for eye in ("right", "left"):
        if f"{eye}_x" in recording and f"{eye}_y" in recording:
            lost = (recording[f"{eye}_x"] == 0) & (recording[f"{eye}_y"] == 0)
            eyes.append(recording[f"{eye}_{axis}"].mask(lost))
    return pd.concat(eyes, axis=1).mean(axis=1)


def recording_to_sequence(recording):
    """Resample one continuous recording to (steps, features) at 10 Hz.

    Returns the sequence and a mask of the steps where the eyes were tracked.
    """
    recording = recording.sort_values("time")
    states = [c for c in ("right_state", "left_state") if c in recording]
    state = recording[states].astype(str).apply(lambda s: s.str.strip().str.lower())

    samples = pd.DataFrame(
        {
            "x": _gaze_position(recording, "x"),
            "y": _gaze_position(recording, "y"),
            **{
                name: state.eq(name).any(axis=1).astype(float)
                for name in ("fixation", "saccade", "blink")
            },
        }
    )
    start = recording["time"].iloc[0]
    step = ((recording["time"] - start) // STEP_MS).astype(int)
    steps = samples.groupby(step.to_numpy()).mean()
    steps = steps.reindex(range(int(step.max()) + 1))

    tracked = steps["x"].notna() & steps["y"].notna()
    # Hold the last known position through blinks and dropouts
    steps[["x", "y"]] = steps[["x", "y"]].ffill().bfill()
    steps = steps.fillna(0.0)
    distance = np.hypot(steps["x"].diff(), steps["y"].diff()).fillna(0.0)
    steps["speed"] = np.log1p(distance * 1000 / STEP_MS)
    return steps[FEATURES].to_numpy(np.float32), tracked.to_numpy()


def split_windows(sequence, tracked):
    """Cut a sequence into overlapping windows, skipping badly tracked ones."""
    return [
        sequence[start : start + WINDOW_STEPS]
        for start in range(0, len(sequence) - WINDOW_STEPS + 1, WINDOW_STRIDE)
        if tracked[start : start + WINDOW_STEPS].mean() >= 1 - MAX_MISSING
    ]


def participant_windows(raw):
    """Yield (participant id, window) for every usable window in one export."""
    raw = raw.assign(trial=raw["trial"].astype(str) if "trial" in raw else "")
    for (participant, _), trial in raw.groupby(["participant", "trial"], sort=False):
        trial = trial.sort_values("time")
        part = (trial["time"].diff() > MAX_GAP_MS).cumsum()
        for _, recording in trial.groupby(part.to_numpy()):
            for window in split_windows(*recording_to_sequence(recording)):
                yield participant, window


def load_dataset(recordings_dir, participants_path):
    """Load every export in a folder into labelled windows."""
    labels = load_labels(participants_path)
    participants_path = Path(participants_path).resolve()
    paths = [
        path
        for path in sorted(Path(recordings_dir).glob("*.csv"))
        if path.resolve() != participants_path
    ]
    if not paths:
        raise FileNotFoundError(f"No CSV files in {recordings_dir}")

    windows, ids, unlabelled = [], [], set()
    for path in paths:
        for participant, window in participant_windows(read_recording_file(path)):
            if participant in labels:
                windows.append(window)
                ids.append(participant)
            else:
                unlabelled.add(participant)
    if unlabelled:
        print(f"Skipped participants with no label: {sorted(unlabelled)}")
    if not windows:
        raise ValueError("No usable gaze windows. Check the IDs and column names.")
    return Windows(
        np.stack(windows), np.array([labels[i] for i in ids]), np.array(ids)
    )
