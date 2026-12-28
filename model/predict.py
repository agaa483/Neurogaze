"""Score each participant in a raw recording with a trained model."""

import argparse
from collections import defaultdict

import numpy as np

from data import participant_windows, read_recording_file
from pipeline import GazeClassifier


def predict_file(model, path):
    """Return {participant id: probability of ASD}."""
    windows = defaultdict(list)
    for participant, window in participant_windows(read_recording_file(path)):
        windows[participant].append(window)
    return {
        participant: float(model.predict_proba(np.stack(group)).mean())
        for participant, group in windows.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", help="raw CSV export")
    parser.add_argument("--model", default="artifacts")
    args = parser.parse_args()

    results = predict_file(GazeClassifier.load(args.model), args.recording)
    if not results:
        print("Not enough tracked gaze data for a prediction.")
    for participant, probability in results.items():
        print(f"Participant {participant}: {probability:.1%} ASD")


if __name__ == "__main__":
    main()
