"""Run with: python -m unittest discover tests (from the model folder)."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import FEATURES, WINDOW_STEPS, load_dataset, recording_to_sequence  # noqa: E402
from pipeline import GazeClassifier  # noqa: E402
from predict import predict_file  # noqa: E402
from train import cross_validate  # noqa: E402


def make_recording(rng, participant, hold_ms, seconds=30):
    """Fake 30 Hz export: the eyes hold a point for about hold_ms, then jump."""
    time = np.arange(0, seconds * 1000, 33.3)
    x, y, state = [], [], []
    position, next_jump = rng.uniform(100, 900, 2), 0
    for t in time:
        jumped = t >= next_jump
        if jumped:
            position = rng.uniform(100, 900, 2)
            next_jump = t + rng.exponential(hold_ms) + 100
        blink = rng.random() < 0.03
        x.append("-" if blink else position[0] + rng.normal(0, 5))
        y.append("-" if blink else position[1] + rng.normal(0, 5))
        state.append("Blink" if blink else "Saccade" if jumped else "Fixation")
    return pd.DataFrame(
        {
            "RecordingTime [ms]": time + 5000,
            "Trial": "Trial001",
            "Participant": participant,
            "Point of Regard Right X [px]": x,
            "Point of Regard Right Y [px]": y,
            "Category Right": state,
        }
    )


def make_dataset(folder, hold_by_class, people=30, seed=0):
    rng = np.random.default_rng(seed)
    labels = ["ASD" if i % 2 else "TD" for i in range(people)]
    for i, label in enumerate(labels):
        recording = make_recording(rng, i + 1, hold_by_class[label])
        recording.to_csv(Path(folder) / f"{i + 1}.csv", index=False)
    participants = Path(folder) / "Participants.csv"
    pd.DataFrame({"ParticipantID": range(1, people + 1), "Class": labels}).to_csv(
        participants, index=False
    )
    return load_dataset(folder, participants)


class DataTest(unittest.TestCase):
    def test_sequence_values(self):
        recording = pd.DataFrame(
            {
                "time": [0, 100, 200, 300],
                "right_x": [100.0, 130.0, np.nan, 130.0],
                "right_y": [100.0, 140.0, np.nan, 140.0],
                "right_state": ["Fixation", "Saccade", "Blink", "Fixation"],
            }
        )
        sequence, tracked = recording_to_sequence(recording)
        column = {name: sequence[:, i] for i, name in enumerate(FEATURES)}
        np.testing.assert_allclose(column["x"], [100, 130, 130, 130])
        np.testing.assert_allclose(column["speed"], [0, np.log1p(500), 0, 0], rtol=1e-5)
        np.testing.assert_allclose(column["blink"], [0, 0, 1, 0])
        self.assertEqual(tracked.tolist(), [True, True, False, True])


class PipelineTest(unittest.TestCase):
    def test_learns_a_real_difference_and_survives_saving(self):
        with tempfile.TemporaryDirectory() as folder:
            windows = make_dataset(folder, {"ASD": 200, "TD": 900})
            self.assertEqual(windows.x.shape[1:], (WINDOW_STEPS, len(FEATURES)))
            self.assertGreater(cross_validate(windows)["lstm_xgboost"]["auc"], 0.9)

            model = GazeClassifier().fit(windows)
            model.save(Path(folder) / "model")
            loaded = GazeClassifier.load(Path(folder) / "model")
            np.testing.assert_allclose(
                model.predict_proba(windows.x), loaded.predict_proba(windows.x), rtol=1e-5
            )
            self.assertEqual(list(predict_file(loaded, Path(folder) / "1.csv")), ["1"])

    def test_scores_near_chance_when_there_is_nothing_to_learn(self):
        aucs = []
        for seed in range(4):
            with tempfile.TemporaryDirectory() as folder:
                windows = make_dataset(folder, {"ASD": 500, "TD": 500}, seed=seed)
                aucs.append(cross_validate(windows, seed=seed)["lstm_xgboost"]["auc"])
        print("AUC with no real difference:", np.round(aucs, 2))
        self.assertLess(np.mean(aucs), 0.7)


if __name__ == "__main__":
    unittest.main()
