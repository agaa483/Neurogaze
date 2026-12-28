"""Cross-validate the gaze classifier, then train and save a final model."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from data import load_dataset
from pipeline import GazeClassifier, by_participant


def score(labels, probabilities):
    predicted = probabilities >= 0.5
    return {
        "auc": roc_auc_score(labels, probabilities),
        "accuracy": accuracy_score(labels, predicted),
        "balanced_accuracy": balanced_accuracy_score(labels, predicted),
        "sensitivity": recall_score(labels, predicted),
        "specificity": recall_score(labels, predicted, pos_label=0),
    }


def cross_validate(windows, folds=5, seed=42, **model_options):
    """Score every participant with a model that never saw them."""
    hybrid = np.zeros(len(windows))
    lstm = np.zeros(len(windows))
    splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    splits = splitter.split(windows.x, windows.y, windows.participant)
    for fold, (train, test) in enumerate(splits, start=1):
        model = GazeClassifier(seed=seed, **model_options).fit(windows[train])
        hybrid[test] = model.predict_proba(windows.x[test])
        lstm[test] = model.predict_proba_lstm(windows.x[test])
        print(f"Fold {fold}/{folds} done")

    _, labels, hybrid_scores = by_participant(windows, hybrid)
    _, _, lstm_scores = by_participant(windows, lstm)
    return {
        "participants": len(labels),
        "windows": len(windows),
        "always_guess_larger_group": max(labels.mean(), 1 - labels.mean()),
        "lstm_xgboost": score(labels, hybrid_scores),
        "lstm_only": score(labels, lstm_scores),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", required=True, help="folder of raw CSV exports")
    parser.add_argument("--participants", required=True, help="CSV with IDs and classes")
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    windows = load_dataset(args.recordings, args.participants)
    results = cross_validate(windows, folds=args.folds)
    print(json.dumps(results, indent=2))

    GazeClassifier().fit(windows).save(args.output)
    (Path(args.output) / "results.json").write_text(json.dumps(results, indent=2))
    print(f"Saved the final model to {args.output}/")


if __name__ == "__main__":
    main()
