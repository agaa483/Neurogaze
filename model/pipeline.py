"""Two-stage classifier: an LSTM encodes gaze over time, XGBoost classifies it."""

import copy
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from xgboost import XGBClassifier

from data import FEATURES


class GazeEncoder(nn.Module):
    """LSTM that compresses a gaze window into one feature vector."""

    def __init__(self, hidden=32, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(len(FEATURES), hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        # Only used to train the LSTM; XGBoost replaces it afterwards
        self.head = nn.Linear(hidden * 2, 1)

    def encode(self, x):
        states, _ = self.lstm(x)
        return torch.cat([states.mean(dim=1), states[:, -1]], dim=1)

    def forward(self, x):
        return self.head(self.dropout(self.encode(x))).squeeze(1)


def balanced_weights(windows):
    """Give each class, and each participant within a class, equal influence."""
    weights = np.zeros(len(windows), dtype=np.float32)
    for label in np.unique(windows.y):
        people = np.unique(windows.participant[windows.y == label])
        for person in people:
            mine = windows.participant == person
            weights[mine] = 1 / (len(people) * mine.sum())
    return weights / weights.mean()


def by_participant(windows, scores):
    """Average window scores into one score per participant."""
    people = np.unique(windows.participant)
    labels = [windows.y[windows.participant == p][0] for p in people]
    means = [scores[windows.participant == p].mean() for p in people]
    return people, np.array(labels), np.array(means)


class GazeClassifier:
    def __init__(self, epochs=40, patience=6, batch_size=64, seed=42):
        self.epochs = epochs
        self.patience = patience
        self.batch_size = batch_size
        self.seed = seed

    def fit(self, windows):
        """Train the LSTM on most participants and XGBoost on the rest.

        The LSTM's features look better than they are on people it was trained on,
        so XGBoost has to learn from people the LSTM has not seen.
        """
        torch.manual_seed(self.seed)
        splitter = StratifiedGroupKFold(3, shuffle=True, random_state=self.seed)
        encoder_rows, booster_rows = next(
            splitter.split(windows.x, windows.y, windows.participant)
        )
        encoder_set, booster_set = windows[encoder_rows], windows[booster_rows]
        for part in (encoder_set, booster_set):
            if len(np.unique(part.y)) < 2:
                raise ValueError("Too few participants: need several in each class.")

        self.mean = encoder_set.x.mean(axis=(0, 1))
        self.std = encoder_set.x.std(axis=(0, 1)) + 1e-6
        self._fit_encoder(encoder_set, booster_set)

        self.booster = XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=5,
            random_state=self.seed,
            n_jobs=1,
        )
        self.booster.fit(
            self.embed(booster_set.x),
            booster_set.y,
            sample_weight=balanced_weights(booster_set),
        )
        return self

    def _tensor(self, x):
        return torch.from_numpy(((x - self.mean) / self.std).astype(np.float32))

    def _fit_encoder(self, train, validation):
        x, y = self._tensor(train.x), torch.from_numpy(train.y.astype(np.float32))
        weights = torch.from_numpy(balanced_weights(train))
        val_x = self._tensor(validation.x)
        val_y = torch.from_numpy(validation.y.astype(np.float32))
        val_weights = torch.from_numpy(balanced_weights(validation))

        self.encoder = GazeEncoder()
        optimizer = torch.optim.AdamW(
            self.encoder.parameters(), lr=2e-3, weight_decay=1e-2
        )
        loss_fn = nn.BCEWithLogitsLoss(reduction="none")
        best_loss, best_state, stale = float("inf"), None, 0

        for _ in range(self.epochs):
            self.encoder.train()
            for batch in torch.randperm(len(x)).split(self.batch_size):
                optimizer.zero_grad()
                loss = (loss_fn(self.encoder(x[batch]), y[batch]) * weights[batch]).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(self.encoder.parameters(), 1.0)
                optimizer.step()

            self.encoder.eval()
            with torch.no_grad():
                val_loss = (loss_fn(self.encoder(val_x), val_y) * val_weights).mean().item()
            if val_loss < best_loss:
                best_loss, stale = val_loss, 0
                best_state = copy.deepcopy(self.encoder.state_dict())
            else:
                stale += 1
                if stale >= self.patience:
                    break

        self.encoder.load_state_dict(best_state)
        self.encoder.eval()

    def embed(self, x):
        with torch.no_grad():
            parts = [self.encoder.encode(b) for b in self._tensor(x).split(512)]
        return torch.cat(parts).numpy()

    def predict_proba(self, x):
        """Probability of ASD for each window."""
        return self.booster.predict_proba(self.embed(x))[:, 1]

    def predict_proba_lstm(self, x):
        """The LSTM's own prediction, to check whether XGBoost adds anything."""
        with torch.no_grad():
            parts = [torch.sigmoid(self.encoder(b)) for b in self._tensor(x).split(512)]
        return torch.cat(parts).numpy()

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.encoder.state_dict(), folder / "lstm.pt")
        self.booster.save_model(folder / "xgboost.json")
        scaler = {
            "features": FEATURES,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
        }
        (folder / "scaler.json").write_text(json.dumps(scaler, indent=2))

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        model = cls()
        scaler = json.loads((folder / "scaler.json").read_text())
        model.mean = np.array(scaler["mean"], dtype=np.float32)
        model.std = np.array(scaler["std"], dtype=np.float32)
        model.encoder = GazeEncoder()
        model.encoder.load_state_dict(torch.load(folder / "lstm.pt", weights_only=True))
        model.encoder.eval()
        model.booster = XGBClassifier()
        model.booster.load_model(folder / "xgboost.json")
        return model
