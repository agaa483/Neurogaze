# LSTM and XGBoost gaze classifier

Classifies a child's gaze as closer to the ASD or the typically developing (TD) group,
using only how their eyes move.

1. **Prepare** (`data.py`). Raw recordings are resampled to 10 Hz and cut into
   10-second windows with six features per step: gaze x, gaze y, speed, fixation,
   saccade and blink.
2. **Encode** (`pipeline.py`). An LSTM compresses each window into a 64-number vector.
3. **Classify** (`pipeline.py`). XGBoost turns the vector into a probability. A
   participant's score is the average over their windows.

## Data

The model needs raw, time-ordered recordings, not summary statistics. The loader expects
a folder of eye-tracker CSV exports and a participant table with an ID and a `Class` of
`ASD` or `TD`. It was written for this public dataset:

> Cilia, F., Carette, R., Elbattah, M., Guérin, J., & Dequen, G. (2022).
> [Eye-Tracking Dataset to Support the Research on Autism Spectrum Disorder](https://doi.org/10.6084/m9.figshare.20113592.v1).

## Usage

```bash
pip install -r requirements.txt
python train.py --recordings path/to/csvs --participants path/to/Participants.csv
python predict.py path/to/recording.csv
python -m unittest discover tests
```

On macOS, XGBoost also needs `brew install libomp`.

## Evaluation

`train.py` uses 5-fold cross-validation split by participant, so nobody appears in both
training and testing. Splitting by row instead would let the model recognise people it
has already seen and inflate the score. It reports results per participant, next to the
LSTM alone and always guessing the larger group.

## Trying it on synthetic data

No recordings are included here. To see the whole pipeline run, generate made-up ones:

```bash
python make_synthetic_data.py
python train.py --recordings synthetic_data --participants synthetic_data/Participants.csv
```

This creates 60 synthetic participants, 30 per group. The groups differ in how often
they look at the face and how long they fixate, with overlap between them. Those
differences are assumptions written into `make_synthetic_data.py`.

| Synthetic data, 60 participants | Accuracy | AUC |
| --- | --- | --- |
| LSTM and XGBoost | 70% | 0.75 |
| LSTM alone | 73% | 0.78 |
| Always guessing one group | 50% | 0.50 |

These numbers only show that the code can find a pattern that was put there. They say
nothing about how well it would detect autism. It has not been trained on real
recordings yet.
