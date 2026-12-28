# Prediction API

After each capture the app sends one `POST` request to `${VITE_API_URL}/predict`
(default `http://localhost:8000/predict`). The server lives in
[neurogaze-model-training](https://github.com/srshah15/neurogaze-model-training).

## Request

A JSON object with 58 numbers, built by
[`computeAggregatedFeatures`](../src/lib/features.js). All fields are required.

Positions are in camera-frame pixels, about 10 samples per second. "Right" and
"left" are the two eyes.

| Fields | Meaning |
| --- | --- |
| `Tracking_F_1` to `_4` | Mean, standard deviation, min and max of the percentage of frames with a face |
| `GazePoint_of_I_1` to `_4` | Right gaze x: mean, standard deviation, min, max |
| `GazePoint_of_I_5` to `_8` | Right gaze y: same four |
| `GazePoint_of_I_9` to `_12` | Left gaze x: same four |
| `Recording_1` to `_3` | Number of samples, first and last timestamp (ms) |
| `gaze_hori_1` to `_4` | Horizontal velocity: right mean and standard deviation, then left |
| `gaze_vert_1` to `_4` | Vertical velocity: right mean and standard deviation, then left |
| `gaze_velo_1` to `_4` | Speed: right mean and max, then left |
| `blink_count_1` to `_4` | Samples classed as a blink in each quarter of the recording |
| `fix_count_1` to `_4` | Samples classed as a fixation in each quarter |
| `sac_count_1` to `_4` | Samples classed as a saccade in each quarter |
| `trial_dur_1`, `trial_dur_2` | Duration in milliseconds and in seconds |
| `sampling_rate_1` | Samples per second |
| `blink_rate_1`, `fixation_rate_1`, `saccade_rate_1` | Samples of each kind per second |
| `fix_dur_avg_1` | Mean gap between consecutive fixation samples (seconds) |
| `right_eye_c_1` to `_3` | Right gaze x: mean, standard deviation, range |
| `left_eye_c_1` to `_3` | Left gaze x: mean, standard deviation, range |
| `Age` | Years, 2.7 to 12.9 |
| `Gender_encoded` | 1 for male, 0 for female |

Pupil diameter is not included because a webcam and MediaPipe cannot measure it.

## Response

```json
{
  "prediction": "ASD",
  "probability_asd": 0.62,
  "probability_td": 0.38,
  "confidence": "Low"
}
```

`prediction` is `ASD` or `TD` (typically developing). `confidence` is `High`,
`Moderate` or `Low`. For errors, return a non-2xx status with a `detail` message,
which the app shows to the user.
