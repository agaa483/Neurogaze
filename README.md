# NeuroGaze

Webcam eye tracking for early autism screening. A child looks at three images for
30 seconds while NeuroGaze tracks their eyes through an ordinary webcam, then a
machine learning model estimates whether the recording is closer to the autistic or
the typically developing group in its training data.

**Health & Wellness Track Winner, Duke AI Hackathon 2025** ·
[Devpost](https://devpost.com/software/neurogaze-fgeyj4)

> [!IMPORTANT]
> NeuroGaze is a hackathon prototype, not a medical device. It has not been
> clinically validated and cannot diagnose autism or rule it out. See
> [Limitations](#limitations).

## Why

Autism assessments depend on trained clinicians and can take months to schedule.
Research links autism to differences in how people look at faces and social scenes,
but most eye-tracking studies need specialised hardware. NeuroGaze explores whether
a regular webcam could make early screening easier to access.

## How it works

1. **Track.** [MediaPipe FaceMesh](https://github.com/google-ai-edge/mediapipe) finds
   the irises and eyelids in each webcam frame, in the browser.
2. **Calibrate.** The child looks at five on-screen targets, and the app fits a
   linear mapping from iris position to screen position for each eye.
3. **Capture.** Three images (abstract art, a cartoon landscape and a portrait) are
   shown for 10 seconds each. The app samples gaze about 10 times a second and labels
   each sample as a fixation, saccade or blink.
4. **Summarise.** The recording becomes a set of gaze features: where the eyes looked,
   how fast they moved, and how often they fixated, jumped or blinked over time.
5. **Classify.** The team's hybrid pipeline has two stages. An LSTM reads gaze as a
   sequence and compresses how it changes over time into a feature vector, then XGBoost
   classifies that vector as closer to the ASD or the typically developing group.
6. **Report.** The app gets a probability back from a separate Python server. OpenAI can
   optionally turn it into a plain-language explanation.

Video never leaves the browser. Only the extracted features and the details
entered in the participant form go to the prediction server. If you set an OpenAI key,
the result and those details are also sent to OpenAI.

## The model

**Hybrid LSTM and XGBoost.** Gaze is a time series, so the order of eye movements
matters. The LSTM learns those patterns, such as how smoothly the eyes move and how
often they return to an area, and XGBoost makes the final classification from the
features it produces.

**Demo server.** The [prediction server](https://github.com/srshah15/neurogaze-model-training)
currently runs a lighter LightGBM classifier on the summary features from step 4. Its training script also compares XGBoost, random
forest and an ensemble.

## Limitations

- **Training data and webcam data differ.** For example, `gaze_hori` holds positions
  in the training data but velocities in the app.
- **Webcam gaze is approximate.** Lighting, head movement and camera quality all
  affect it, and calibration does not correct for head movement.
- **It has not been tested with children in a clinical setting.**

The next step is to retrain on recordings processed the same way as the app's, and
evaluate on children the model has never seen.

## Team

[Agastya Arora](https://devpost.com/agastyaarora242),
[Ishan Ghosh](https://devpost.com/ishang0502) and
[Syed Shah](https://devpost.com/syedrshahh)
