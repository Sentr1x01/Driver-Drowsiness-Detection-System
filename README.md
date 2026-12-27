# Driver Drowsiness Detection

Multi-cue drowsiness detection from facial video, combining classical machine learning on handcrafted features with a convolutional benchmark and a real-time dashboard.

**▶ [Dashboard walkthrough](https://youtu.be/Ty7HFCc3ZRc)**

---

## Overview

A driver is classified as alert or drowsy from three facial cues: eye closure, yawning and head position. Each cue is handled separately, then fused into a single score.

The project compares four classical classifiers on HOG features, benchmarks a small convolutional network with Grad-CAM for explainability, and exposes the whole system through a six-tab interactive dashboard that runs on live webcam input or uploaded video.

## Problem

Drowsiness has no single reliable visual signature. Eye closure is the strongest cue but produces false alarms on ordinary blinking; yawning is specific but infrequent; head position drifts for reasons unrelated to fatigue.

Any one cue in isolation is therefore either too sensitive or too sparse to be useful. The system has to combine them, and it has to remain interpretable — a driver-facing alert that cannot explain itself is difficult to trust and difficult to debug.

## Approach

The dataset is split into two independent binary tasks rather than one four-class problem, since the cues are physiologically distinct:

- **Eye state** — Closed against Open
- **Mouth state** — yawn against no_yawn

Images are converted to greyscale, resized to 64×64 and histogram-equalised to reduce lighting variation, then described by HOG descriptors (9 orientations, 8×8 cells, 2×2 blocks, L2-Hys normalisation). Four classifiers are trained on each task and compared.

For the live system, dlib's 68-point facial landmark detector supplies geometric measures directly: eye aspect ratio, mouth aspect ratio and a head-nod ratio derived from eye-line and chin positions. These use fixed thresholds taken from the literature rather than values fitted to this dataset.

## Results

### Classical models

F1 on the held-out 20%:

| Model | Eye state | Mouth state |
|---|---|---|
| SVM (RBF) | **0.952** | 0.893 |
| Logistic regression | 0.948 | **0.900** |
| Random forest | 0.921 | 0.855 |
| Naive Bayes | 0.873 | 0.686 |

Eye state is the easier task throughout, which is consistent with eye closure being the more visually distinct cue. Naive Bayes falls furthest behind on mouth state, where its independence assumption sits badly with HOG descriptors over a contiguous region.

Per-class precision and recall for the best models: Closed 0.95/0.96, Open 0.96/0.94, yawn 0.93/0.87, no_yawn 0.88/0.93.

### Convolutional benchmark

A three-block convolutional network trained for six epochs on the eye-state task reaches 80–83% validation accuracy — below the HOG-based classifiers on the same task.

Grad-CAM over the final convolutional layer confirms the network attends to the eye region rather than to background or face outline, which is the relevant check for a model of this size trained on this little data.

### Fusion

The three cues are combined as a weighted score — eyes 60%, yawning 25%, head position 15% — mapped to LOW, MEDIUM and HIGH zones at thresholds of 30 and 60.

On the evaluated frames, eye closure alone flagged 148, yawning alone flagged 136, and the fused rule flagged 220. The cues are therefore substantially complementary: fusion recovers cases that either signal alone would miss, which is the behaviour the weighting was intended to produce.

## Methods

**Features.** HOG descriptors on 64×64 greyscale crops after histogram equalisation. Stratified 80/20 split, with the scaler fitted on training data only.

**Live measures.** Eye aspect ratio (EAR) and mouth aspect ratio (MAR) from dlib's 68 landmarks, plus a head-nod ratio. Thresholds EAR < 0.25, MAR > 0.42, nod < 0.80. PERCLOS is tracked over a 90-frame window and blinks are counted from closed-to-open transitions.

**CNN.** Three convolutional blocks (16/32/64 filters), global average pooling, 64-unit dense layer, softmax over two classes. Grad-CAM computed against the final convolutional layer.

## Dashboard

A Gradio application with six tabs:

| Tab | Function |
|---|---|
| Live Detection | Streaming webcam input with landmark overlay, drowsiness gauge and flashing alert |
| Analytics | Session timeline, blink count, longest eye-closure streak, PERCLOS, CSV export |
| Video File | Batch scoring of an uploaded video with timestamped drowsy events |
| Dataset & EDA | Class distribution and sample images |
| Grad-CAM | Heatmap showing which pixels drove the eyes-open/closed decision |
| About | Method summary |

It launches with a public share link and requires no local installation.

## Data

The **Drowsiness Dataset** from Kaggle (`dheerajperumandla/drowsiness-dataset`): approximately 2,900 labelled facial images across four classes — `Closed`, `Open`, `yawn`, `no_yawn`.

It is downloaded automatically through `kagglehub` when the notebook runs, so no data files are stored in this repository. The dlib 68-landmark predictor is fetched from the dlib-models repository by the same setup cell.

## Repository contents

| File | Description |
|---|---|
| `Driver_Drowsiness_COMPLETE_Colab.ipynb` | Self-contained version — pipeline and dashboard in one notebook, runs end to end in Colab |
| `driver_drowsiness_detection.ipynb` | The working notebook, with all saved outputs and results |
| `drowsiness_dashboard.py` | The Gradio dashboard as a standalone script |
| `requirements.txt` | Dependencies |

## Limitations

The dataset provides no subject identifiers, so no split of it can separate individuals. The accuracies here describe performance on the faces present in the data rather than generalisation to new people; establishing the latter would require a dataset that records who is who.

The four classifiers were compared on a single held-out split, which makes the best-of-four figure an optimistic estimate. The convolutional network was included as a benchmark and as the basis for Grad-CAM rather than as a deployment candidate.

The fusion weights and zone thresholds are taken from the literature rather than fitted, since the dataset contains labelled images rather than labelled drowsiness episodes from drivers — there is nothing in it to optimise them against.

## Future work

A subject-grouped split would be the single most useful change, and would require either subject labels for this dataset or a different dataset that provides them. It would almost certainly lower the reported figures, and would make them meaningful.

Adding a validation split for model selection, and a held-out test set for the convolutional network, would put all models on comparable footing.

Beyond that, fitting the fusion weights rather than assigning them, and evaluating on video of drivers rather than cropped stills, are the natural next steps.
