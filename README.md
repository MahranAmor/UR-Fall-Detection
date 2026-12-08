# Fall detection from video

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?logo=google&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

<p align="center"><img src="docs/demo_fall.gif" width="480" alt="Demo: the skeleton LSTM detects a fall"></p>
<p align="center"><sub>The final model (skeleton LSTM) on a GMDCSA-24 video it was never trained on: body keypoints, fall score over time, alarm at 1.4 s. Video: GMDCSA-24, MIT licence.</sub></p>

**Goal:** take a video of a person and answer **fall** or **no fall**, and raise the alarm quickly when someone falls.

We compare two families of methods, as asked in the course:
- **Part A, traditional:** hand-made descriptors (HOG, LBP, colour histograms, SIFT) with classic classifiers (KNN, SVM, Random Forest);
- **Part B, deep learning:** CNNs on the images, and the body skeleton over time (rules, LSTM, graph network).

Then we test the best methods on **new cameras, rooms and people** (3 more datasets), choose the best one and turn it into a **demo program**.

**Result:** the **skeleton LSTM** is the best choice. It is first or second in every test, and on datasets it has never seen it gets **0.82 to 0.90** of the videos right. Methods that look at the image (colour, CNNs) score very well on URFD (up to 1.00), but when trained on URFD only they drop to chance level in new rooms.

---

## Datasets (not in the repo, download links)

The datasets are too big for git. The demo does **not** need them; the notebooks do.

| Dataset | Used in | Download | Licence |
|---|---|---|---|
| UR Fall Detection (URFD), camera 0 | notebooks 01 to 18 | [fenix.ur.edu.pl/~mkepski/ds/uf.html](http://fenix.ur.edu.pl/~mkepski/ds/uf.html) or `python scripts/download_urfd.py` | CC BY-NC-SA 4.0 |
| URFD camera 1 (ceiling) | notebooks 16 to 18 | same page as URFD (`cam1` files) | CC BY-NC-SA 4.0 |
| GMDCSA-24 | notebooks 16 to 18 | [doi.org/10.5281/zenodo.12921216](https://doi.org/10.5281/zenodo.12921216) | MIT |
| CAUCAFall | notebooks 16 to 18 | [doi.org/10.17632/7w7fccy7ky](https://doi.org/10.17632/7w7fccy7ky) | CC BY 4.0 |

Where to put each one: see "Data" below.

---

## Project map

```
notebooks/   01 to 18: one notebook per step, in story order, each with an "Interpretation" under every result
scripts/     download_urfd.py: downloads the URFD dataset
             detect.py: the demo (fall / no fall for a video, a folder or a live camera)
models/      fall_lstm.pt: the final model (notebook 18); pose_landmarker_full.task: MediaPipe (to download)
results/     cross_dataset_mahran.csv: the scores of the cross-dataset test (notebook 17)
             demo/: what the demo produces (videos, plots; not in git)
data/        the datasets and intermediate files (not in git, see "Data" below)
```

## The notebooks, step by step

| # | Notebook | What it does | Main result |
|---|---|---|---|
| 01 | `01_dataset_exploration` | looks at the URFD dataset | 70 videos: 30 falls, 40 daily activities (ADL) |
| 02 | `02_baseline_depth` | baseline with the depth features of URFD | 67 of 70 videos right; the score to beat |
| | **Part A: traditional** | | |
| 03 | `03_find_person` | finds the person (median background) and crops them | person found in 94% of the images, 100% of the fall images; Step 8 (TP03): **DeepLabV3** gives a good box in 84% of CAUCAFall images vs 49%, Otsu is worse than the fixed threshold |
| 04 | `04_yolo_person_detection` | course lab TP05: YOLOv8n (COCO, and our TP05 model fine-tuned on VOC) to find the person, against the median background of notebook 03 | YOLO finds 89% of upright people but only **54% of lying ones** (37% fine-tuned on VOC); when the two disagree, YOLO is right; use a low threshold (0.10) for presence |
| 05 | `05_hog` | HOG + KNN / SVM / RF | video accuracy 0.857 (HOG + KNN); Step 10 (TP02): Canny and Sobel edges stay below HOG |
| 06 | `06_lbp` | LBP texture + KNN / SVM / RF | 0.757 to 0.786 on videos |
| 07 | `07_colour_histograms` | colour histograms + KNN / SVM / RF | best image scores of part A, but it may use the room |
| 08 | `08_sift` | SIFT + bag of visual words | dense SIFT 0.866 on images, weakest on videos; Step 12 (TP03): ORB is faster but much worse |
| 09 | `09_traditional_benchmark` | compares all of part A, with a strict split (new people and rooms) | **a corner of the room alone gets 70 of 70**: the dataset has a shortcut |
| | **Part B: deep learning** | | |
| 10 | `10_cnn` | small CNN, MobileNetV2, ResNet18, ResNet50 | better postures than part A, but they overfit and partly use something other than the person; Step 12 (TP04): a frozen ResNet18 still overfits and is worse |
| 11 | `11_skeletons` | MediaPipe skeletons (13 joints) | found in 82% of the images, less when lying |
| 12 | `12_state_machine` | rules over time: fast drop, lying, stays down | 30 of 30 falls, 6 false alarms, no training |
| 13 | `13_causal_rule` | the rules of notebook 12 as a **real-time alarm** (past frames only, alarm within 3 s) | 19/30 falls in time, 7 false alarms (fair test); Step 6 (TP03): DeepLabV3 box when MediaPipe loses the person gives 21/30 |
| 14 | `14_pose_windows_classifiers` | same real-time test, a classifier learns the rule from 1 s pose windows | **random forest + YOLO pose: 26/30 falls in time, 1 false alarm, 67/70 videos** (leave-one-subject-out) |
| 15 | `15_skeletons_over_time` | LSTM and graph network (GNN) on 1.5 s of skeleton | **LSTM 63 of 70 videos**, best on the strict split |
| | **New cameras, rooms, people** | | |
| 16 | `16_new_datasets` | prepares URFD ceiling camera, GMDCSA-24 and CAUCAFall | 360 videos; the datasets mark the start of a fall differently, so we align it |
| 17 | `17_cross_dataset` | trains on one or two datasets, tests on another one | **LSTM best on unseen datasets** (table below) |
| 18 | `18_final_model` | trains the final LSTM on all 330 videos and checks the demo | 0.92 with new people; saved in `models/fall_lstm.pt` |

## Main result: does it still work in a room it has never seen?

Video accuracy (a video counts as *fall* if there is an alarm anywhere in it). Answering *no fall* to everything gives 0.57 on URFD, 0.51 on GMDCSA and 0.50 on CAUCAFall.

| Method | URFD, new people | Trained on URFD, tested on GMDCSA / CAUCAFall | Trained on 2 datasets, tested on the 3rd: URFD / GMDCSA / CAUCAFall |
|---|---|---|---|
| **Skeleton LSTM** | 0.96 | **0.84 / 0.90** | **0.88 / 0.86 / 0.82** |
| State machine (rules) | 0.87 | 0.86 / 0.67 | 0.83 / 0.84 / 0.68 |
| Skeleton GNN | 0.96 | 0.76 / 0.68 | 0.84 / 0.85 / 0.69 |
| HOG + KNN | 0.84 | 0.78 / 0.55 | 0.60 / 0.64 / 0.54 |
| MobileNetV2 (CNN) | 0.89 | 0.51 / 0.50 | 0.77 / 0.61 / 0.66 |
| Colour HSV + SVM | **1.00** | 0.51 / 0.50 | 0.67 / 0.51 / 0.55 |

What it shows:
1. **One dataset is not enough to choose a method.** Colour + SVM is perfect on URFD and at chance level everywhere else: it learned the room, not the fall.
2. **The skeleton LSTM transfers best**, because it looks at how the body moves, not at the room.
3. **Limits:** the ceiling camera stays hard (at best 22 of 30 falls in time); lying on a bed, sleeping and exercising still cause false alarms; each dataset has only one to three rooms.

## The demo

The final model (notebook 18) is the mean of **3 skeleton LSTMs** trained on URFD, GMDCSA-24 and CAUCAFall. It is one file of 0.37 MB plus MediaPipe.
With people not used in training it gets **0.92** of the videos right: 143 of 159 falls caught in time, and 13 of 171 daily activities with a false alarm.

```bash
python scripts/detect.py my_video.mp4          # one video
python scripts/detect.py data/raw/home         # every video of a folder + results/demo/summary.csv
python scripts/detect.py --camera 0            # live, with the laptop camera (q = quit, r = reset the alarm)
```

It prints **FALL detected at … s** or **NO FALL**. In `results/demo/` it saves the video with the skeleton and the alarm drawn on it, and a plot of the fall score.

How it works: MediaPipe finds 13 joints in every image → we keep 10 images per second → the last 1.5 s of skeleton go into the LSTMs → fall score → alarm when the smoothed score goes above the threshold (0.989).

**One-click launchers (Windows, no dataset needed):** in the `DEMO/` folder, run `0 - Setup (run once)` first (creates `.venv`, installs the packages, downloads the MediaPipe model; needs Python 3.10 to 3.12), then:
`1` live camera with the final model, `2` live camera + posture check (`scripts/live_combo.py`), `3` recorded URFD fall-03, `4` recorded URFD adl-01 (no fall) (both clips are in `DEMO/videos/`), `5` open the notebooks in VS Code.

To record your own test videos: phone fixed, landscape, whole body visible, side view or high corner; **fall only onto a mattress**.

---

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

MediaPipe needs its pose model file:

```bash
mkdir -p models
curl -L -o models/pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

## Data

`data/` is not in git: each of us downloads it locally.

**URFD** (notebooks 01 to 15):

```bash
python scripts/download_urfd.py            # everything (~4.4 GB)
python scripts/download_urfd.py --no-rgb   # skip the RGB frames (~100 MB)
```

This fetches the [UR Fall Detection Dataset](http://fenix.ur.edu.pl/~mkepski/ds/uf.html) (camera 0) into `data/raw/urfd/`:

| Folder | Content |
|---|---|
| `rgb/<seq>/` | 640x480 PNG frames, 30 fps (the input for pose estimation) |
| `videos/` | preview mp4s (depth and RGB side by side, 640x240) |
| `sync/` | per-frame timestamps and accelerometer magnitude |
| `labels/` | per-frame labels: -1 not lying, 0 transition, 1 lying on the floor (+ 8 depth features) |

70 sequences: `fall-01` to `fall-30` and `adl-01` to `adl-40` (daily activities, some include lying down on purpose). The script is safe to re-run: finished sequences are skipped.

**New test datasets** (notebooks 16, 17, 18), placed by hand:

| Folder | Dataset | Licence |
|---|---|---|
| `data/raw/urfd/rgb_cam1/` | URFD camera 1 (ceiling), the same 30 falls as camera 0 | CC BY-NC-SA 4.0 |
| `data/raw/gmdcsa24/` | [GMDCSA-24](https://doi.org/10.5281/zenodo.12921216): 160 videos, 4 people | MIT |
| `data/raw/caucafall/` | [CAUCAFall](https://doi.org/10.17632/7w7fccy7ky): 100 videos, 10 people | CC BY 4.0 |

**Order to run:** 01 → 18 (notebook 03, Step 5, also reads the skeletons of notebook 11). Later notebooks use files saved by earlier ones in `data/processed/`. Notebook 17 loads its saved scores if they exist (the full training takes about 1 hour on a laptop GPU).

## Dataset citation

B. Kwolek, M. Kepski, *Human fall detection on embedded platform using depth maps and wireless accelerometer*, Computer Methods and Programs in Biomedicine 117(3), 2014. License CC BY-NC-SA 4.0 (non-commercial academic use).

GMDCSA-24 and CAUCAFall: see the links in the table above.

---

# Extra tools: rule baseline and live demos

## B0: rule-based baseline (pose + state machine)

Interpretable reference baseline, no training. A per-person state machine (`src/fallcv/rule.py`) needs
`STANDING/WALKING/SITTING -> FALLING (rapid descent) -> LYING held 0.5 s -> FALL_DETECTED`.
Lying down slowly gives `LYING` with no alarm; getting back up during `FALLING` cancels it.

```bash
python scripts/extract_poses.py --extractor mediapipe   # or yolo (needs torch + ultralytics), cached in data/interim/poses/
python scripts/run_b0.py --extractor mediapipe --sweep  # metrics -> results/
python scripts/render_b0.py fall-03                     # overlay video -> results/videos/
```

Event metrics: a fall is hit if the first alarm is within 3 s of its onset (first transition frame).
Any alarm in an ADL is a false alarm. Thresholds were set by hand while looking at all 70 clips,
so these numbers are optimistic (no held-out split yet).

| Pose extractor | Falls hit | ADLs with alarm | FA / hour | Median latency | Lying-frame F1 |
|---|---|---|---|---|---|
| MediaPipe (VIDEO mode) | 17/30 | 10/40 | 121 | 1.4 s | 0.86 |
| YOLO11m-pose | 13/30 | 11/40 | 133 | 1.6 s | 0.83 |

Notes: URFD fall clips end about 0.7 s (median) after the person lands, so a long "lying" confirmation
cannot be observed; with 1 s confirmation recall drops to 12/30. Most remaining false alarms are ADLs where
the actor lies down on purpose in about 1 s, which geometry alone cannot separate from a fall.

Notebook 13, Step 6 (course lab TP03): when MediaPipe loses the person, the rule gets a **DeepLabV3** person box instead.
Fair test (thresholds chosen on 4 groups): 21/30 falls instead of 19, 8 false alarms instead of 7, a small gain.

## Live demo (webcam)

Runs B0 frame by frame on a webcam or a video file. No dataset or GPU needed, only the pose model above.
Tested with Python 3.12, mediapipe 1.2.2, opencv-python 5.0, numpy 2.5.

```bash
pip install opencv-python mediapipe==1.2.2 numpy
python scripts/live_demo.py                    # default webcam (--cam 1 for another one)
python scripts/live_demo.py --video clip.mp4   # a video file instead
```

Keys: `q` quit, `r` reset. Stand fully in view (head to feet) at the start so it learns your upright height.
Camera 2-3 m away at chest height, whole body visible, good light; fall onto a mattress.
Alarms are printed as `FALL DETECTED (hh:mm:ss)`. Timers use the measured processing fps (`--fps` to force it).
Quick check without a webcam: build an mp4 from a URFD clip
(`ffmpeg -framerate 30 -i data/raw/urfd/rgb/fall-03/fall-03-cam0-rgb/fall-03-cam0-rgb-%03d.png f3.mp4`)
and run `--video f3.mp4`; it should print one alarm.

## Live demo with the final LSTM (recommended)

`scripts/detect.py` and `models/fall_lstm.pt` come from Mahran's branch (notebook 18, 3 LSTMs, threshold 0.989), unchanged.
`scripts/live_combo.py` wraps that model for live use: MediaPipe keeps the real person (2 candidates, no jump onto objects),
the LSTM score (> 0.85) starts a check, and the alarm needs the person down (lying / sitting on the floor, from the 3D skeleton)
for 1 s within 4 s, or vanishing low in the image. Standing up for 1.5 s ends it.

```bash
pip install opencv-python mediapipe==1.2.2 numpy pandas torch
python scripts/live_combo.py --camera 0                          # live (q quit, r reset)
python scripts/live_combo.py --camera 0 --save run.mp4 --log run.csv   # also record the result and a per-frame log
python scripts/live_combo.py --video clip.mp4                    # a video file
```
Camera high in a corner or at the side, whole body visible, good light; fall onto a mattress.
Top left = posture, top right = NORMAL / CHECK / ALARM, alarms are printed as `FALL DETECTED at ... s`.
