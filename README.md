<div align="center">

# Driver Monitoring System

**Spots a drowsy or distracted driver with a single camera, in real time, on your own computer.**

[![tests](https://github.com/longlivewama/driver-monitoring-system/actions/workflows/tests.yml/badge.svg)](https://github.com/longlivewama/driver-monitoring-system/actions/workflows/tests.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![YOLO11](https://img.shields.io/badge/detection-YOLO11s-111F68)
![MediaPipe](https://img.shields.io/badge/face-MediaPipe-0097A7)
![FastAPI](https://img.shields.io/badge/web-FastAPI-009688?logo=fastapi&logoColor=white)
![License AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue)

### [System design (PDF)](System_Design.pdf) · [Architecture](#architecture) · [Pipeline](#pipeline) · [Datasets](#datasets-and-training) · [Results](#results) · [Weights](https://drive.google.com/drive/folders/1m_CDNmcMhtl82JzfTrHkCIH42u2JIMHq) · [Run it](#getting-started)

<img src="docs/images/live.jpg" alt="The live camera page raising a phone use alert" width="900">

</div>

## Overview

A web application that watches the driver through one face-facing camera and raises an alert when
the driver falls asleep, uses a phone, smokes, drinks, looks away or drives without a seatbelt. It
works on a live camera and on uploaded videos, keeps every alert with its time and a picture, and
can send it by email.

| | |
|---|---|
| **Alerts** | 7, including two drowsiness levels |
| **Models** | 3 YOLO11s detectors and Google's MediaPipe Face Landmarker |
| **Speed** | about 64 ms for one picture on an Apple M5; the app looks at 5 pictures a second |
| **Privacy** | everything runs on your computer |

## Documentation

| Document | What is inside |
|---|---|
| [**System design (PDF)**](System_Design.pdf) | architecture, the flows, database, security and results |
| [How it works](docs/HOW_IT_WORKS.md) | the pipeline, every rule and threshold, MediaPipe, quantization |
| [Datasets and training](docs/DATASETS.md) | every dataset and training run, epoch by epoch |
| [Results](docs/RESULTS.md) | how good each alert is, what was tried and what is still open |
| [Project structure](docs/STRUCTURE.md) | every folder and file, and where to change things |
| [Models](models/README.md) | each model, its license and where it comes from |

## What it detects

| Alert | Counts in one picture when | Becomes an alert when | What happens |
|---|---|---|---|
| **Drowsiness** | the eyes are closed | closed for 3 seconds | warning sound |
| **Sleeping** | the eyes are closed | closed for 6 seconds | loud alarm and email |
| **Phone use** | a phone is found | 60% of the last 2 seconds | warning and email |
| **Smoking** | a cigarette is found | half of the last 2 seconds | warning and email |
| **Drinking** | a cup or bottle touches the head area | half of the last 2 seconds | warning and email |
| **Looking away** | the head is turned from its usual direction | 70% of the last 2 seconds | warning and email |
| **No seatbelt** | a driver is seen without a belt | every picture for 15 seconds | warning and email |

An alert ends after 3 quiet seconds. Sounds play on the live camera page, and emails are sent only
if you turn them on in Settings.

## Architecture

```mermaid
flowchart TB
    UI["Browser<br/>trips, live camera, alerts, settings"]
    subgraph WEB["dms/web (FastAPI)"]
        R["Routes, sign-in, protection"]
    end
    subgraph PIPE["dms/pipeline"]
        V["video.py<br/>queue of uploaded videos"]
        L["live.py<br/>camera sessions"]
        C["recorder.py<br/>pictures in, alerts out"]
    end
    subgraph VIS["dms/vision"]
        D["detector.py<br/>what is in the picture"]
        U["rules.py<br/>did it last long enough?"]
    end
    subgraph SRV["dms/services"]
        S[("store.py<br/>SQLite")]
        M["mailer.py<br/>email"]
    end
    UI <--> R
    R -->|video file| V
    R -->|camera pictures| L
    V --> C
    L --> C
    C --> D
    C --> U
    C --> S
    V --> M
    L --> M
```

| Layer | Folder | Job |
|---|---|---|
| Vision | `dms/vision` | finds things in one picture, then decides over time whether it is an alert |
| Pipeline | `dms/pipeline` | feeds it pictures from a video or the camera and saves what comes out |
| Services | `dms/services` | accounts, trips and alerts in SQLite; email |
| Web | `dms/web` | pages, sign-in and the live camera |

The models only say **what is in a picture**. The rules alone decide **what is an alert**, so every
threshold is in one file, [`rules.py`](dms/vision/rules.py), and can be changed without touching the
models.

## Pipeline

From a camera or a video to the final result:

```mermaid
flowchart TD
    A["Live camera or uploaded video"] --> B["Take 5 pictures a second"]
    B --> S1["1. COCO YOLO11s on the whole picture<br/>driver, phone, cup, bottle"]
    S1 --> S2["2. last.pt on the whole picture<br/>seatbelt"]
    S2 --> S3["3. behaviour_v3.pt on the whole picture<br/>smoking"]
    S3 --> S4["4. COCO YOLO11s zoomed on the driver<br/>phone, from closer"]
    S4 --> S5["5. last.pt on the enlarged head<br/>closed eyes"]
    S5 --> S6["6. MediaPipe on the enlarged head<br/>head direction, eyelids"]
    S6 --> E{"Rules: seen in enough of<br/>the last few seconds?"}
    E -->|not yet| B
    E -->|yes| F["Alert: save its time,<br/>confidence and picture"]
    F --> G["Live: warning on screen and sound"]
    F --> H["Video: boxes and a timeline"]
    F --> I["Email"]
```

1. **Input.** The browser sends camera pictures one at a time, or you upload a video (up to 1 GB).
2. **Sampling.** Five pictures a second are enough for behaviour that lasts seconds.
3. **Detection.** The six steps above describe one picture. The largest person is the driver, and
   the head is found on them. Zooming matters: a phone or an eye is only a few pixels wide in the
   full picture.
4. **Cross-checks.** MediaPipe confirms closed eyes, and a surer phone in the same place overrules
   "smoking".
5. **Rules.** Each behaviour keeps a short history, so one wrong picture does nothing.
6. **Result.** The alert is saved with a boxed picture, shown on the page, and emailed if wanted.

### Why several models

No single model was good at everything, so each behaviour is taken from the source that measured
best on real driving video. For example, on 38 labelled pictures with a phone:

| Source | Phone found |
|---|---|
| `last.pt` (our first model) | 1 of 38 |
| `behaviour_v3.pt` (our second model) | 2 of 38 |
| **COCO YOLO11s (ready made)** | **22 of 38** |

| Model | Trained by | Used for |
|---|---|---|
| `last.pt` | this project, on Google Colab | seatbelt, closed eyes |
| `behaviour_v3.pt` | this project, on Google Colab | smoking |
| `coco_yolo11s.pt` | Ultralytics, on COCO | driver, phone, drink |
| `face_landmarker.task` | Google MediaPipe | head direction, eyelids |

## Datasets and training

The two models trained for this project used data from Roboflow Universe, under CC BY 4.0.

**Main dataset:**
[Driver Monitoring System, version 11](https://universe.roboflow.com/driver-monitoring-system-woxvc/driver-monitoring-system-v0mei/dataset/11)

| | |
|---|---|
| **Classes (8)** | Distracted, Drinking, Drowsy, Eating, PhoneUse, SafeDriving, Seatbelt, Smoking |
| **Images** | 13,693 originals, 33,069 after augmentation |
| **Split** | 29,064 train, 2,053 validation, 1,952 test |
| **Image size** | 640 × 640 |
| **Augmentation** | mirrored, grey (15%), noise |

**For the second model:** 5,936 images of phone, smoking, drinking and eating, joined from
[mobile-detection](https://universe.roboflow.com/asu-b6mtv/mobile-detection-l2iov),
[seatbelt](https://universe.roboflow.com/driver-bwxvj/seatbelt-s3wpw) and
[abnormal-driver-behaviour](https://universe.roboflow.com/university-exrks/abnormal-driver-behaviour)
by [this script](tools/colab_train_behaviour.py).

| Model | Settings | Epochs | Validation mAP50 |
|---|---|---|---|
| `last.pt` | YOLO11s, 640 px, batch 16, MuSGD | 18 of 50 | 0.933 |
| `behaviour_v3.pt` | YOLO11s, 640 px, batch 32, AdamW | 40 (best at 35) | 0.858 |

`last.pt` reached precision 0.914, recall 0.890 and mAP50-95 0.709. A high validation score did not
mean good results in a car: the training pictures come from narrow, repeated sources, and the
validation pictures look like them. That is why every behaviour was measured again on real video.

## Results

Measured on 34 video clips: 16.6 minutes of real driving and 7 minutes of extra clips.

| Alert | Clips caught | False alerts |
|---|---|---|
| Drowsiness | 1 of 1 | 1 |
| Sleeping | 1 of 1 | 1 |
| Phone use | 10 of 11 | 1 |
| Smoking | 2 of 5 | 4 |
| Drinking | 4 of 4 | 0 |
| No seatbelt | 5 of 9 | 2 |

"Looking away" was judged by eye: of 21 alerts about 16 were right, 2 wrong and 3 unclear. The rules
were tuned on these same clips, so expect lower numbers on new video. The full measurements are in
[Results](docs/RESULTS.md), and the FP16 and INT8 quantization test is in
[How it works](docs/HOW_IT_WORKS.md).

## Screenshots

### Review a video
<img src="docs/images/trip.jpg" alt="An uploaded video with boxes, a timeline of alerts and their pictures" width="900">

### Browse the alerts
<img src="docs/images/alerts.jpg" alt="The alert log with filters and pictures" width="900">

### Get an email with a picture
<img src="docs/images/email.jpg" alt="An alert email with the list of alerts and a picture" width="900">

### See all trips at a glance
<img src="docs/images/home.jpg" alt="The trips page with alert totals" width="900">

## Getting started

Needs Python 3.11 and the three trained weights (about 55 MB), which are not in the repository.

**1. Get the code**

```bash
git clone https://github.com/longlivewama/driver-monitoring-system.git
cd driver-monitoring-system
```

**2. Get the weights**

[Download them from Google Drive](https://drive.google.com/drive/folders/1m_CDNmcMhtl82JzfTrHkCIH42u2JIMHq)
and put `last.pt`, `behaviour_v3.pt` and `coco_yolo11s.pt` in `models/`.

**3. Install and start** (Mac or Linux)

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps mediapipe==1.5.0
.venv/bin/python -m dms
```

Open http://localhost:8020 and create an account. Only this computer can open the app.

Optional:
- **Email alerts:** turn them on in Settings. Without a mail server, emails are kept on your
  computer and can be read there (practice mode). To really send them, copy `.env.example` to
  `.env`, fill it in and start the app again.
- **iPhone videos:** install `ffmpeg`, so they also play in the browser.

## Tests

```bash
.venv/bin/python -m pytest tests
```

33 tests of the rules and the web app. They take a few seconds, need no weights, camera or video,
and run on every push. To measure the alerts on your own videos, follow
[this guide](test_videos/own/README.md). The clips behind the results belong to other people, so
they are not in this repository.

## Security and privacy

- Pictures, videos and accounts stay in `data/` on your computer. Live video is not stored, only one
  picture for each alert.
- Passwords are stored as Argon2 hashes. Five wrong tries for an email mean a five minute wait.
- Everyone sees only their own trips. Deleting a trip erases its video and pictures.
- Sign-in uses an HttpOnly cookie that ends after 14 days; requests from other websites are refused.

## Tech stack

| Part | Built with |
|---|---|
| Detection | Ultralytics YOLO11, PyTorch |
| Face | MediaPipe Face Landmarker |
| Video | OpenCV, ffmpeg (optional) |
| Web | FastAPI, Jinja2, plain JavaScript and CSS |
| Data | SQLite |
| Tests | pytest, GitHub Actions |

## Project layout

```
driver-monitoring-system/
├── System_Design.pdf    the design of the system
├── dms/
│   ├── vision/          detector.py sees, rules.py decides
│   ├── pipeline/        videos and camera sessions, to saved alerts
│   ├── services/        database and email
│   └── web/             pages, sign-in, live camera
├── models/              MediaPipe model; put the weights here
├── tools/               scoring, model comparison, training script
├── tests/               automatic tests
└── docs/                how it works, datasets, results, structure
```

## Limitations

This is a study project, **not a safety device**. Alerts can be wrong or late.

- Smoking is the weakest alert. Eating is not detected.
- Drowsiness and sleeping were tested on one sleeping driver only.
- With a laptop camera, sit about an arm's length away.

## Credits and license

Screenshots use free stock footage from Pexels by
[Artem Podrez](https://www.pexels.com/video/a-delivery-man-sitting-inside-the-vehicle-while-using-his-smartphone-5043939/)
and [Gustavo Fring](https://www.pexels.com/video/a-man-talking-on-the-cell-phone-inside-the-vehicle-6637301/).

Licensed under [AGPL-3.0](LICENSE), because the app is built on Ultralytics YOLO, which has that
license. The models and the datasets they were trained on are listed in
[models/README.md](models/README.md).
