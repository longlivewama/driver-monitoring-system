<div align="center">

# Driver Monitoring System

**Spots a drowsy or distracted driver with a single camera, in real time, on your own computer.**

[![tests](https://github.com/longlivewama/driver-monitoring-system/actions/workflows/tests.yml/badge.svg)](https://github.com/longlivewama/driver-monitoring-system/actions/workflows/tests.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![YOLO11](https://img.shields.io/badge/detection-YOLO11s-111F68)
![MediaPipe](https://img.shields.io/badge/face-MediaPipe-0097A7)
![FastAPI](https://img.shields.io/badge/web-FastAPI-009688?logo=fastapi&logoColor=white)
![License AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue)

<img src="docs/images/live.jpg" alt="The live camera page raising a phone use alert" width="900">

</div>

## What it watches for

| Alert | Raised when |
|---|---|
| **Drowsiness** | eyes closed for 3 seconds: a warning sound |
| **Sleeping** | eyes closed for 6 seconds: a loud alarm and an email |
| **Phone use** | a phone is seen for most of 2 seconds |
| **Smoking** | a cigarette is seen for half of 2 seconds |
| **Drinking** | a cup or bottle is at the head |
| **Looking away** | the head is turned from its usual direction for 2 seconds |
| **No seatbelt** | no belt is seen for 15 seconds |

Every alert is saved with its time and a picture.

## Features

- **Live camera:** warnings on screen and by sound, with a meter that fills up before each alert.
- **Video upload:** the video with boxes on it, a timeline, and a picture of every alert.
- **Alert log:** all alerts in one place, with a filter for each kind.
- **Email alerts:** through any mail server. Without one, emails are kept on your computer and can
  be read in Settings (practice mode).
- **Accounts:** email and password; everyone sees only their own trips.
- **Private:** everything runs locally, and the live video is not stored.

## Screenshots

### Review a video
<img src="docs/images/trip.jpg" alt="An uploaded video with boxes, a timeline of alerts and their pictures" width="900">

### Browse the alerts
<img src="docs/images/alerts.jpg" alt="The alert log with filters and pictures" width="900">

### Get an email with a picture
<img src="docs/images/email.jpg" alt="An alert email with the list of alerts and a picture" width="900">

### See all trips at a glance
<img src="docs/images/home.jpg" alt="The trips page with alert totals" width="900">

## How it works

```mermaid
flowchart LR
    C[Camera or video] -->|5 pictures a second| D
    subgraph D [Detector]
        direction TB
        A[COCO YOLO11s<br/>driver, phone, drink]
        B[Trained YOLO11s models<br/>eyes, seatbelt, smoking]
        M[MediaPipe Face Landmarker<br/>head direction, eyelids]
    end
    D --> R[Rules<br/>does it last long enough?]
    R --> W[Warning and sound]
    R --> L[(Alert log<br/>time and picture)]
    R --> E[Email]
```

No single model was good at everything, so each behaviour is taken from the source that measured
best for it on real driving video. A behaviour becomes an alert only when it lasts, so one wrong
frame does nothing.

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

The rules were tuned on these same clips, so expect lower numbers on new video. The full
measurements are in [docs/RESULTS.md](docs/RESULTS.md).

## Getting started

Needs Python 3.11 and the three trained weights (about 55 MB), which are not in the repository:
`last.pt`, `behaviour_v3.pt` and `coco_yolo11s.pt`. [Download them from Google Drive](https://drive.google.com/drive/folders/1m_CDNmcMhtl82JzfTrHkCIH42u2JIMHq)
and put them in `models/` before starting the app (see [models/README.md](models/README.md)).

On Mac or Linux:

```bash
git clone https://github.com/longlivewama/driver-monitoring-system.git
cd driver-monitoring-system
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps mediapipe==1.5.0
.venv/bin/python -m dms
```

Open http://localhost:8020 and create an account. Only this computer can open the app.

Optional:
- **Email alerts:** turn them on in Settings. To really send them, copy `.env.example` to `.env`,
  fill it in and start the app again.
- **iPhone videos:** install `ffmpeg`, so they also play in the browser.

Your accounts, videos and pictures are kept in `data/`.

## Tests

```bash
.venv/bin/python -m pytest tests
```

They take a few seconds and need no camera or video. To measure the alerts on your own videos,
follow [this guide](test_videos/own/README.md). The clips behind the results belong to other
people, so they are not in this repository.

## Project layout

```
dms/vision     what is in a frame, and when it becomes an alert
dms/pipeline   frames from a video or the camera, to saved alerts
dms/services   database and email
dms/web        pages, sign-in, live camera
models         the trained and ready-made models
tools          scoring, model comparison, training script
tests          automatic tests
```

## Documentation

- [System design (PDF)](docs/System_Design.pdf): architecture, flows, database, security, results
- [Structure](docs/STRUCTURE.md): every folder and file, and how the code flows
- [How it works](docs/HOW_IT_WORKS.md): the pipeline, the rules, MediaPipe and quantization
- [Results](docs/RESULTS.md): how good each alert is, and what is still open
- [Datasets and training](docs/DATASETS.md): what was trained, on what, and how far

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
