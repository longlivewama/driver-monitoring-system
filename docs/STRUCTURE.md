# Structure

```
driver_monitoring/
├── README.md               what it does, how to start it
├── System_Design.pdf       architecture, flows, database, results
├── LICENSE                 AGPL-3.0
├── requirements.txt        Python packages
├── .env.example            email settings to copy to .env
├── .github/workflows/      runs the tests on every push
│
├── dms/                    the app
│   ├── __main__.py         starts it: python -m dms
│   ├── config.py           folders, limits, reads .env
│   ├── vision/
│   │   ├── detector.py     runs the models on one frame
│   │   └── rules.py        decides what is an alert; every threshold is here
│   ├── pipeline/
│   │   ├── engine.py       holds the models, queue of uploaded videos
│   │   ├── video.py        checks one video from start to end
│   │   ├── live.py         live camera sessions
│   │   └── recorder.py     frames in, saved alerts and pictures out
│   ├── services/
│   │   ├── store.py        database: users, sign-ins, trips, alerts
│   │   └── mailer.py       email alerts
│   └── web/
│       ├── app.py          puts the site together, protection
│       ├── common.py       shared by all pages: who is signed in, templates
│       ├── routes/         account, trips, alerts, live, settings
│       ├── templates/      HTML pages
│       └── static/         CSS, JavaScript, icon
│
├── models/                 model files (.pt downloaded separately), see its README
├── tests/                  automatic tests, no model needed
├── tools/
│   ├── score_alerts.py     alerts against what really happens in the clips
│   ├── score.py            compares the models frame by frame
│   ├── check_quantization.py  accuracy and speed with smaller numbers
│   ├── demo.py             makes results/demo.mp4
│   └── colab_train_behaviour.py   how behaviour_v3.pt was trained
└── docs/
    ├── system_design.html  source of System_Design.pdf
    ├── RESULTS.md          measurements and open points
    ├── HOW_IT_WORKS.md     pipeline, rules, MediaPipe, quantization
    ├── DATASETS.md         every dataset and training run
    ├── images/             pictures used in the README
    └── STRUCTURE.md        this file
```

Only on your computer, never uploaded (`.gitignore`): `.venv/` (packages), `data/` (accounts,
videos, pictures), `test_videos/`, `results/` and `.env`.

## How the code flows

```mermaid
flowchart TD
    B[Browser] -->|upload| T[web/routes/trips.py]
    B -->|one picture, 5 times a second| L[web/routes/live.py]
    T -->|trip in the queue| E[pipeline/engine.py]
    E --> V[pipeline/video.py]
    L --> S[pipeline/live.py]
    V -->|frames| R[pipeline/recorder.py]
    S -->|frames| R
    R -->|1. what is in the frame| D[vision/detector.py]
    R -->|2. is it an alert| U[vision/rules.py]
    R -->|3. save| DB[services/store.py]
    V --> M[services/mailer.py]
    S --> M
    S -->|alerts| J[web/static/live.js]
    J -->|warning on screen and sound| B
```

Both ways in, video and camera, meet in `recorder.py`. From there on everything is the same.

## Where to change things
| I want to | Go to |
|---|---|
| make an alert more or less sensitive | `dms/vision/rules.py`, then run `tools/score_alerts.py` |
| change when drowsiness or sleeping starts | `drowsy` and `asleep` in `RULES`, in `dms/vision/rules.py` |
| change the alert sounds | `sound()` in `dms/web/static/live.js` |
| use another model | `dms/vision/detector.py`, then run `tools/score_alerts.py fresh` |
| add a page | a file in `dms/web/routes/` and one in `dms/web/templates/` |
| change the look | `dms/web/static/app.css` |
