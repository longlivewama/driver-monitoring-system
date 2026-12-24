# Results and open points

## How good are the alerts (2026-12-24, `python tools/score_alerts.py`)
34 clips, 23.6 minutes: 16.6 min of real driving and 7.0 min of extra clips. "Caught" counts
clips where the behaviour is really there and an alert came while it lasted.
**The rules were picked on these same clips, so expect worse on new video.**

| Alert | Rule | Caught | False alerts, driving | False alerts, extra |
|---|---|---|---|---|
| Drowsiness | eyes closed for 3 s | 1 of 1 | 0 | 1 |
| Sleeping | eyes closed for 6 s | 1 of 1 | 0 | 1 |
| Phone use | in 60% of 2 s | 10 of 11 | 1 | 0 |
| Smoking | in half of 2 s | 2 of 5 | 1 | 3 |
| Drinking | in half of 2 s, cup touches the head area | 4 of 4 | 0 | 0 |
| No seatbelt | belt not seen for 15 s | 5 of 9 | 0 | 2 |
| Looking away | 30° to the side or 20° down from the usual direction, 70% of 2 s | see below | | |

- **Phone use** is looked for twice: in the whole frame and zoomed in on the driver. Before the zoom
  it was also 10 of 11, but with 4 false alerts instead of 1. The one missed clip is
  `phone__joPV7nODH54`.
- **Drowsiness and sleeping** were tested on one sleeping driver only. With the old 1.5 s rule
  drowsiness had 8 false alerts, mostly drivers looking down; 3 s brought that to 1.
- **Smoking** is weak: it misses vapes and dark clips. The two caught clips are the long ones.
- **No seatbelt** misses drivers when the model sees a belt on the empty seat behind them.
- **Looking away**: 21 alerts. By eye about 16 are right (looking down or out of the side
  window), 2 wrong and 3 unclear. It raised nothing on the 3 short "distracted" fleet clips: the
  driver looks away from the first second, so the app cannot learn the usual direction.
- **Video quality matters.** One clip saved smaller and more compressed lost its phone alert.
  Use original files, not ones sent through WhatsApp.

## Rules that were tried
- Zoom on the driver: a clear gain for phones. For smoking it gave no clear gain, so it is not used.
- A larger picture (1280 instead of 640) was worse for phones.
- Seatbelt only on the driver's chest: did not remove the false one and lost real ones. Not used.
- Phone and smoking in the same place: the surer one wins.
- Closed eyes: MediaPipe must agree when it finds the face. This removed 3 of 11 false alerts.
- Closed eyes, camera close to the face (laptop): the eye box used to be rejected as too big, so
  drowsiness could not work there. The limit is now measured against the face, and very closed
  eyes with the head up count without the model. Results on the 34 clips did not change.
  Checked by cropping clips to look like a laptop camera: with the face 20 to 25% of the picture
  width the sleeping driver raised both levels, at 3 and 6 seconds, and awake drivers raised
  nothing. With the face 35% or more it did not work: sit about an arm's length away. Not yet
  checked with a real laptop camera.

## Ideas measured, not applied
| Idea | Now | With the idea |
|---|---|---|
| No seatbelt: belt missing in 90% of 15 s, not 100% | 5 of 9, 2 false | 6 of 9, 2 false |
| Smoking: 60% of 3 s, confidence 0.4 | 2 of 5, 4 false | 2 of 5, 2 false |
| Smoking: confidence 0.4 | 2 of 5, 4 false | 3 of 5, 7 false |

These were also chosen on the same clips, so a test on new videos should come first or follow.

## Frame by frame (2026-12-23, `python tools/score.py`)
375 frames from 23 clips, labelled by eye. "Found" is the share of frames where the thing is
visible and was detected.

| Behaviour | Source | Found | False alarms |
|---|---|---|---|
| Seatbelt worn | `last.pt`, frame as it is | 140/209 (67%) | 2/28 |
| Phone, before the zoom | COCO `yolo11s` | 24/38, of which 2 boxes sat on a spray can, so 22/38 (58%) | 11/320 |
| Smoking | `behaviour_v3.pt`, stretched | 8/24 (33%) | 2/332 |
| Drink | COCO `yolo11s` (cup, bottle) | 3/11 (27%) | 1/355 |
| Eating | none: v3 fires on 20% of other frames, `last.pt` finds 0/17 | off | |

Phone was 1/38 with `last.pt` and 2/38 with v3, so the ready-made model is used for it.

## Why the trained models are weak on real video
Seen on Roboflow v11 (newest ~50 images each of PhoneUse, Eating, Distracted, Smoking): narrow,
repetitive sources (product photos of phones, webcam selfies, one lab seat rig, the same people
many times). Validation mAP50 0.933 is most likely high because similar frames sit in train and
valid (not verified).

## Open points
1. A test on new videos, which the rules were not picked on (`test_videos/own/README.md`).
2. Email alerts were tested against a local fake mail server only.
3. The live page was tested with a video played as a camera, not with a real camera.
4. Smoking is weak. It needs better training pictures, or it can be switched off.
5. Forgotten password: there is no reset yet.
