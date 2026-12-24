# How it works

## In one line
Models say **what is in one picture**; rules say **whether it lasted long enough to matter**.

## The pipeline
1. A video or the camera gives pictures. The app takes **5 a second** and skips the rest.
2. `vision/detector.py` looks at one picture and returns a list: what it saw, where, and how sure
   it is (0 to 1). It remembers nothing between pictures.
3. `vision/rules.py` keeps the last few seconds and decides whether an alert starts or ends.
4. `pipeline/recorder.py` saves each new alert with its picture.

On the live page, the line under each alert name shows how close it is: how much of the rule's
window already shows the behaviour.

### What happens to one picture
| Step | Model | Looks at | Gives |
|---|---|---|---|
| 1 | COCO YOLO11s | whole picture | people, phone, cup, bottle. The largest person is the driver |
| 2 | `last.pt` | whole picture | seatbelt |
| 3 | `behaviour_v3.pt` | whole picture, squared | smoking |
| 4 | COCO YOLO11s | zoom on the driver | phone again, from closer |
| 5 | `last.pt` | the head, enlarged | closed eyes |
| 6 | MediaPipe | the head, enlarged | head direction, how closed the eyes are |

Zooming matters because a phone or an eye is only a few pixels wide in the full picture.

A closed-eye box is kept only if it is small compared with the face (under 45% of its width). The
limit is measured against the face, not the picture, because a laptop camera is much closer than a
camera in a car.

## MediaPipe Face Landmarker
A ready-made model from Google that we did not train. For one face it gives:

- **478 points** on the face, in 3D
- **52 expression scores** from 0 to 1, such as "left eye blinking" or "looking down"
- a **3D matrix** that says how the head is turned

We use two things from it:

- **Head direction.** From the matrix we take two angles: *yaw* (left or right) and *pitch* (up or
  down). The camera can sit anywhere, so we do not compare with "straight ahead". We compare with the
  driver's **usual** direction: the middle value (median) of the last 60 seconds. Looking away means
  more than 30° to the side or 20° down from it, or more than 25° down in any case. It needs 3
  seconds of video before it can compare.
- **Eyes.** The average of the two blink scores. Normally it *confirms* `last.pt`: the model says the
  eyes are closed, and MediaPipe must agree (0.3 or more) when it can find the face. When the eyes
  are very closed (0.6 or more) and the head is not bent down, MediaPipe alone is enough.

## The rules
| Alert | Counts in one picture when | Becomes an alert when |
|---|---|---|
| Drowsiness | closed eyes ≥ 0.5 and MediaPipe agrees, or MediaPipe alone ≥ 0.6 with the head up | eyes closed for 3 s (80% of the last 3.75 s) |
| Sleeping | the same as drowsiness | eyes closed for 6 s (80% of the last 7.5 s) |
| Phone use | phone ≥ 0.5 | 60% of the last 2 s |
| Smoking | smoking ≥ 0.5, unless a surer phone is in the same place | 50% of the last 2 s |
| Drinking | cup or bottle ≥ 0.15, touching the head area | 50% of the last 2 s |
| Looking away | the head direction rule above | 70% of the last 2 s |
| No seatbelt | a driver is seen and no belt ≥ 0.25 | every picture for 15 s |

An alert stays on while this is true, and ends after **3 quiet seconds**.

The same in pseudocode:

```
for each picture, 5 times a second:
    seen = detector.look(picture)
    for each behaviour:
        remember (time, is it in this picture?)
        forget what is older than the rule's window
        if enough of the window shows it:  start the alert, or keep it on
        else if quiet for 3 seconds:       end the alert
```

## Closed eyes: two levels
```mermaid
flowchart LR
    A[Eyes closed] -->|3 seconds| D[Drowsiness<br/>warning sound]
    D -->|3 more seconds| S[Sleeping<br/>loud alarm + email]
    D -->|eyes open for a while| E[Alert ends]
    S -->|eyes open for a while| E
```

| Level | Eyes closed for | On the live page | Email |
|---|---|---|---|
| Drowsiness | 3 seconds | three beeps | no |
| Sleeping | 6 seconds | a loud two-note alarm | yes, at once, if email alerts are on |

Each sound plays once, when its level starts. At 5 pictures a second, 3 seconds is 15 pictures;
one in five may miss the closed eyes, so one bad picture does not start the count again. A normal
blink is 1 or 2 pictures and does nothing. An uploaded video has no sound: the two levels show on
the timeline, and its email lists only the sleeping ones.

## Quantization: should the numbers in the models be smaller?
A model is millions of numbers. Quantization stores or computes them with fewer bits:
FP32 (32 bits, what the app does now), FP16 (16 bits) or INT8 (8 bits).

Measured on the 375 labelled frames with `tools/check_quantization.py`, on a Mac with an M5 chip:

| | FP32 (now) | FP16 | INT8 weights* | INT8 all* |
|---|---|---|---|---|
| Phone found | 20/38 | 20/38 | 24/38 | 24/38 |
| Phone false | 3/320 | 3/320 | 4/320 | 3/320 |
| Drink found | 6/11 | 6/11 | 6/11 | 5/11 |
| Drink false | 8/355 | 8/355 | 11/355 | 12/355 |
| Smoking found | 7/24 | 7/24 | 7/24 | 8/24 |
| Smoking false | 1/332 | 1/332 | 1/332 | 1/332 |
| Belt found | 140/209 | 139/209 | 141/209 | 156/209 |
| Belt seen when none | 2/28 | 2/28 | 2/28 | 7/28 |
| Closed eyes found | 9/9 | 9/9 | 9/9 | 9/9 |
| Closed eyes false | 4/61 | 4/61 | 4/61 | 5/61 |
| Time per picture | 64 ms | 45 ms | not measured | not measured |
| Size of one YOLO model | 38 MB | 19 MB | 10 MB | 10 MB |

\* INT8 is **simulated**: the numbers are rounded to 8 bits inside the normal model. It shows what
accuracy could be lost, not how fast or accurate a real INT8 export would be.

**What this means**
- **FP16** gives the same accuracy (one picture differs) and is about 25 to 30% faster. It is worth
  turning on. The model files are already stored in 16 bits, so they do not get smaller.
- **INT8** changes how sure the models are, so the thresholds stop fitting. The worst case is the
  seatbelt: a belt is "seen" on 7 of 28 pictures without one, so missing belts would go unnoticed.
  "Better" numbers such as phone 24/38 come from the same shift, not from a smarter model. INT8
  would need a real export and new thresholds, and is useful mainly on a small device in a car.

The app has **not** been changed: it still runs FP32.
