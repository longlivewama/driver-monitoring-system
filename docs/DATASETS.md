# Datasets and training

Every dataset this project used, what was trained on it, and how far the training got.

| Model | Trained by | Data | Used in the app for |
|---|---|---|---|
| `last.pt` | us, on Google Colab | dataset 1 | seatbelt, closed eyes |
| `behaviour_v3.pt` | us, on Google Colab | datasets 2, 3, 4 | smoking |
| `coco_yolo11s.pt` | Ultralytics (ready made) | COCO | driver, phone, drink |
| `face_landmarker.task` | Google (ready made) | Google's own data | head direction, eyelids |

## Dataset 1: Driver Monitoring System, version 11
[Roboflow Universe](https://universe.roboflow.com/driver-monitoring-system-woxvc/driver-monitoring-system-v0mei/dataset/11),
license CC BY 4.0.

- **8 classes:** Distracted, Drinking, Drowsy, Eating, PhoneUse, SafeDriving, Seatbelt, Smoking
- **Size:** 13,693 original images, 33,069 after augmentation
- **Split:** 29,064 train, 2,053 validation, 1,952 test
- **Preparation:** turned upright, stretched to 640x640
- **Augmentation:** 3 copies of each training image: mirrored, grey (15%), noise (up to 0.89% of pixels)

## Datasets 2, 3 and 4: for the second model
All from Roboflow Universe, all CC BY 4.0.

| # | Dataset | Version | Images kept |
|---|---|---|---|
| 2 | [mobile-detection](https://universe.roboflow.com/asu-b6mtv/mobile-detection-l2iov) | 7 | 2,633 |
| 3 | [seatbelt](https://universe.roboflow.com/driver-bwxvj/seatbelt-s3wpw) | 1 | 3,547 |
| 4 | [abnormal-driver-behaviour](https://universe.roboflow.com/university-exrks/abnormal-driver-behaviour) | 10 | 390 |

`tools/colab_train_behaviour.py` joins them: it keeps 4 classes (phone, smoking, drinking, eating),
drops augmented copies and duplicate images, and makes some images grey to imitate night cameras.
The final training set had 5,936 images. "Images kept" comes from a later, corrected build with
the same versions, so it can differ a little from what this model saw.

## COCO (not trained by us)
The standard public dataset behind the ready-made YOLO11s: about 118,000 training images of
80 everyday things. We use four of its classes: person, cell phone, cup, bottle.

## Training: what happened, in order

| Run | Model | Settings | Stopped at | Result |
|---|---|---|---|---|
| 1 | `last.pt`: YOLO11s on dataset 1 | batch 16, 640 px, MuSGD | epoch 18 of 50 | validation mAP50 0.933 |
| 2 | second model, first try | datasets 2, 3, 4, newest versions | epoch 18 | thrown away: pictures were grey and rotated |
| 3 | `behaviour_v3.pt` | batch 32, 640 px, AdamW | 40 of 40 (best: 35), about 1 hour | validation mAP50 0.858 |
| 4 | corrected second model | same as run 3 | about epoch 17 | lost: the Colab session disconnected |

No training after run 4. The small `last.pt` here can still be a starting point for new training,
but run 1 cannot be resumed exactly without the full file with its training state.

### Run 1, epoch by epoch (validation)

| Epoch | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| 1 | 0.833 | 0.770 | 0.823 | 0.556 |
| 5 | 0.855 | 0.789 | 0.849 | 0.581 |
| 10 | 0.876 | 0.868 | 0.911 | 0.672 |
| 18 | 0.914 | 0.890 | 0.933 | 0.709 |

## Why a high score here did not mean good results in a car
`last.pt` scored 0.933 on its own validation pictures, but on real driving video it found the phone
in only 1 of 38 frames. The likely reason is that dataset 1 has narrow, repeated sources (product
photos of phones, webcam selfies, one test seat), and validation pictures look like the training
ones. That is why each behaviour is now taken from the model that measured best on real video.

Known fault in `behaviour_v3.pt`: the word "seatbelt" contains "eat", so some seatbelts were
labelled as eating. The script is fixed, but the corrected model was never finished. Eating is
switched off in the app.

## Test videos (ours, not used for training)
34 clips of drivers from YouTube and Pexels, kept on this computer only. 375 frames from 23 of them
were labelled by eye (`tools/score.py`):

| Behaviour | Frames with it | Frames without it |
|---|---|---|
| Phone | 38 | 320 |
| Smoking | 24 | 332 |
| Drink | 11 | 355 |
| Seatbelt worn | 209 | 28 |
| Closed eyes | 9 | 61 |
