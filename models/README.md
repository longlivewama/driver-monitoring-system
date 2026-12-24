# Models

The three `.pt` weight files are not in the repository.
[Download them from Google Drive](https://drive.google.com/drive/folders/1m_CDNmcMhtl82JzfTrHkCIH42u2JIMHq) and put them in this folder.

| File | What it is | Used for | License |
|---|---|---|---|
| `last.pt` | YOLO11s trained for this project on 8 classes (`classes.yaml`) | seatbelt, closed eyes | AGPL-3.0 |
| `behaviour_v3.pt` | YOLO11s trained with `tools/colab_train_behaviour.py` | smoking | AGPL-3.0 |
| `coco_yolo11s.pt` | the ready-made YOLO11s from Ultralytics | driver, phone, drink | AGPL-3.0 |
| `face_landmarker.task` | Google MediaPipe Face Landmarker | head direction, eyelids | Apache-2.0 |

`last.pt` was trained on
[driver-monitoring-system](https://universe.roboflow.com/driver-monitoring-system-woxvc/driver-monitoring-system-v0mei/dataset/11)
(Roboflow Universe, CC BY 4.0). It holds only the network, without the training state, so
training cannot be continued from it.

`behaviour_v3.pt` was trained on three Roboflow Universe datasets, all CC BY 4.0:
[mobile-detection](https://universe.roboflow.com/asu-b6mtv/mobile-detection-l2iov),
[seatbelt](https://universe.roboflow.com/driver-bwxvj/seatbelt-s3wpw) and
[abnormal-driver-behaviour](https://universe.roboflow.com/university-exrks/abnormal-driver-behaviour).
Its "eating" class is not usable: some seatbelts were labelled as eating by mistake. The script in
`tools/` has that fixed, but the corrected training was never finished.
