"""What would quantization do to the three YOLO models?

Usage: python tools/check_quantization.py fp32     the app as it is
       python tools/check_quantization.py fp16     16-bit, a real way to run the models
       python tools/check_quantization.py int8w    weights rounded to 8 bits (simulated)
       python tools/check_quantization.py int8     weights and layer outputs rounded to 8 bits (simulated)
       python tools/check_quantization.py speed    time per frame, fp32 against fp16

Accuracy is counted on the hand-labelled frames of tools/score.py, through the app's own
detector and thresholds. The two int8 modes round the numbers inside the normal model: they show
what accuracy could be lost, not how fast a real int8 export would be. A real export can also
behave a little differently. MediaPipe is not changed.
"""
import glob
import os
import statistics
import sys
import time

import cv2
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
from dms.vision import rules  # noqa: E402
from dms.vision.detector import Detector  # noqa: E402
from score import frames  # noqa: E402

# behaviour: (name in tools/score.py labels, name in the detector, threshold)
BEHAVIOURS = [("phone", "phone", rules.PHONE), ("drinking", "drink", rules.DRINK), ("smoking", "smoking", rules.SMOKING),
              ("seatbelt", "seatbelt", rules.BELT), ("drowsy", "eyes closed", rules.EYES)]


def some_frames(per_clip=4):
    """Frames from clips that are not labelled, to find the usual range of each layer."""
    for path in sorted(glob.glob(os.path.join(ROOT, "test_videos/rejected/*.mp4"))):
        cap = cv2.VideoCapture(path)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for i in range(per_clip):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(count * (i + 0.5) / per_clip))
            ok, frame = cap.read()
            if ok:
                yield frame


def networks(detector):
    # ultralytics runs its own copy of each network, made at the first prediction
    return [m.predictor.model.backend.model for m in (detector.coco, detector.base, detector.behaviour)]


def round_weights(network):
    for name, m in network.named_modules():
        if isinstance(m, torch.nn.Conv2d) and "dfl" not in name:  # dfl is fixed arithmetic, not learned
            scale = m.weight.data.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8) / 127
            m.weight.data = (m.weight.data / scale).round() * scale  # one scale for each channel


def round_outputs(network, ranges):
    """Watch the range of every layer output first; after ranges['on'] is set, round to 256 steps."""
    from ultralytics.nn.modules.conv import Conv

    def hook(module, _, out):
        low, high = ranges.get(module, (out.min(), out.max()))
        if not ranges.get("on"):
            ranges[module] = (torch.minimum(low, out.min()), torch.maximum(high, out.max()))
            return None
        scale = (high - low).clamp(min=1e-8) / 255
        return ((out - low) / scale).round().clamp(0, 255) * scale + low

    inside = {m.conv for m in network.modules() if isinstance(m, Conv)}
    for name, m in network.named_modules():
        if isinstance(m, Conv) or (isinstance(m, torch.nn.Conv2d) and m not in inside and "dfl" not in name):
            m.register_forward_hook(hook)


def prepare(mode):
    detector = Detector()
    first = next(some_frames())
    detector.look(first)  # the first look joins layers together; change the numbers only after that
    before = detector.look(first).hits
    if mode == "fp16":
        for model in (detector.coco, detector.base, detector.behaviour):
            model.overrides["quantize"] = 16
            model.predictor = None
    if mode.startswith("int8"):
        for network in networks(detector):
            round_weights(network)
    if mode == "int8":
        ranges = {}
        for network in networks(detector):
            round_outputs(network, ranges)
        for frame in some_frames():
            detector.look(frame)
        ranges["on"] = True
    if mode.startswith("int8"):
        assert detector.look(first).hits != before, "the rounding did not reach the model"
    if mode == "fp16":
        detector.look(first)
        assert detector.coco.predictor.model.fp16, "the model is not running in 16-bit"
    return detector


def accuracy(mode):
    detector = prepare(mode)
    found = {name: [0, 0, 0, 0] for name, _, _ in BEHAVIOURS}  # found, visible, false alarms, not visible
    for _, second, frame, truth in frames():
        seen = detector.look(frame, second)
        for name, label, threshold in BEHAVIOURS:
            if truth[name] is None:
                continue
            row, hit = found[name], seen.best(label) >= threshold
            row[1 if truth[name] else 3] += 1
            row[0 if truth[name] else 2] += hit
    print(mode.ljust(6) + "  ".join(f"{name} {a}/{b} found, {c}/{d} false" for name, (a, b, c, d) in found.items()))


def speed():
    pictures = [frame for _, _, frame, _ in frames()][::6]
    for mode in ("fp32", "fp16"):
        detector = prepare(mode)
        times = []
        for frame in pictures:
            start = time.perf_counter()
            detector.look(frame)
            times.append(time.perf_counter() - start)
        print(f"{mode}: {statistics.median(times[5:]) * 1000:.0f} ms per frame on {detector.device}, {len(pictures)} frames")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "fp32"
    if mode not in ("fp32", "fp16", "int8w", "int8", "speed"):
        sys.exit(__doc__)
    speed() if mode == "speed" else accuracy(mode)
