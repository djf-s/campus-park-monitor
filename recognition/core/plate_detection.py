"""Shared plate detection for private uploads and live cameras."""
import re

import numpy as np
import torch

from .plate_recognition.plate_rec import get_plate_result
from .utils.datasets import letterbox
from .utils.general import non_max_suppression_face, scale_coords


_PLATE = re.compile(r'[京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新学警港澳使领][A-HJ-NP-Z][A-HJ-NP-Z0-9]{5,6}')


def detect_regions(frame, device, detector, confidence=0.25, iou=0.5):
    """detect.pt returns two plate classes AND vehicle bodies."""
    pixels = letterbox(frame, new_shape=640)[0][:, :, ::-1].transpose(2, 0, 1)
    tensor = torch.from_numpy(np.ascontiguousarray(pixels)).to(device).float().unsqueeze(0) / 255.0
    rows = non_max_suppression_face(detector(tensor)[0], confidence, iou)[0]
    if len(rows):
        rows[:, :4] = scale_coords(tensor.shape[2:], rows[:, :4], frame.shape).round()
    plates, cars = [], []
    for row in rows.tolist():
        box = list(map(int, row[:4]))
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        if row[13] in (0, 1):
            plates.append((box, row[4]))
        elif row[13] == 2:
            cars.append(box)
    return plates, cars


def read_plate(frame, box, device, recognizer):
    # Keep characters near the border. Retry the tight crop only if needed.
    x1, y1, x2, y2 = box
    for dx, dy in ((2, 1), (0, 0)):
        roi = frame[max(0, y1 - dy):y2 + dy, max(0, x1 - dx):x2 + dx]
        text = get_plate_result(roi, device, recognizer)
        if text and _PLATE.fullmatch(text):
            return text
    return None
