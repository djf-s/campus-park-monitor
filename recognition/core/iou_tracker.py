"""Weight-free IoU fallback when the optional appearance tracker is unavailable."""

import numpy as np


def calculate_iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1]),
    )
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / max(total, 1)

VEHICLE_TYPES = {2: 'car', 5: 'bus', 7: 'truck'}


def distinct_vehicles(objects):
    """COCO NMS runs per class. Do not track a van as both car and bus."""
    kept = []
    vehicles = []
    for obj in sorted(objects, key=lambda item: item['confidence'], reverse=True):
        if obj['class_id'] in VEHICLE_TYPES:
            if any(prev['class_id'] != obj['class_id'] and calculate_iou(prev['box'], obj['box']) >= 0.8
                   for prev in vehicles):
                continue
            vehicles.append(obj)
        kept.append(obj)
    return kept


class IoUTracker:
    def __init__(self, max_age=8, min_iou=0.3):
        self.max_age = max_age
        self.min_iou = min_iou
        self.next_id = 1
        self.tracks = {}

    def update(self, boxes_xywh, confidences, frame):
        boxes = [[x-w/2, y-h/2, x+w/2, y+h/2] for x, y, w, h in boxes_xywh.tolist()]
        self.tracks = {
            track_id: (box, age + 1)
            for track_id, (box, age) in self.tracks.items() if age < self.max_age
        }
        used = set()
        results = []
        for idx in sorted(range(len(boxes)), key=lambda i: float(confidences[i]), reverse=True):
            box = boxes[idx]
            matches = ((calculate_iou(box, previous), track_id)
                       for track_id, (previous, _) in self.tracks.items() if track_id not in used)
            iou, track_id = max(matches, default=(0, None))
            if iou < self.min_iou:
                track_id = self.next_id
                self.next_id += 1
            self.tracks[track_id] = (box, 0)
            used.add(track_id)
            results.append([*box, track_id])
        return np.asarray(results, dtype=np.int32).reshape(-1, 5)
