"""Optional local aerial vehicle boxes. These are observations, never gate crossings."""
import hashlib
import logging
from pathlib import Path

import cv2
import numpy as np

from .iou_tracker import VEHICLE_TYPES

logger = logging.getLogger(__name__)
WEIGHTS = Path(__file__).parent / 'weights' / 'yolo11n-obb.pt'
SHA256 = 'b62898ebf38940ca4df323863e45ee9d84a1a46d5d11ebdde529fb33aa9f3a32'


def overhead_candidate(shape, objects):
    # Avoid extra inference on street views, riders and pedestrians.
    max_area = shape[0] * shape[1] * 0.02
    for obj in objects:
        x1, y1, x2, y2 = obj['box']
        if obj['class_id'] not in VEHICLE_TYPES or (x2 - x1) * (y2 - y1) > max_area:
            return False
    return True


class AerialDetector:
    """Called under the shared inference lock, once per eligible frame."""
    def __init__(self, device):
        self.device = device
        self.model = None
        self.enabled = WEIGHTS.is_file()
        if not self.enabled:
            logger.warning('Optional aerial vehicle weights are missing: %s', WEIGHTS)

    def detect(self, frame, objects):
        if not self.enabled or not overhead_candidate(frame.shape, objects):
            return []
        try:
            if self.model is None:
                from ultralytics import YOLO
                if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA256:
                    raise ValueError('Unexpected aerial model digest')
                self.model = YOLO(str(WEIGHTS))
            # Smaller inputs help when a few cars fill the whole view.
            for size in (640, 384, 224):
                result = self.model.predict(frame, imgsz=size, conf=0.5, classes=[9, 10],
                                            device=self.device, verbose=False)[0].obb
                if len(result) >= max(3, len(objects)):
                    return [
                        {'kind': 'aerial', 'polygon': points, 'confidence': score}
                        for points, score in zip(result.xyxyxyxy.int().tolist(), result.conf.tolist())
                    ]
        except Exception:
            self.enabled = False
            logger.exception('Disabling optional aerial model. Normal recognition remains active.')
        return []


def draw_aerial(canvas, observations):
    if observations:
        cv2.polylines(canvas, [np.int32(item['polygon']) for item in observations], True,
                      (0, 215, 255), max(2, canvas.shape[1] // 600), cv2.LINE_AA)
