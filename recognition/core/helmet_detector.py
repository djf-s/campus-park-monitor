import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

try:
    from ultralytics import YOLO
    _ULTRALYTICS_AVAILABLE = True
    _ULTRALYTICS_IMPORT_ERROR = None
except Exception as e:
    YOLO = None
    _ULTRALYTICS_AVAILABLE = False
    _ULTRALYTICS_IMPORT_ERROR = str(e)


CORE_DIR = Path(__file__).resolve().parent
if str(CORE_DIR) not in sys.path:
    sys.path.append(str(CORE_DIR))

from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import non_max_suppression, scale_coords


class HelmetDetector:
    def __init__(self, helmet_weights=None, person_bike_weights=None, cuda=True):
        self.cuda = cuda and torch.cuda.is_available()
        self.device = torch.device('cuda' if self.cuda else 'cpu')

        self.tracking_confidence = 0.35
        self.person_confidence = 0.35
        self.bike_confidence = 0.35
        self.helmet_confidence = 0.35
        self.iou_thres = 0.5
        
        # Increase input size for better small object detection (e.g., helmets at distance)
        self.img_size = 1280

        self.person_bike_weights = person_bike_weights or str(CORE_DIR / 'weights' / 'yolov5s.pt')
        self.helmet_weights = helmet_weights or str(CORE_DIR / 'weights' / 'best_260424_0028.pt')

        self.person_bike_model = None
        self.helmet_model = None

        self.initialized = False
        self.init_error = None

        try:
            if not _ULTRALYTICS_AVAILABLE:
                raise RuntimeError(f"ultralytics not available: {_ULTRALYTICS_IMPORT_ERROR}")
            self._ensure_helmet_weights()
            self._init_models()
            self.initialized = True
        except Exception as e:
            self.init_error = str(e)

    def _ensure_helmet_weights(self):
        dst = Path(self.helmet_weights)
        if dst.exists():
            return

        candidates = []
        try:
            candidates.append(CORE_DIR.parents[2] / 'BikeHelmetDetection-main' / 'BikeHelmetDetection-main' / 'models' / 'best_260424_0028.pt')
        except Exception:
            pass

        for src in candidates:
            if src and Path(src).exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(str(src), str(dst))
                return

        raise FileNotFoundError(f"Helmet weights not found: {dst}")

    def _init_models(self):
        self.person_bike_model = attempt_load(self.person_bike_weights, map_location=self.device)
        self.person_bike_model.eval()
        if self.cuda:
            self.person_bike_model = self.person_bike_model.to(self.device)

        self.helmet_model = YOLO(self.helmet_weights)

    def detect(self, image_bgr):
        if not self.initialized:
            return []

        if isinstance(image_bgr, Image.Image):
            image_bgr = cv2.cvtColor(np.array(image_bgr), cv2.COLOR_RGB2BGR)

        h, w = image_bgr.shape[:2]
        persons, bikes = self._detect_person_bike(image_bgr)
        helmets = self._detect_with_helmet(image_bgr)

        results = []
        used_bike_idx = set()

        persons = sorted(persons, key=lambda x: x['conf'], reverse=True)
        bikes = sorted(bikes, key=lambda x: x['conf'], reverse=True)
        helmets = sorted(helmets, key=lambda x: x['conf'], reverse=True)

        for person in persons[:10]:
            bike = None
            for i, b in enumerate(bikes):
                if i in used_bike_idx:
                    continue
                if b['conf'] < self.bike_confidence:
                    continue
                # Relaxed matching: Intersection > 0 instead of center containment
                if self._bboxes_intersect(person['bbox'], b['bbox']):
                    bike = b
                    used_bike_idx.add(i)
                    break

            helmet = None
            for hel in helmets:
                # Check for helmet overlap with person's upper body/head area
                if hel['conf'] < self.helmet_confidence:
                    continue
                if self._bbox_contains_center(person['bbox'], hel['bbox']):
                    helmet = hel
                    break
            
            # Logic Update:
            # 1. If Bike found -> Use existing logic (Person + Bike association)
            # 2. If Bike NOT found -> Check if Person has a clear Helmet detection (wearing or not)
            #    This catches cases where the bike is occluded (e.g. windshields) but the person/helmet is clear.
            
            if bike is None:
                # STRICT MODE (User Request): 
                # Only detect if BOTH Person and Bike are present.
                # If no bike is found, ignore this person completely.
                continue
                
                # Previous Fallback Logic (Disabled):
                # if helmet is None:
                #    continue 
                # ...
                # results.append(...)
                # continue

            # Original Logic for when Bike is found
            # ... re-check helmet specifically for 'wearing_helmet' preference if needed, 
            # but we already found the best matching helmet above.
            
            if helmet is not None:
                if helmet['status'] == 'wearing_helmet':
                    # STRICT MODE: Only classify as Green if confidence is high (>0.50)
                    # Relaxed from 0.64 to 0.50 to ensure results show up more definitively.
                    if helmet['conf'] > 0.50:
                        bbox = self._combine_bboxes(person['bbox'], bike['bbox'], helmet['bbox'], padding=3, w=w, h=h)
                        score = float(np.mean([person['conf'], bike['conf'], helmet['conf']]))
                        results.append({'box': list(bbox), 'status': 'wearing_helmet', 'score': score})
                    else:
                        # Confidence too low -> Unknown
                        bbox = self._combine_bboxes(person['bbox'], bike['bbox'], padding=3, w=w, h=h)
                        score = float(np.mean([person['conf'], bike['conf']]))
                        results.append({'box': list(bbox), 'status': 'unknown', 'score': score})
                        
                elif helmet['status'] == 'no_helmet':
                    # Case: Found bike AND found NO helmet
                    # STRICT MODE: Require confidence > 0.45 to accuse violation (Red)
                    # Relaxed from 0.60 to 0.45 to catch more violations.
                    if helmet['conf'] > 0.45:
                        bbox = self._combine_bboxes(person['bbox'], bike['bbox'], helmet['bbox'], padding=3, w=w, h=h)
                        score = float(np.mean([person['conf'], bike['conf'], helmet['conf']]))
                        results.append({'box': list(bbox), 'status': 'no_helmet', 'score': score})
                    else:
                        # Confidence too low -> Unknown
                        bbox = self._combine_bboxes(person['bbox'], bike['bbox'], padding=3, w=w, h=h)
                        score = float(np.mean([person['conf'], bike['conf']]))
                        results.append({'box': list(bbox), 'status': 'unknown', 'score': score})
            else:
                # Case: Found bike BUT NO clear head status (neither helmet nor no_helmet detected)
                # Assume Unknown (Yellow) instead of Violation (Red) to reduce false positives
                bbox = self._combine_bboxes(person['bbox'], bike['bbox'], padding=3, w=w, h=h)
                score = float(np.mean([person['conf'], bike['conf']]))
                results.append({'box': list(bbox), 'status': 'unknown', 'score': score})

        return results

    def _detect_person_bike(self, image_bgr):
        img_size = self.img_size
        img = letterbox(image_bgr, new_shape=img_size)[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img).to(self.device).float()
        img /= 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        with torch.no_grad():
            pred = self.person_bike_model(img)[0]
            # Class 0: Person, 1: Bicycle, 3: Motorcycle
            pred = non_max_suppression(pred, self.tracking_confidence, self.iou_thres, classes=[0, 1, 3], multi_label=False)

        persons = []
        bikes = []

        for det in pred:
            if len(det) == 0:
                continue
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], image_bgr.shape).round()
            for *xyxy, conf, cls in det:
                cls_i = int(cls)
                conf_f = float(conf)
                x1, y1, x2, y2 = map(int, xyxy)
                item = {'bbox': (x1, y1, x2, y2), 'conf': conf_f}
                if cls_i == 0 and conf_f >= self.person_confidence:
                    persons.append(item)
                elif cls_i in [1, 3]: # Bicycle or Motorcycle
                    bikes.append(item)

        return persons, bikes

    def _detect_with_helmet(self, image_bgr):
        device = 0 if self.cuda else 'cpu'
        res = self.helmet_model.predict(image_bgr, imgsz=self.img_size, conf=self.tracking_confidence, iou=self.iou_thres, verbose=False, device=device)
        results = []

        with_idx, without_idx = self._find_helmet_class_indices()

        for r in res:
            boxes = getattr(r, 'boxes', None)
            if boxes is None:
                continue
            xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, 'cpu') else np.array(boxes.xyxy)
            conf = boxes.conf.cpu().numpy() if hasattr(boxes.conf, 'cpu') else np.array(boxes.conf)
            cls = boxes.cls.cpu().numpy() if hasattr(boxes.cls, 'cpu') else np.array(boxes.cls)
            for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
                k = int(k)
                status = None
                if k == with_idx:
                    status = 'wearing_helmet'
                elif k == without_idx:
                    status = 'no_helmet'
                
                if status:
                    results.append({
                        'bbox': (int(x1), int(y1), int(x2), int(y2)), 
                        'conf': float(c),
                        'status': status
                    })

        return results

    def _find_helmet_class_indices(self):
        # Default fallback
        with_idx = 1
        without_idx = 0
        
        names = getattr(self.helmet_model, 'names', None)
        if isinstance(names, dict):
            for k, v in names.items():
                s = str(v).lower().replace('_', ' ').strip()
                if 'without' in s and 'helmet' in s:
                    without_idx = int(k)
                elif 'with' in s and 'helmet' in s:
                    with_idx = int(k)
        elif isinstance(names, (list, tuple)):
            for i, v in enumerate(names):
                s = str(v).lower().replace('_', ' ').strip()
                if 'without' in s and 'helmet' in s:
                    without_idx = int(i)
                elif 'with' in s and 'helmet' in s:
                    with_idx = int(i)
        
        return with_idx, without_idx

    def _bbox_contains_center(self, outer, inner):
        x1, y1, x2, y2 = outer
        cx, cy = self._bbox_center(inner)
        return (x1 < cx < x2) and (y1 < cy < y2)

    def _bbox_center(self, bbox):
        x1, y1, x2, y2 = bbox
        return (int((x1 + x2) / 2), int((y1 + y2) / 2))

    def _bboxes_intersect(self, box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        return (x2 > x1) and (y2 > y1)

    def _combine_bboxes(self, *bboxes, padding=0, w=None, h=None):
        x1 = min(b[0] for b in bboxes) - padding
        y1 = min(b[1] for b in bboxes) - padding
        x2 = max(b[2] for b in bboxes) + padding
        y2 = max(b[3] for b in bboxes) + padding
        if w is not None:
            x1 = max(0, min(x1, w))
            x2 = max(0, min(x2, w))
        if h is not None:
            y1 = max(0, min(y1, h))
            y2 = max(0, min(y2, h))
        return (int(x1), int(y1), int(x2), int(y2))
