from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from .core.aerial import AerialDetector, overhead_candidate
from .core.iou_tracker import distinct_vehicles
from .core.video_processor import VideoProcessor
from .core.plate_detection import detect_regions, read_plate


class RecognitionQualityTests(TestCase):
    def test_only_plate_classes_go_to_ocr(self):
        rows = torch.zeros((4, 14))
        rows[:, :4] = torch.tensor([[0, 0, 80, 70], [5, 5, 55, 20], [2, 3, 6, 8], [4, 9, 4, 9]])
        rows[:, 13] = torch.tensor([2, 0, 1, 0])
        with patch('recognition.core.plate_detection.non_max_suppression_face', return_value=[rows]):
            plates, cars = detect_regions(np.zeros((640, 640, 3), np.uint8), 'cpu', lambda x: [None])
        self.assertEqual(cars, [[0, 0, 80, 70]])
        self.assertEqual([box for box, _ in plates], [[5, 5, 55, 20], [2, 3, 6, 8]])

    def test_boundary_crop_fallback_and_invalid_number(self):
        img = np.zeros((20, 50, 3), np.uint8)
        with patch('recognition.core.plate_detection.get_plate_result',
                   side_effect=['A', '京A12345', '京', '123']) as ocr:
            self.assertEqual(read_plate(img, [0, 0, 40, 15], 'cpu', None), '京A12345')
            self.assertEqual([call.args[0].shape[:2] for call in ocr.call_args_list], [(16, 42), (15, 40)])
            self.assertIsNone(read_plate(img, [0, 0, 40, 15], 'cpu', None))

    def test_cross_class_duplicate_suppression_keeps_person_and_adjacent_car(self):
        car = dict(class_id=2, confidence=0.42, box=[20, 15, 80, 90])
        bus = dict(car, class_id=5, confidence=0.418, box=[21, 14, 80, 91])
        person = dict(car, class_id=0)
        other = dict(car, box=[40, 16, 100, 91])
        self.assertEqual(distinct_vehicles([bus, car, person, other]), [car, person, other])

    def test_reacquired_track_does_not_imply_reverse_crossing(self):
        v = VideoProcessor.__new__(VideoProcessor)
        v.track_class_history, v.track_side_status, v.processed_ids = {}, {}, set()
        v.count_lines, v.line_counts = [[0, 50, 100, 50]], [dict(up=0, down=0)]
        for v.flow_frame_number, y in [(1, 10), (2, 60), (62, 10)]:
            v._record_flow_track(4, 2, [0, y, 30, y + 10])
        self.assertEqual(v.line_counts, [dict(up=0, down=1)])

    def test_aerial_fallback_skips_street_views_and_sparse_hits(self):
        image = np.zeros((720, 1280, 3), np.uint8)
        for obj in [dict(class_id=0, box=[1, 1, 9, 18]), dict(class_id=2, box=[50, 50, 600, 400])]:
            self.assertFalse(overhead_candidate(image.shape, [obj]))
        detector = AerialDetector('cpu')
        detector.model = Mock()
        detector.enabled = True
        detector.model.predict.return_value = [Mock(obb=[1, 2])]
        self.assertEqual(detector.detect(image, []), [])
        self.assertEqual(detector.model.predict.call_count, 3)
        detector.enabled = False
        self.assertEqual(detector.detect(image, []), [])
        self.assertEqual(detector.model.predict.call_count, 3)

    def test_aerial_frame_cannot_change_gate_or_traffic_counts(self):
        import threading
        v = VideoProcessor.__new__(VideoProcessor)
        v._inference_lock = threading.RLock()
        v.stopped, v.helmet_ready = False, False
        v.camera_id, v.flow_ready, v.flow_started_at = 1, True, None
        v.helmet_detector, v.flow_model, v.model_loader = Mock(), Mock(), Mock()
        v.model_loader.inference_lock = threading.Lock()
        v.model_loader.aerial.detect.return_value = [{'kind': 'aerial', 'polygon': [[1, 1]] * 4}]
        v.device, v.conf_thres, v.iou_thres = 'cpu', 0.25, 0.5
        v.detect_model, v._detect_flow = Mock(), Mock()
        v._get_parking_role_and_lot, v._save_detections = Mock(), Mock()
        with patch('recognition.core.video_processor.detect_coco_objects', return_value=[]), \
             patch('recognition.core.video_processor.detect_regions', return_value=([], [[0, 0, 30, 20]])):
            _, detections = v._run_unified(np.zeros((32, 32, 3), np.uint8), 1, still=False, draw=False)
        self.assertEqual(detections[0]['kind'], 'aerial')
        self.assertIsNone(v.flow_started_at)
        v._detect_flow.assert_not_called()
        v._get_parking_role_and_lot.assert_not_called()
