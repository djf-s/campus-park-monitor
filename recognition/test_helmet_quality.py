from unittest import TestCase

import numpy as np

from .core.helmet_detector import HelmetDetector


class HelmetQualityTests(TestCase):
    def setUp(self):
        detector = self.detector = HelmetDetector.__new__(HelmetDetector)
        detector.initialized = True
        detector.person_confidence = detector.bike_confidence = detector.helmet_confidence = 0.35
        self.frame = np.zeros((800, 1800, 3), dtype=np.uint8)
        # Front-facing scooter with a partially obscured bike (未带头盔3).
        self.person = dict(class_id=0, box=[1606, 499, 1732, 724], confidence=0.73)
        self.bike = dict(class_id=3, box=[1612, 577, 1727, 749], confidence=0.27)
        self.head = dict(bbox=[1645, 497, 1689, 548], status='no_helmet', conf=0.56)
        self.heads = [self.head]
        detector._detect_with_helmet = lambda image: self.heads

    def statuses(self, *bikes):
        results = self.detector.detect(self.frame, [self.person, *bikes])
        return [result['status'] for result in results]

    def test_aligned_weak_bike_with_clear_head(self):
        self.assertEqual(self.statuses(self.bike), ['no_helmet'])
        self.head['status'] = 'wearing_helmet'
        self.assertEqual(self.statuses(self.bike), ['wearing_helmet'])

    def test_missing_or_adjacent_bike(self):
        self.assertEqual(self.statuses(), [])
        self.assertEqual(self.statuses(dict(self.bike, confidence=0.24)), [])
        self.assertEqual(self.statuses(dict(self.bike, box=[1700, 580, 1790, 750])), [])

    def test_weak_bike_requires_reliable_person_and_head(self):
        self.assertEqual(self.statuses(dict(self.bike, box=[1612, 500, 1727, 620])), [])
        self.person['confidence'] = 0.48
        self.assertEqual(self.statuses(self.bike), [])
        self.person['confidence'] = 0.73
        self.head['conf'] = 0.45
        self.assertEqual(self.statuses(self.bike), [])
        self.head.update(conf=0.8, bbox=[1645, 615, 1689, 660])
        self.assertEqual(self.statuses(self.bike), [])

    def test_missing_head_preserves_unknown_only_for_strong_bike(self):
        self.heads.clear()
        self.assertEqual(self.statuses(self.bike), [])
        self.assertEqual(self.statuses(dict(self.bike, confidence=0.7)), ['unknown'])
