import numpy as np
from django.test import SimpleTestCase

from .core.iou_tracker import IoUTracker


class IoUTrackerTests(SimpleTestCase):
    def test_preserves_id_during_motion_and_retires_it_after_gap(self):
        tracker = IoUTracker(max_age=2)
        def update(boxes):
            coords = np.asarray(boxes, dtype=float).reshape(-1, 4)
            return tracker.update(coords, [0.9] * len(boxes), None)
        first = update([[50, 50, 20, 30]])[0, -1]
        self.assertEqual(update([[54, 50, 20, 30]])[0, -1], first)
        self.assertEqual(update([]).shape, (0, 5))
        self.assertEqual(update([[56, 50, 20, 30]])[0, -1], first)
        for _ in range(3):
            update([])
        self.assertGreater(update([[56, 50, 20, 30]])[0, -1], first)

    def test_does_not_reuse_one_id_for_two_targets_in_a_frame(self):
        tracker = IoUTracker()
        tracker.update(np.array([[50, 50, 20, 30]]), [0.9], None)
        result = tracker.update(np.array([[50, 50, 20, 30], [51, 51, 20, 30]]), [0.9, 0.8], None)
        self.assertEqual(len(set(result[:, -1])), 2)
