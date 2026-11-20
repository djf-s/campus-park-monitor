import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase, override_settings
from django.urls import reverse

from .models import HelmetViolation, MonitorCamera, ParkingLot, RecognitionEvent, TrafficFlowStat


class MonitorWorkflowTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.admin = get_user_model().objects.create_user(username='monitor-admin', role='admin')
        cls.operator = get_user_model().objects.create_user(username='monitor-operator')
        cls.camera = MonitorCamera.objects.create(
            name='北门', source_type='rtsp', source_address='rtsp://user:secret@camera.local/live',
        )
        cls.inactive = MonitorCamera.objects.create(name='已停用', is_active=False)
        cls.lot = ParkingLot.objects.create(name='一号停车场', total_capacity=10, current_count=3)

    def setUp(self):
        sandbox = Path(self.enterContext(TemporaryDirectory()))
        self.spool = sandbox / 'spool'
        self.enterContext(override_settings(VIDEO_SPOOL_DIR=self.spool, MEDIA_ROOT=sandbox / 'media'))
        self.enterContext(patch('recognition.views.processors', {}))
        self.client.force_login(self.admin)

    def _post(self, route, data):
        return self.client.post(reverse(route), json.dumps(data), content_type='application/json')

    @staticmethod
    def _processor(person, vehicle):
        return Mock(source='stream', last_detections=[], current_video_time=1.1, duration=2.0,
                    session_flow_stats={'person': person, 'vehicle': vehicle})

    def test_live_totals_only_include_active_devices_and_do_not_expose_addresses(self):
        from .views import processors
        proc = processors[self.camera.pk] = self._processor(2, 3)
        processors[self.inactive.pk] = self._processor(100, 100)
        processors['private-task'] = self._processor(200, 200)
        proc.last_detections = [
            {'kind': 'plate', 'label': '京A12345', 'plate': '京A12345', 'confidence': 0.83},
            {'kind': 'helmet', 'label': '未戴头盔', 'confidence': None},
            {'kind': 'flow', 'label': '行人', 'confidence': 0.7},
        ]
        response = self.client.get(reverse('monitor_live_api'))
        data = response.json()
        self.assertEqual(data['totals'], {'person': 2, 'vehicle': 3})
        self.assertEqual(data['parking_stats'][0]['percent'], 30)
        self.assertEqual(list(data['cameras']), [str(self.camera.pk)])
        self.assertEqual([event['kind'] for event in data['events']], ['plate', 'helmet', 'flow'])
        self.assertIsNone(data['events'][1]['confidence'])
        self.assertNotIn(b'rtsp://', response.content)

    def test_live_helmet_alarm_only_uses_unreviewed_device_violations(self):
        violation = HelmetViolation.objects.create(camera=self.camera, confidence=0.84)
        HelmetViolation.objects.create(camera=self.camera, confidence=0.9, is_correct=False)
        HelmetViolation.objects.create(camera=self.inactive, confidence=0.9)
        HelmetViolation.objects.create(confidence=0.88)
        alarms = self.client.get(reverse('monitor_live_api')).json()['alarms']
        self.assertEqual([(item['id'], item['type']) for item in alarms], [(f'helmet:{violation.pk}', 'helmet')])

    def test_stop_retains_device_events_and_statistics(self):
        from django.utils import timezone
        from .views import processors
        proc = processors[self.camera.pk] = self._processor(2, 3)
        event = RecognitionEvent.objects.create(camera=self.camera, plate_number='京A12345', confidence=0.9)
        stats = TrafficFlowStat.objects.create(
            camera=self.camera, start_time=timezone.now(), end_time=timezone.now(),
            person_count=2, vehicle_count=3,
        )

        self.client.force_login(self.operator)
        self.assertEqual(self._post('stop_camera_api', {'camera_id': self.camera.pk}).status_code, 403)
        self.client.force_login(self.admin)
        self.assertEqual(self._post('stop_camera_api', {'camera_id': self.camera.pk}).status_code, 200)

        self.camera.refresh_from_db()
        self.assertFalse(self.camera.is_active)
        proc.stop.assert_called_once()
        self.assertNotIn(self.camera.pk, processors)
        self.assertEqual(RecognitionEvent.objects.get(pk=event.pk).camera_id, self.camera.pk)
        self.assertEqual(TrafficFlowStat.objects.get(pk=stats.pk).camera_id, self.camera.pk)
        self.assertEqual(self.client.get(reverse('video_feed', args=[self.camera.pk])).status_code, 404)

    def test_manual_connect_reuses_disabled_matching_device(self):
        result = self._post('connect_manual_source', {'source': '3', 'parking_lot_id': self.lot.pk, 'role': 'entry'})
        self.assertEqual(result.status_code, 200)
        pk = result.json()['camera_id']
        self.assertEqual(self._post('stop_camera_api', {'camera_id': pk}).status_code, 200)
        retry = self._post('connect_manual_source', {'source': '3', 'parking_lot_id': self.lot.pk, 'role': 'entry'})
        self.assertEqual(retry.json()['camera_id'], pk)
        self.assertTrue(MonitorCamera.objects.get(pk=pk, parking_lot=self.lot, role='entry').is_active)

    def test_video_task_does_not_leak_to_another_session_or_get_stopped_by_get(self):
        from .views import processors
        with patch('recognition.views.cv2.VideoCapture') as capture:
            capture.return_value.read.return_value = (True, None)
            response = self.client.post(reverse('upload_video'), {
                'video': SimpleUploadedFile('clip.avi', b'demo', 'video/avi'),
            })
        self.assertEqual(response.status_code, 200)
        task = response.context['video_task_id']
        file = self.spool / f'{task}.avi'
        self.assertTrue(file.exists())
        self.assertTrue(self.client.get(reverse('task_status_api', args=[task])).json()['first_frame_ok'])
        processors[task] = self._processor(2, 3)
        self.assertEqual(self.client.get(reverse('upload_center')).status_code, 200)
        self.assertEqual(self.client.get(reverse('monitor') + '?mode=helmet').status_code, 200)
        self.assertIn(task, processors)
        self.assertEqual(self.client.get(reverse('task_detections_api', args=[task])).json()['people_count'], 2)
        other = Client()
        other.force_login(self.admin)
        self.assertEqual(other.get(reverse('task_status_api', args=[task])).status_code, 404)
        self.assertEqual(other.get(reverse('video_feed_task', args=[task])).status_code, 404)
        self.assertEqual(self._post('stop_camera_api', {'camera_id': task}).status_code, 200)
        self.assertFalse(file.exists())

    def test_cleanup_requires_post_and_csrf_and_protects_recycled_video(self):
        import os
        from .views import processors
        self.spool.mkdir()
        orphan = self.spool / 'orphan.mp4'
        device_file = self.spool / 'device.mp4'
        active_file = self.spool / 'active.mp4'
        for file in (orphan, device_file, active_file):
            file.write_bytes(b'video')
            os.utime(file, (100, 100))
        MonitorCamera.objects.create(
            name='回收站设备', source_type='file', source_address=str(device_file), is_deleted=True,
        )
        proc = processors['active'] = self._processor(0, 0)
        proc.source = str(active_file)
        url = reverse('clean_video_cache')
        strict = Client(enforce_csrf_checks=True)
        strict.force_login(self.admin)
        self.assertEqual(strict.post(url).status_code, 403)
        self.assertEqual(self.client.get(url).status_code, 405)
        self.assertEqual(self.client.post(url).status_code, 302)
        self.assertFalse(orphan.exists())
        self.assertTrue(device_file.exists())
        self.assertTrue(active_file.exists())

    def test_unified_image_shows_real_confidence_and_has_one_inference_path(self):
        import cv2
        import numpy as np
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        _, buffer = cv2.imencode('.png', image)
        detections = [
            {'kind': 'plate', 'label': '京A12345', 'confidence': 0.71},
            {'kind': 'helmet', 'label': '未戴头盔', 'confidence': None},
            {'kind': 'flow', 'label': '行人', 'class_id': 0, 'confidence': 0.6},
            {'kind': 'flow', 'label': '汽车', 'class_id': 2, 'confidence': 0.9},
        ]
        with patch('recognition.views.VideoProcessor') as processor:
            analyze = processor.return_value.detect_unified
            analyze.return_value = image, detections
            result = self.client.post(reverse('upload_image'), {
                'image': SimpleUploadedFile('frame.png', buffer.tobytes(), 'image/png'),
            })
        analyze.assert_called_once()
        self.assertTrue(analyze.call_args.kwargs['still'])
        self.assertEqual([row['kind'] for row in result.context['results']], ['plate', 'helmet', 'flow', 'flow'])
        self.assertEqual(result.context['results'][0]['confidence'], 0.71)
        self.assertIsNone(result.context['results'][1]['confidence'])
        self.assertEqual((result.context['people_count'], result.context['vehicle_count']), (1, 1))
