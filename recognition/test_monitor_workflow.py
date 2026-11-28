import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.test import Client, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from .event_history import record_alarm, record_helmet
from .live_bridge import FRESH_SECONDS, LiveBridge, WorkerAlreadyRunning, camera_signature
from .models import AlarmEvent, EventStatus, EventType, HelmetViolation, MonitorCamera, ParkingLot, RecognitionEvent, TrafficFlowStat


class MonitorWorkflowTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.admin = get_user_model().objects.create_user(username='monitor-admin', role='admin')
        cls.operator = get_user_model().objects.create_user(username='monitor-operator')
        cls.camera = MonitorCamera.objects.create(
            name='北门', source_type='rtsp', source_address='rtsp://operator:private@camera.test/live',
        )
        MonitorCamera.objects.create(name='已停用', is_active=False)

    def setUp(self):
        sandbox = Path(self.enterContext(TemporaryDirectory()))
        self.spool = sandbox / 'spool'
        self.media = sandbox / 'media'
        self.enterContext(override_settings(VIDEO_SPOOL_DIR=self.spool, MEDIA_ROOT=self.media))
        self.enterContext(patch.dict(os.environ, LPR_LIVE_RUNTIME_DIR=str(sandbox / 'live')))
        self.bridge = LiveBridge()
        self.client.force_login(self.admin)

    def _publish(self, stamp=None, epoch='current'):
        stamp = time.time() if stamp is None else stamp
        signature = camera_signature(self.camera)
        self.bridge.publish_worker(epoch)
        self.bridge.publish_frame(self.camera.pk, epoch, signature, 'v1', stamp, b'raw', b'annotated')
        self.bridge.publish_state(self.camera.pk, epoch, signature, 'live', captured_at=stamp, version='v1')

    def test_home_redirects_to_live_monitor_with_existing_module_links(self):
        home = self.client.get(reverse('home'), follow=True)
        self.assertRedirects(home, reverse('monitor'))
        self.assertNotContains(home, '欢迎回来')
        self.assertContains(home, '数据报表')
        self.assertContains(home, '综合识别记录')
        self.assertContains(home, '系统管理')
        self.assertContains(home, reverse('monitor') + '?panel=plates')
        self.assertContains(home, reverse('monitor') + '?panel=flow')
        self.assertContains(home, reverse('monitor') + '?panel=helmet')
        self.assertContains(home, reverse('statistics') + '?mode=parking')
        for name, panel in [('monitor_flow', 'flow'), ('monitor_helmet', 'helmet')]:
            self.assertRedirects(self.client.get(reverse(name)), f"{reverse('monitor')}?panel={panel}")
        self.assertEqual(self.client.get(reverse('monitor'), {'mode': 'helmet'}).context['selected_panel'], '')
        self.assertEqual(self.client.get(reverse('monitor'), {'panel': 'helmet'}).context['selected_panel'], 'helmet')

    def test_quick_connect_registers_one_device_without_selecting_recognition(self):
        url = reverse('connect_manual_source')
        self.client.force_login(self.operator)
        self.assertEqual(self.client.post(url, {'source': '5'}, content_type='application/json').status_code, 403)
        self.client.force_login(self.admin)
        self.assertEqual(self.client.get(url).status_code, 405)
        self.assertEqual(self.client.post(url, {'source': 'not-a-source'}, content_type='application/json').status_code, 400)
        a = self.client.post(url, {'source': '05', 'mode': 'helmet'}, content_type='application/json')
        b = self.client.post(url, {'source': '5'}, content_type='application/json')
        self.assertEqual(a.status_code, 200)
        self.assertEqual(a.json()['camera_id'], b.json()['camera_id'])
        self.assertEqual(MonitorCamera.objects.get(pk=a.json()['camera_id']).source_type, 'webcam')
        self.assertFalse(self.bridge.worker())

    def test_fresh_frame_is_read_only_for_both_viewers(self):
        self._publish()
        snapshot = reverse('video_feed', args=[self.camera.pk])
        status = reverse('monitor_live_api')
        other = Client()
        other.force_login(self.operator)
        for client in (self.client, other):
            response = client.get(status)
            data = response.json()
            self.assertTrue(data['worker_online'])
            self.assertEqual(len(data['cameras']), 1)
            camera, = data['cameras']
            self.assertEqual(camera['status'], 'live')
            self.assertEqual(camera['frame_url'], snapshot)
            self.assertNotContains(response, 'rtsp://')
            self.assertEqual(client.get(snapshot).content, b'raw')
            self.assertEqual(client.get(snapshot + '?annotated=1').content, b'annotated')
        self.assertFalse(AlarmEvent.objects.exists())
        self.assertFalse(TrafficFlowStat.objects.exists())

    def test_outdoor_camera_links_to_its_lot_without_changing_occupancy(self):
        lot = ParkingLot.objects.create(name='露天停车场', total_capacity=20, current_count=3)
        self.camera.parking_lot = lot
        self.camera.save(update_fields=['parking_lot'])
        data = self.client.get(reverse('monitor_live_api')).json()
        camera = next(row for row in data['cameras'] if row['id'] == self.camera.pk)
        self.assertEqual(camera['parking_name'], lot.name)
        self.assertIn(f'lot={lot.pk}', camera['parking_url'])
        self.assertContains(self.client.get(camera['parking_url'].split('#')[0]), lot.name)
        lot.refresh_from_db()
        self.assertEqual(lot.current_count, 3)

    def test_stale_snapshot_and_prior_epoch_are_not_live(self):
        self._publish(time.time() - FRESH_SECONDS - 1)
        snapshot = reverse('video_feed', args=[self.camera.pk])
        self.assertEqual(self.client.get(snapshot).status_code, 404)
        self._publish()
        self.bridge.publish_worker('next')
        self.assertEqual(self.client.get(snapshot).status_code, 404)
        self.assertEqual(self.client.get(reverse('monitor_live_api')).json()['cameras'][0]['status'], 'connecting')
        self.bridge.publish_worker('next', online=False)
        self.assertEqual(self.client.get(reverse('monitor_live_api')).json()['cameras'][0]['status'], 'unavailable')

    def test_worker_owner_does_not_overlap(self):
        with self.bridge.owner_lock():
            with self.assertRaises(WorkerAlreadyRunning), LiveBridge().owner_lock():
                pass
        with self.bridge.owner_lock():
            pass

    def test_devices_are_paused_by_admin_and_history_survives(self):
        self._publish()
        event = RecognitionEvent.objects.create(camera=self.camera, plate_number='京A12345', confidence=0.9)
        stats = TrafficFlowStat.objects.create(
            camera=self.camera, start_time=timezone.now(), end_time=timezone.now(),
            person_count=2, vehicle_count=3,
        )
        url = reverse('device_active', args=[self.camera.pk])
        self.client.force_login(self.operator)
        self.client.post(url, {'action': 'pause'})
        self.camera.refresh_from_db()
        self.assertTrue(self.camera.is_active)
        self.client.force_login(self.admin)
        self.assertRedirects(self.client.post(url, {'action': 'pause'}), reverse('device_list'))
        self.camera.refresh_from_db()
        self.assertFalse(self.camera.is_active)
        self.assertEqual(RecognitionEvent.objects.get(pk=event.pk).camera_id, self.camera.pk)
        self.assertEqual(TrafficFlowStat.objects.get(pk=stats.pk).camera_id, self.camera.pk)
        self.assertEqual(self.client.get(reverse('video_feed', args=[self.camera.pk])).status_code, 404)

    def test_typed_event_evidence_and_two_step_review(self):
        self.media.mkdir()
        (self.media / 'capture.jpg').write_bytes(b'jpeg')
        recognition = RecognitionEvent.objects.create(camera=self.camera, plate_number='京A12345', confidence=0.9,
                                                      snapshot_path='capture.jpg')
        alarm, created = record_alarm(event_type=EventType.WATCHLIST, message='重点车牌', reason='规则命中',
                                      dedupe_key='watchlist:1', recognition_event=recognition)
        self.assertTrue(created)
        self.assertFalse(record_alarm(event_type=EventType.WATCHLIST, message='repeat',
                                      dedupe_key='watchlist:1', recognition_event=recognition)[1])
        helmet, _ = record_helmet(camera=self.camera, confidence=0.8, dedupe_key='helmet:1')
        data = self.client.get(reverse('monitor_live_api')).json()
        self.assertEqual(data['pending_count'], 2)
        self.assertEqual({e['id'] for e in data['events']}, {f'alarm:{alarm.pk}', f'helmet:{helmet.pk}'})
        self.assertContains(self.client.get(reverse('history') + '?tab=plates'), recognition.plate_number)
        detail = reverse('history_detail', args=['alarm', alarm.pk])
        self.assertContains(self.client.get(detail), '规则命中')
        evidence = self.client.get(reverse('history_evidence', args=['alarm', alarm.pk]))
        self.assertEqual(b''.join(evidence.streaming_content), b'jpeg')
        action = reverse('update_event', args=['alarm', alarm.pk])
        self.assertEqual(self.client.post(action, {'action': 'close'}).status_code, 409)
        self.assertRedirects(self.client.post(action, {'action': 'confirm'}), detail)
        self.assertRedirects(self.client.post(action, {'action': 'close'}), detail)
        alarm.refresh_from_db()
        self.assertEqual((alarm.status, alarm.reviewed_by, alarm.closed_by), (EventStatus.CLOSED, self.admin, self.admin))
        self.assertRedirects(self.client.post(reverse('update_event', args=['helmet', helmet.pk]), {'action': 'false'}),
                             reverse('history_detail', args=['helmet', helmet.pk]))
        self.assertEqual(HelmetViolation.objects.get(pk=helmet.pk).status, EventStatus.FALSE_POSITIVE)
        self.assertEqual(self.client.get(reverse('monitor_live_api')).json()['pending_count'], 0)

    def test_cleanup_requires_post_and_csrf_and_protects_recycled_video(self):
        self.spool.mkdir()
        orphan = self.spool / 'orphan.mp4'
        device_file = self.spool / 'device.mp4'
        for file in (orphan, device_file):
            file.write_bytes(b'video')
            os.utime(file, (100, 100))
        MonitorCamera.objects.create(
            name='回收站设备', source_type='file', source_address=str(device_file), is_deleted=True,
        )
        url = reverse('clean_video_cache')
        strict = Client(enforce_csrf_checks=True)
        strict.force_login(self.admin)
        self.assertEqual(strict.post(url).status_code, 403)
        self.assertEqual(self.client.get(url).status_code, 405)
        self.assertEqual(self.client.post(url).status_code, 302)
        self.assertFalse(orphan.exists())
        self.assertTrue(device_file.exists())
