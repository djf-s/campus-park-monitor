import csv
import io
from datetime import datetime, timedelta
from unittest.mock import patch
from urllib.parse import urlencode

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.urls import reverse
from django.utils.html import escape

from .models import AlarmEvent, EventStatus, EventType, HelmetViolation, MonitorCamera, RecognitionEvent


@override_settings(USE_TZ=False)
class EventHistoryTests(TestCase):
    event_time = datetime(2025, 6, 15, 12)

    @classmethod
    def setUpTestData(cls):
        cls.user = get_user_model().objects.create_user(username='event-history-test')
        cls.other_user = get_user_model().objects.create_user(username='other-event-operator')
        cls.camera = MonitorCamera.objects.create(name='园区东门', source_address='0')
        cls.other_camera = MonitorCamera.objects.create(name='园区西门', source_address='1')

    def setUp(self):
        self.client.force_login(self.user)
        self.history_url = reverse('history')
        self.export_url = reverse('export_history_csv')

    def _create_event(self, model, occurred_at, **fields):
        timestamp_field = 'created_at' if model is AlarmEvent else 'timestamp'
        event = model.objects.create(**fields)
        # auto_now_add uses the actual creation time, so set a deterministic timestamp.
        model.objects.filter(pk=event.pk).update(**{timestamp_field: occurred_at})
        return event

    @staticmethod
    def _event_ids(response):
        return [(row['kind'], row['event_id']) for row in response.context['items']]

    def _read_export(self, params):
        response = self.client.get(self.export_url, params)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.streaming)
        self.assertEqual(response['Content-Type'], 'text/csv; charset=utf-8')
        self.assertEqual(response['Content-Disposition'], f'attachment; filename="{params["tab"]}.csv"')
        payload = b''.join(response.streaming_content)
        self.assertTrue(payload.startswith(b'\xef\xbb\xbf'))
        reader = csv.DictReader(io.StringIO(payload.decode('utf-8-sig'), newline=''))
        self.assertEqual(reader.fieldnames, ['发生时间', '事件类型', '设备', '车牌', '状态', '说明'])
        return list(reader)

    def test_event_tabs_separate_pending_events_from_ordinary_plate_records(self):
        alarm = self._create_event(
            AlarmEvent, self.event_time, pk=100, camera=self.camera,
            event_type=EventType.DEVICE, message='东门独立告警',
        )
        helmet = self._create_event(
            HelmetViolation, self.event_time + timedelta(minutes=1), pk=100,
            camera=self.other_camera, confidence=0.91, status=EventStatus.FALSE_POSITIVE, is_correct=False,
        )
        plate = self._create_event(
            RecognitionEvent, self.event_time + timedelta(minutes=2), pk=100,
            camera=self.camera, plate_number='粤A12345', confidence=0.98,
        )

        pending = self.client.get(self.history_url)
        events = self.client.get(self.history_url, {'tab': 'events'})
        plates = self.client.get(self.history_url, {'tab': 'plates'})

        self.assertTemplateUsed(events, 'recognition/history.html')
        self.assertEqual(pending.context['tab'], 'pending')
        self.assertEqual(self._event_ids(pending), [('alarm', alarm.pk)])
        self.assertEqual(self._event_ids(events), [('helmet', helmet.pk), ('alarm', alarm.pk)])
        self.assertEqual(self._event_ids(plates), [('plate', plate.pk)])
        self.assertContains(events, '误报')
        self.assertContains(events, '设备异常')
        self.assertContains(plates, plate.plate_number)
        for response in (events, plates):
            for kind, pk in self._event_ids(response):
                self.assertContains(response, f'href="{reverse("history_detail", args=[kind, pk])}"')

        detail = self.client.get(reverse('history_detail', args=['alarm', alarm.pk]))
        self.assertTemplateUsed(detail, 'recognition/event_detail.html')
        self.assertContains(detail, '东门独立告警')
        self.assertContains(detail, self.camera.name)

    def test_pagination_keeps_stable_order_across_types_and_equal_timestamps(self):
        helmet_ids = [
            self._create_event(HelmetViolation, self.event_time, camera=self.camera, confidence=0.9).pk
            for _ in range(3)
        ]
        alarm_ids = [
            self._create_event(AlarmEvent, self.event_time, camera=self.camera, message='分页告警').pk
            for _ in range(25)
        ]

        filters = {'tab': 'events', 'device': self.camera.pk}
        first_response = self.client.get(self.history_url, filters)
        second_response = self.client.get(self.history_url, {**filters, 'page': 2})
        first = first_response.context['page']
        second = second_response.context['page']

        self.assertEqual((first.number, second.number, first.paginator.count), (1, 2, 28))
        self.assertEqual(self._event_ids(first_response), [('alarm', pk) for pk in reversed(alarm_ids)])
        self.assertEqual(self._event_ids(second_response), [('helmet', pk) for pk in reversed(helmet_ids)])
        next_query = urlencode({**filters, 'page': 2})
        self.assertContains(first_response, f'<a href="?{escape(next_query)}">下一页</a>', html=True)
        self.assertEqual(len(self._read_export(filters)), 28)

    def test_camera_plate_and_date_filters_match_plate_page_and_csv(self):
        day_start = self.event_time.replace(hour=0)
        next_day = day_start + timedelta(days=1)
        first = self._create_event(
            RecognitionEvent, day_start, camera=self.camera, plate_number='粤A12345', confidence=0.95,
        )
        last = self._create_event(
            RecognitionEvent, next_day - timedelta(seconds=1), camera=self.camera,
            plate_number='粤A12346', confidence=0.95,
        )
        for occurred_at, camera, plate_number in [
            (day_start - timedelta(seconds=1), self.camera, '粤A12347'),
            (next_day, self.camera, '粤A12348'),
            (self.event_time, self.other_camera, '粤A12349'),
            (self.event_time, self.camera, '粤B99999'),
        ]:
            self._create_event(
                RecognitionEvent, occurred_at, camera=camera, plate_number=plate_number, confidence=0.95,
            )
        self._create_event(AlarmEvent, self.event_time, recognition_event=first, message='关联告警')
        params = {
            'tab': 'plates', 'device': self.camera.pk, 'plate': 'a123',
            'start': '2025-06-15', 'end': '2025-06-15',
        }

        response = self.client.get(self.history_url, params)

        self.assertEqual(self._event_ids(response), [('plate', last.pk), ('plate', first.pk)])
        self.assertContains(response, f'href="{escape(f"{self.export_url}?{urlencode(params)}")}"')
        self.assertEqual(
            [(row['事件类型'], row['车牌'], row['设备'], row['状态']) for row in self._read_export(params)],
            [('车牌记录', last.plate_number, self.camera.name, ''),
             ('车牌记录', first.plate_number, self.camera.name, '')],
        )

    def test_filter_form_uses_the_server_query_fields(self):
        response = self.client.get(self.history_url, {'tab': 'events', 'type': 'device', 'start': '2025-06-15'})
        self.assertContains(response, 'name="type"')
        self.assertContains(response, 'value="device" selected')
        self.assertContains(response, 'name="start" value="2025-06-15"')
        self.assertContains(response, 'name="end"')
        self.assertNotContains(response, 'name="event_type"')

    def test_event_type_status_and_device_filters_match_page_and_csv(self):
        plate = self._create_event(
            RecognitionEvent, self.event_time, camera=self.camera, plate_number='粤A12345', confidence=0.95,
        )
        matching = self._create_event(
            AlarmEvent, self.event_time, recognition_event=plate, message='使用车牌关联设备',
            event_type=EventType.WATCHLIST, status=EventStatus.CONFIRMED,
        )
        self._create_event(
            AlarmEvent, self.event_time, camera=self.other_camera, recognition_event=plate, message='告警设备优先',
            event_type=EventType.WATCHLIST, status=EventStatus.CONFIRMED,
        )
        self._create_event(
            AlarmEvent, self.event_time, camera=self.camera, message='已结案重点车牌',
            event_type=EventType.WATCHLIST, status=EventStatus.CLOSED,
        )
        self._create_event(
            AlarmEvent, self.event_time, camera=self.camera, message='历史已处理重点车牌',
            event_type=EventType.WATCHLIST, status=EventStatus.LEGACY_PROCESSED,
        )
        self._create_event(
            HelmetViolation, self.event_time, camera=self.camera, confidence=0.95, status=EventStatus.CONFIRMED,
        )
        params = {
            'tab': 'events', 'type': EventType.WATCHLIST, 'status': EventStatus.CONFIRMED, 'device': self.camera.pk,
        }

        self.assertEqual(self._event_ids(self.client.get(self.history_url, params)), [('alarm', matching.pk)])
        self.assertEqual(self._read_export(params), [{
            '发生时间': '2025-06-15T12:00:00', '事件类型': '重点车牌命中', '设备': self.camera.name,
            '车牌': plate.plate_number, '状态': '待结案', '说明': matching.message,
        }])

    def test_invalid_filters_do_not_fall_back_to_unfiltered_history_or_export(self):
        self._create_event(AlarmEvent, self.event_time, message='现有事件')
        for params in [
            {'tab': 'events', 'type': 'unknown'},
            {'tab': 'events', 'status': 'unknown'},
            {'tab': 'events', 'device': 'task'},
            {'tab': 'events', 'start': '2025-06-16', 'end': '2025-06-15'},
            {'tab': 'plates', 'type': EventType.WATCHLIST},
        ]:
            with self.subTest(params=params):
                self.assertEqual(self.client.get(self.history_url, params).status_code, 400)
                self.assertEqual(self.client.get(self.export_url, params).status_code, 400)

    def test_csv_escapes_formula_prefixes_and_preserves_quoted_multiline_text(self):
        camera = MonitorCamera.objects.create(name='=1+1', source_address='2')
        self._create_event(
            RecognitionEvent, self.event_time, camera=camera, plate_number='+1+1', confidence=0.95,
        )
        message = ' \t@SUM(1,2)\r\n备注,"已记录"'
        self._create_event(
            AlarmEvent, self.event_time + timedelta(seconds=1), event_type=EventType.DEVICE, message=message,
        )

        alarm, = self._read_export({'tab': 'events'})
        plate, = self._read_export({'tab': 'plates'})

        self.assertEqual(alarm, {
            '发生时间': '2025-06-15T12:00:01', '事件类型': '设备异常', '设备': '', '车牌': '',
            '状态': '待复核', '说明': "'" + message,
        })
        self.assertEqual((plate['设备'], plate['车牌'], plate['状态']), ("'=1+1", "'+1+1", ''))

    def test_marking_helmet_false_positive_finishes_review_and_rejects_further_actions(self):
        helmet = self._create_event(HelmetViolation, self.event_time, camera=self.camera, confidence=0.9)
        detail_url = reverse('history_detail', args=['helmet', helmet.pk])
        action_url = reverse('update_event', args=['helmet', helmet.pk])
        reviewed_at = self.event_time + timedelta(minutes=1)
        self.assertContains(self.client.get(detail_url), 'name="action" value="false"')

        with patch('recognition.event_history.timezone.now', return_value=reviewed_at):
            response = self.client.post(action_url, {'action': 'false'})
        self.assertRedirects(response, detail_url, fetch_redirect_response=False)
        detail = self.client.get(detail_url)
        self.assertContains(detail, '误报')
        self.assertNotContains(detail, f'action="{action_url}"')
        self.assertEqual(self._event_ids(self.client.get(self.history_url)), [])

        self.client.force_login(self.other_user)
        for action in ('false', 'confirm', 'close'):
            with self.subTest(action=action):
                self.assertEqual(self.client.post(action_url, {'action': action}).status_code, 409)

        helmet.refresh_from_db()
        self.assertEqual((helmet.status, helmet.is_correct), (EventStatus.FALSE_POSITIVE, False))
        self.assertEqual((helmet.reviewed_by, helmet.reviewed_at), (self.user, reviewed_at))
        self.assertIsNone(helmet.closed_by)
        self.assertIsNone(helmet.closed_at)

    def test_alarm_closes_after_confirmation_and_rejects_repeat_actions(self):
        alarm = self._create_event(AlarmEvent, self.event_time, event_type=EventType.DEVICE, message='待复核告警')
        detail_url = reverse('history_detail', args=['alarm', alarm.pk])
        action_url = reverse('update_event', args=['alarm', alarm.pk])
        reviewed_at = self.event_time + timedelta(minutes=1)
        closed_at = reviewed_at + timedelta(minutes=1)
        self.assertEqual(self.client.get(action_url).status_code, 405)
        self.assertEqual(self.client.post(action_url, {'action': 'close'}).status_code, 409)
        alarm.refresh_from_db()
        self.assertEqual(alarm.status, EventStatus.NEW)
        self.assertIsNone(alarm.processed_at)

        with patch('recognition.event_history.timezone.now', return_value=reviewed_at):
            response = self.client.post(action_url, {'action': 'confirm'})
        self.assertRedirects(response, detail_url, fetch_redirect_response=False)
        self.assertContains(self.client.get(detail_url), 'name="action" value="close"')
        self.assertEqual(self._event_ids(self.client.get(self.history_url)), [('alarm', alarm.pk)])
        self.assertEqual(self.client.post(action_url, {'action': 'confirm'}).status_code, 409)

        with patch('recognition.event_history.timezone.now', return_value=closed_at):
            response = self.client.post(action_url, {'action': 'close'})
        self.assertRedirects(response, detail_url, fetch_redirect_response=False)
        self.client.force_login(self.other_user)
        with patch('recognition.event_history.timezone.now', return_value=closed_at + timedelta(minutes=1)):
            self.assertEqual(self.client.post(action_url, {'action': 'close'}).status_code, 409)

        alarm.refresh_from_db()
        self.assertEqual(alarm.status, EventStatus.CLOSED)
        self.assertEqual((alarm.reviewed_by, alarm.reviewed_at), (self.user, reviewed_at))
        self.assertEqual((alarm.closed_by, alarm.processed_at), (self.user, closed_at))
        detail = self.client.get(detail_url)
        self.assertContains(detail, '已结案')
        self.assertNotContains(detail, f'action="{action_url}"')
        self.assertEqual(self._event_ids(self.client.get(self.history_url)), [])
