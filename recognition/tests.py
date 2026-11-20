import csv
import io
from datetime import datetime, timedelta
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.urls import reverse
from django.utils.html import escape

from .models import AlarmEvent, HelmetViolation, MonitorCamera, RecognitionEvent


@override_settings(USE_TZ=False)
class EventHistoryTests(TestCase):
    event_time = datetime(2025, 6, 15, 12)

    @classmethod
    def setUpTestData(cls):
        cls.user = get_user_model().objects.create_user(username='event-history-test')
        cls.camera = MonitorCamera.objects.create(name='园区东门', source_address='0')
        cls.other_camera = MonitorCamera.objects.create(name='园区西门', source_address='1')

    def setUp(self):
        self.client.force_login(self.user)
        self.history_url = reverse('history')
        self.export_url = reverse('export_history_csv')

    def _create_event(self, model, occurred_at, **fields):
        timestamp_field = 'created_at' if model is AlarmEvent else 'timestamp'
        event = model.objects.create(**fields)
        # auto_now_add sets the real creation time. Set deterministic times for ordering and filtering.
        model.objects.filter(pk=event.pk).update(**{timestamp_field: occurred_at})
        return event

    @staticmethod
    def _event_ids(page):
        return [(row['event_type'], row['event_id']) for row in page]

    def _read_export(self, params=None):
        response = self.client.get(self.export_url, params)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.streaming)
        self.assertEqual(response['Content-Type'], 'text/csv; charset=utf-8')
        self.assertIn('attachment;', response['Content-Disposition'])
        payload = b''.join(response.streaming_content)
        self.assertTrue(payload.startswith(b'\xef\xbb\xbf'))
        reader = csv.DictReader(io.StringIO(payload.decode('utf-8-sig'), newline=''))
        self.assertEqual(reader.fieldnames, ['时间', '类型', '来源设备', '车牌', '车身颜色', '事件说明', '状态'])
        return list(reader)

    def test_history_mixes_event_types_in_order_and_renders_standalone_alarm(self):
        alarm = self._create_event(
            AlarmEvent, self.event_time, pk=100, camera=self.camera, message='东门独立告警',
        )
        plate = self._create_event(
            RecognitionEvent, self.event_time + timedelta(minutes=1), pk=100,
            camera=self.camera, plate_number='粤A12345', car_color='白色', confidence=0.98, is_correct=True,
        )
        helmet = self._create_event(
            HelmetViolation, self.event_time + timedelta(minutes=2), pk=100,
            camera=self.other_camera, confidence=0.91, is_correct=False,
        )

        response = self.client.get(self.history_url)

        self.assertTemplateUsed(response, 'recognition/history.html')
        page = response.context['page_obj']
        self.assertEqual(self._event_ids(page), [('helmet', helmet.pk), ('plate', plate.pk), ('alarm', alarm.pk)])
        self.assertEqual([row['status_label'] for row in page], ['误报', '确认', '待处理'])
        self.assertIsNone(page[2]['event_plate'])
        self.assertEqual(page[2]['device_name'], self.camera.name)
        self.assertContains(response, '粤A12345')
        self.assertContains(response, '东门独立告警')
        for kind, pk in self._event_ids(page):
            self.assertContains(response, reverse('update_event', args=[kind, pk]))

    def test_pagination_keeps_stable_order_across_types_and_equal_timestamps(self):
        sources = [
            ('alarm', AlarmEvent, {'message': '分页告警'}),
            ('helmet', HelmetViolation, {'confidence': 0.9}),
            ('plate', RecognitionEvent, {'plate_number': '粤B12345', 'confidence': 0.9}),
        ]
        expected = []
        for kind, model, fields in sources:
            ids = [self._create_event(model, self.event_time, camera=self.camera, **fields).pk for _ in range(9)]
            expected.extend((kind, pk) for pk in sorted(ids, reverse=True))

        filters = {'date_from': '2025-06-15'}
        first_response = self.client.get(self.history_url, filters)
        second_response = self.client.get(self.history_url, {**filters, 'page': 2})
        first = first_response.context['page_obj']
        second = second_response.context['page_obj']

        self.assertEqual((first.number, second.number, first.paginator.count), (1, 2, 27))
        self.assertEqual(self._event_ids(first), expected[:25])
        self.assertEqual(self._event_ids(second), expected[25:])
        self.assertContains(first_response, 'href="?date_from=2025-06-15&amp;page=2"')
        self.assertContains(second_response, f'href="{self.export_url}?date_from=2025-06-15"')
        self.assertEqual(len(self._read_export(filters)), 27)

    def test_camera_plate_and_date_filters_match_page_and_csv(self):
        day_start = self.event_time.replace(hour=0)
        next_day = day_start + timedelta(days=1)
        plate = self._create_event(
            RecognitionEvent, day_start, camera=self.camera, plate_number='粤A12345', confidence=0.95,
        )
        fallback_alarm = self._create_event(
            AlarmEvent, next_day - timedelta(seconds=1), recognition_event=plate, message='使用车牌关联设备',
        )
        self._create_event(
            AlarmEvent, self.event_time, camera=self.other_camera, recognition_event=plate, message='告警设备优先',
        )
        self._create_event(
            RecognitionEvent, next_day, camera=self.camera, plate_number='粤A12346', confidence=0.95,
        )
        self._create_event(
            RecognitionEvent, self.event_time, camera=self.camera, plate_number='粤B99999', confidence=0.95,
        )
        self._create_event(HelmetViolation, self.event_time, camera=self.camera, confidence=0.95)
        params = {'camera_id': self.camera.pk, 'plate': 'a123', 'date_from': '2025-06-15', 'date_to': '2025-06-15'}

        page = self.client.get(self.history_url, params).context['page_obj']
        exported = self._read_export(params)

        self.assertEqual(self._event_ids(page), [('alarm', fallback_alarm.pk), ('plate', plate.pk)])
        self.assertEqual([(row['类型'], row['车牌'], row['来源设备']) for row in exported], [
            ('告警', '粤A12345', self.camera.name),
            ('车牌识别', '粤A12345', self.camera.name),
        ])

    def test_type_and_status_filters_keep_review_and_alarm_states_distinct(self):
        self._create_event(
            RecognitionEvent, self.event_time, plate_number='粤A12345', confidence=0.95, is_correct=False,
        )
        helmet = self._create_event(HelmetViolation, self.event_time, confidence=0.95, is_correct=False)
        self._create_event(HelmetViolation, self.event_time, confidence=0.95)
        alarm = self._create_event(AlarmEvent, self.event_time, message='已处理告警', status='processed')
        self._create_event(AlarmEvent, self.event_time, message='待处理告警')

        for params, expected, csv_status in [
            ({'type': 'helmet', 'status': 'false_positive'}, [('helmet', helmet.pk)], '误报'),
            ({'status': 'processed'}, [('alarm', alarm.pk)], '已处理'),
        ]:
            with self.subTest(params=params):
                page = self.client.get(self.history_url, params).context['page_obj']
                self.assertEqual(self._event_ids(page), expected)
                self.assertEqual([row['状态'] for row in self._read_export(params)], [csv_status])

    def test_invalid_filters_do_not_fall_back_to_unfiltered_history_or_export(self):
        self._create_event(AlarmEvent, self.event_time, message='现有事件')
        invalid_params = [
            {'type': 'unknown'},
            {'camera_id': 'task'},
            {'date_from': '2025-06-16', 'date_to': '2025-06-15'},
        ]
        for params in invalid_params:
            with self.subTest(params=params):
                response = self.client.get(self.history_url, params)
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.context['filters'].errors)
                self.assertEqual(response.context['page_obj'].paginator.count, 0)
                self.assertEqual(self.client.get(self.export_url, params).status_code, 400)

    def test_csv_escapes_formula_prefixes_and_preserves_quoted_multiline_text(self):
        camera = MonitorCamera.objects.create(name='=1+1', source_address='2')
        self._create_event(
            RecognitionEvent, self.event_time, camera=camera, plate_number='+1+1',
            car_color='-2+1', confidence=0.95,
        )
        message = ' \t@SUM(1,2)\r\n备注,"已记录"'
        self._create_event(AlarmEvent, self.event_time + timedelta(seconds=1), message=message)

        alarm, plate = self._read_export()

        self.assertEqual(alarm, {
            '时间': '2025-06-15 12:00:01', '类型': '告警', '来源设备': '', '车牌': '',
            '车身颜色': '', '事件说明': "'" + message, '状态': '待处理',
        })
        self.assertEqual((plate['来源设备'], plate['车牌'], plate['车身颜色']), ("'=1+1", "'+1+1", "'-2+1"))
        self.assertEqual(plate['状态'], '待复核')

    def test_processing_alarm_twice_keeps_original_processed_at(self):
        alarm = self._create_event(AlarmEvent, self.event_time, message='待处理告警')
        processed_at = self.event_time + timedelta(minutes=1)
        status_url = reverse('update_event', args=['alarm', alarm.pk])
        query = '?type=alarm&page=2'
        self.assertEqual(self.client.get(status_url).status_code, 405)
        alarm.refresh_from_db()
        self.assertEqual(alarm.status, 'new')
        self.assertIsNone(alarm.processed_at)

        for submitted_at in [processed_at, processed_at + timedelta(minutes=1)]:
            with self.subTest(submitted_at=submitted_at), patch(
                'recognition.event_history.timezone.now', return_value=submitted_at,
            ):
                response = self.client.post(status_url + query, {'status': 'processed'})
                self.assertEqual(response.status_code, 302)
                redirect_url = urlsplit(response['Location'])
                self.assertEqual(redirect_url.path, self.history_url)
                self.assertEqual(parse_qs(redirect_url.query), {'type': ['alarm'], 'page': ['2']})
                alarm.refresh_from_db()
                self.assertEqual(alarm.status, 'processed')
                self.assertEqual(alarm.processed_at, processed_at)

        response = self.client.get(self.history_url, {'type': 'alarm'})
        self.assertContains(response, '已处理')
        self.assertNotContains(response, escape(status_url))
