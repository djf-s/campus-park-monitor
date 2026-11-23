from datetime import datetime, timedelta
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.urls import reverse

from .models import MonitorCamera, ParkingHistory, ParkingLot, TrafficFlowStat


@override_settings(USE_TZ=False)
class OperationsTests(TestCase):
    def setUp(self):
        users = get_user_model().objects
        self.admin = users.create_user(username='operations-admin', role='admin')
        self.operator = users.create_user(username='operations-operator')
        self.client.force_login(self.admin)
        self.camera = MonitorCamera.objects.create(name='东门', source_address='0')
        self.other = MonitorCamera.objects.create(name='南门', source_address='1')
        self.start = datetime(2026, 1, 2)
        clock = patch('recognition.operations_statistics.timezone.now', return_value=self.start + timedelta(hours=3))
        self.enterContext(clock)

    def _flow(self, hour, camera, people, vehicles):
        timestamp = self.start + timedelta(hours=hour, minutes=1)
        return TrafficFlowStat.objects.create(camera=camera, start_time=timestamp,
                                              end_time=timestamp + timedelta(seconds=20),
                                              person_count=people, vehicle_count=vehicles)

    def test_flow_shows_zero_and_missing_separately_and_omits_uploads(self):
        self._flow(0, self.camera, 2, 3)
        self._flow(1, self.camera, 0, 0)
        self._flow(1, self.other, 4, 5)
        self._flow(2, None, 99, 99)
        url = reverse('statistics')
        response = self.client.get(url)
        self.assertEqual([r['sample'] for r in response.context['rows']], [(2, 3), (4, 5), None])
        response = self.client.get(url, {'device': self.camera.pk})
        self.assertContains(response, '无分析记录')
        self.assertEqual([r['sample'] for r in response.context['rows']], [(2, 3), (0, 0), None])
        csv = self.client.get(reverse('export_statistics_data'), {'device': self.camera.pk})
        payload = b''.join(csv.streaming_content).decode('utf-8-sig')
        self.assertIn('东门,0,0', payload)
        self.assertNotIn('南门', payload)
        self.assertEqual(self.client.get(url, {'period': 'invalid'}).status_code, 400)

    def test_admin_calibration_binds_gates_and_records_occupancy_change(self):
        url = reverse('parking_settings')
        values = {'name': '西区', 'capacity': 10, 'occupied': 2, 'entry': self.camera.pk, 'exit': self.other.pk}
        self.client.force_login(self.operator)
        self.assertEqual(self.client.post(url, values).status_code, 302)
        self.assertFalse(ParkingLot.objects.exists())
        self.client.force_login(self.admin)
        self.assertEqual(self.client.post(url, values).status_code, 302)
        lot = ParkingLot.objects.get()
        self.camera.refresh_from_db()
        self.other.refresh_from_db()
        self.assertEqual((self.camera.parking_lot_id, self.camera.role), (lot.pk, 'entry'))
        self.assertEqual((self.other.parking_lot_id, self.other.role), (lot.pk, 'exit'))
        self.assertEqual(list(ParkingHistory.objects.values_list('occupied_count', 'available_count')), [(2, 8)])
        edit = reverse('parking_edit', args=[lot.pk])
        self.client.post(edit, {**values, 'occupied': 11})
        lot.refresh_from_db()
        self.assertEqual(lot.current_count, 2)
        self.assertEqual(self.client.post(edit, {**values, 'occupied': 4}).status_code, 302)
        self.assertContains(self.client.get(reverse('statistics'), {'lot': lot.pk}), '西区')
        self.assertEqual(ParkingHistory.objects.filter(occupied_count=4, available_count=6).count(), 1)
