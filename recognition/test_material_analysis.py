import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase, override_settings
from django.urls import reverse

from .material_analysis import enqueue, owned_job, run_worker


class MaterialAnalysisTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        users = get_user_model().objects
        cls.owner = users.create_user(username='material-owner')
        cls.other = users.create_superuser(username='material-admin')

    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())) / 'private-material'
        self.enterContext(override_settings(MATERIAL_ANALYSIS_ROOT=root, BASE_DIR=root.with_name('app')))

    def test_worker_runs_without_django_db_queries_and_report_is_private(self):
        self.client.force_login(self.owner)
        upload_url = reverse('upload_center')
        with io.BytesIO() as original:
            Image.new('RGB', (24, 16), 'white').save(original, format='PNG')
            upload = SimpleUploadedFile('owner-sample.png', original.getvalue(), 'image/png')
        response = self.client.post(upload_url, {'material': upload})
        self.assertEqual(response.status_code, 302)
        job_id = response['Location'].rstrip('/').split('/')[-1]
        status_url = reverse('material_status', args=[job_id])
        self.assertEqual(self.client.get(status_url).json()['state'], 'queued')

        detection = {'kind': 'plate', 'box': [1, 1, 20, 12], 'text': 'TEST'}
        with self.assertNumQueries(0):
            self.assertTrue(run_worker(once=True, detector=lambda frame: [detection]))
        self.assertEqual(self.client.get(status_url).json()['frames'], 1)
        self.assertEqual(self.client.get(status_url).json()['percent'], 100)
        self.assertContains(self.client.get(response['Location']), 'TEST')

        original_url = reverse('material_asset', args=[job_id, 'original'])
        annotated_url = reverse('material_asset', args=[job_id, 'annotated'])
        self.assertEqual(self.client.head(original_url)['Content-Type'], 'image/png')
        annotated = self.client.get(annotated_url)
        self.assertEqual(annotated['Content-Type'], 'image/jpeg')
        self.assertIn('no-store', annotated['Cache-Control'])
        self.assertTrue(b''.join(annotated.streaming_content).startswith(b'\xff\xd8'))

        other = Client()
        other.force_login(self.other)
        for url in (response['Location'], status_url, original_url, annotated_url):
            with self.subTest(url=url):
                self.assertEqual(other.get(url).status_code, 404)
                self.assertEqual(Client().get(url).status_code, 302)

    def test_video_without_timing_metadata_reports_frame_numbers(self):
        job_id = enqueue(self.owner.pk, SimpleUploadedFile('sample.mp4', b'video'))
        capture = Mock()
        capture.get.return_value = 0.0
        capture.read.side_effect = [(True, np.zeros((12, 16, 3), dtype=np.uint8)), (False, None)]
        with patch('cv2.VideoCapture', return_value=capture):
            self.assertTrue(run_worker(once=True, detector=lambda frame: []))

        job = owned_job(self.owner.pk, job_id)
        self.assertEqual(job['state'], 'completed')
        self.assertFalse(job['report']['has_timestamps'])
        for entries in (job['report']['timeline'], job['report']['keyframes']):
            self.assertEqual(entries[0]['frame'], 1)
            self.assertIsNone(entries[0]['seconds'])
        capture.release.assert_called_once()


    def test_completed_video_supports_private_byte_ranges(self):
        job_id = enqueue(self.owner.pk, SimpleUploadedFile('sample.mp4', b'abcdefghij'))
        capture = Mock()
        capture.get.return_value = 0.0
        capture.read.side_effect = [(True, np.zeros((12, 16, 3), dtype=np.uint8)), (False, None)]
        with patch('cv2.VideoCapture', return_value=capture):
            run_worker(once=True, detector=lambda frame: [])
        self.client.force_login(self.owner)
        preview = reverse('material_asset', args=[job_id, 'preview'])
        self.assertContains(self.client.get(reverse('material_report', args=[job_id])), preview)
        response = self.client.get(preview, HTTP_RANGE='bytes=2-5')
        self.assertEqual(response.status_code, 206)
        self.assertEqual(response['Content-Range'], 'bytes 2-5/10')
        self.assertEqual(response['Accept-Ranges'], 'bytes')
        self.assertEqual(b''.join(response.streaming_content), b'cdef')
        suffix = self.client.get(preview, HTTP_RANGE='bytes=-2')
        self.assertEqual(b''.join(suffix.streaming_content), b'ij')
        self.assertEqual(self.client.get(preview, HTTP_RANGE='bytes=100-').status_code, 416)
        self.client.force_login(self.other)
        self.assertEqual(self.client.get(preview, HTTP_RANGE='bytes=0-').status_code, 404)
