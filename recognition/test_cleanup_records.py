import io
import os
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.core.management import call_command
from django.test import TestCase, override_settings
from django.utils import timezone

from .media_paths import get_video_spool_dir
from .models import HelmetViolation, MonitorCamera


class CleanupRecordsTests(TestCase):
    retention_days = 30
    video_contents = b'cleanup test video'

    def setUp(self):
        sandbox = Path(self.enterContext(TemporaryDirectory()))
        self.media_root = sandbox / 'media'
        self.video_dir = self.media_root / 'uploads' / 'videos'
        self.video_dir.mkdir(parents=True)
        self.enterContext(override_settings(MEDIA_ROOT=self.media_root, BASE_DIR=Path('test-project')))
        # Keep both the drive-based spool and the temporary-directory fallback off real media.
        self.enterContext(patch('tempfile.tempdir', str(sandbox)))
        self.now = timezone.now()
        self.expired = self.now - timedelta(days=self.retention_days + 1)

    def _file_camera(self, name, video, *, temporary):
        camera = MonitorCamera.objects.create(
            name=name, source_type='file', source_address=str(video), is_temporary=temporary,
        )
        MonitorCamera.objects.filter(pk=camera.pk).update(created_at=self.expired)
        return camera

    def _old_video(self, path):
        path.write_bytes(self.video_contents)
        mtime = self.expired.timestamp()
        os.utime(path, (mtime, mtime))
        return path

    def _run_cleanup(self):
        output = io.StringIO()
        call_command('cleanup_records', days=self.retention_days, stdout=output)
        return output.getvalue()

    def test_removes_expired_helmet_violations_and_keeps_recent_ones(self):
        expired = HelmetViolation.objects.create(confidence=0.91)
        recent = HelmetViolation.objects.create(confidence=0.93)
        HelmetViolation.objects.filter(pk=expired.pk).update(timestamp=self.expired)
        HelmetViolation.objects.filter(pk=recent.pk).update(timestamp=self.now - timedelta(days=1))

        self._run_cleanup()

        self.assertQuerySetEqual(HelmetViolation.objects.values_list('pk', flat=True), [recent.pk])

    def test_removes_expired_temporary_video_without_snapshots_directory(self):
        video = self._old_video(self.video_dir / 'expired.mp4')
        camera = self._file_camera('Expired upload', video, temporary=True)
        self.assertFalse((self.media_root / 'snapshots').exists())

        self._run_cleanup()

        self.assertFalse(MonitorCamera.objects.filter(pk=camera.pk).exists())
        self.assertFalse(video.exists())

    def test_cleans_videos_when_snapshot_directory_cannot_be_read(self):
        snapshots = self.media_root / 'snapshots'
        snapshots.mkdir()
        video = self._old_video(self.video_dir / 'expired.mp4')
        camera = self._file_camera('Expired upload', video, temporary=True)
        original_iterdir = Path.iterdir

        def iterdir(path):
            if path == snapshots.resolve():
                raise PermissionError('snapshot access denied')
            return original_iterdir(path)

        error_output = io.StringIO()
        with patch.object(Path, 'iterdir', iterdir):
            call_command(
                'cleanup_records', days=self.retention_days,
                stdout=io.StringIO(), stderr=error_output,
            )

        self.assertIn('snapshot access denied', error_output.getvalue())
        self.assertFalse(MonitorCamera.objects.filter(pk=camera.pk).exists())
        self.assertFalse(video.exists())

    def test_keeps_shared_video_referenced_by_persistent_devices(self):
        (self.media_root / 'snapshots').mkdir()
        video = self._old_video(self.video_dir / 'shared.mp4')
        first = self._file_camera('Persistent camera one', video, temporary=False)
        second = self._file_camera('Persistent camera two', video, temporary=False)
        upload = self._file_camera('Expired upload', video, temporary=True)

        self._run_cleanup()

        self.assertCountEqual(MonitorCamera.objects.values_list('pk', flat=True), [first.pk, second.pk])
        self.assertFalse(MonitorCamera.objects.filter(pk=upload.pk).exists())
        self.assertEqual(video.read_bytes(), self.video_contents)

    def test_keeps_video_in_sibling_directory_with_same_prefix(self):
        (self.media_root / 'snapshots').mkdir()
        sibling = self.video_dir.with_name('videos_backup')
        sibling.mkdir()
        video = self._old_video(sibling / 'archive.mp4')
        self._file_camera('Expired upload outside video root', video, temporary=True)

        self._run_cleanup()

        self.assertEqual(video.read_bytes(), self.video_contents)

    def test_spool_cleanup_keeps_recent_and_referenced_videos(self):
        spool = get_video_spool_dir()
        orphan = self._old_video(spool / 'expired-orphan.mp4')
        referenced = self._old_video(spool / 'expired-referenced.mp4')
        recent = spool / 'recent-orphan.mp4'
        recent.write_bytes(self.video_contents)
        camera = MonitorCamera.objects.create(
            name='Recent upload', source_type='file', source_address=str(referenced), is_temporary=True,
        )

        output = self._run_cleanup()

        self.assertFalse(orphan.exists())
        self.assertEqual(referenced.read_bytes(), self.video_contents)
        self.assertEqual(recent.read_bytes(), self.video_contents)
        self.assertTrue(MonitorCamera.objects.filter(pk=camera.pk).exists())
        self.assertIn('Deleted 1 uploaded video files', output)
        self.assertIn('Deleted 0 uploaded video files', self._run_cleanup())
