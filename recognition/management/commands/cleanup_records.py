import shutil
from datetime import datetime, timedelta
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from recognition.media_paths import (
    get_video_spool_dir,
    resolve_video_path,
    safe_delete_uploaded_video,
)
from recognition.models import AlarmEvent, HelmetViolation, MonitorCamera, RecognitionEvent, SystemConfig


class Command(BaseCommand):
    help = 'Clean up old recognition records, alarms, snapshots and temporary uploads'

    def add_arguments(self, parser):
        parser.add_argument(
            '--days',
            type=int,
            default=None,
            help='Number of days of data to keep (default: read from config or 30)',
        )

    def handle(self, *args, **options):
        days = options['days']
        if days is None:
            try:
                days = int(SystemConfig.get('retention_days', default=30))
            except (ValueError, TypeError):
                days = 30
        if days < 0:
            raise CommandError('Retention days must be non-negative.')

        cutoff = timezone.now() - timedelta(days=days)
        self.stdout.write(f'Cleaning up data older than {days} days (before {cutoff})...')

        _, deleted_rec = RecognitionEvent.objects.filter(timestamp__lt=cutoff).delete()
        alarm_count, _ = AlarmEvent.objects.filter(created_at__lt=cutoff).delete()
        alarm_count += deleted_rec.get(AlarmEvent._meta.label, 0)
        helmet_count, _ = HelmetViolation.objects.filter(timestamp__lt=cutoff).delete()
        self._report_deleted(deleted_rec.get(RecognitionEvent._meta.label, 0), 'recognition events')
        self._report_deleted(alarm_count, 'alarm events')
        self._report_deleted(helmet_count, 'helmet violations')

        self._report_deleted(self._clean_snapshots(cutoff), 'snapshot folders')
        removed_devices, removed_videos = self._clean_videos(cutoff)
        self._report_deleted(removed_devices, 'uploaded video device records')
        self._report_deleted(removed_videos, 'uploaded video files')

    def _report_deleted(self, count, label):
        self.stdout.write(self.style.SUCCESS(f'Deleted {count} {label}'))

    def _clean_snapshots(self, cutoff):
        try:
            snapshot_root = Path(settings.MEDIA_ROOT).resolve() / 'snapshots'
            if resolve_video_path(snapshot_root) != snapshot_root:
                return 0
            folders = list(snapshot_root.iterdir())
        except FileNotFoundError:
            return 0
        except OSError as exc:
            self.stderr.write(f'Snapshot cleanup skipped: {exc}')
            return 0

        deleted = 0
        for folder in folders:
            try:
                folder_date = datetime.strptime(folder.name, '%Y%m%d').date()
            except ValueError:
                continue
            try:
                if not folder.is_dir() or resolve_video_path(folder) != folder:
                    continue
                if folder_date < cutoff.date():
                    shutil.rmtree(folder)
                    deleted += 1
                elif folder_date == cutoff.date():
                    for snapshot in folder.iterdir():
                        if snapshot.is_file() and snapshot.lstat().st_mtime < cutoff.timestamp():
                            snapshot.unlink(missing_ok=True)
                    if not any(folder.iterdir()):
                        folder.rmdir()
                        deleted += 1
            except OSError as exc:
                self.stderr.write(f'Snapshot cleanup skipped {folder.name}: {exc}')
        return deleted

    def _clean_videos(self, cutoff):
        file_devices = MonitorCamera.objects.filter(source_type='file')
        expired_devices = file_devices.filter(
            is_temporary=True, is_deleted=False, created_at__lt=cutoff,
        ).exclude(status='online')
        candidates = list(expired_devices.values_list('pk', 'source_address'))
        _, deleted = expired_devices.filter(pk__in=[pk for pk, _ in candidates]).delete()

        referenced = {
            resolve_video_path(path)
            for path in file_devices.values_list('source_address', flat=True).iterator()
        }
        removed = 0
        for _, path in candidates:
            if resolve_video_path(path) not in referenced and safe_delete_uploaded_video(path):
                removed += 1

        spool_dir = get_video_spool_dir(create=False)
        try:
            for path in spool_dir.iterdir():
                try:
                    if resolve_video_path(path) in referenced or path.stat().st_mtime >= cutoff.timestamp():
                        continue
                    if safe_delete_uploaded_video(path):
                        removed += 1
                except OSError:
                    continue
        except FileNotFoundError:
            pass
        except OSError as exc:
            self.stderr.write(f'Video spool cleanup skipped: {exc}')
        return deleted.get(MonitorCamera._meta.label, 0), removed
