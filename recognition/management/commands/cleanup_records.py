from django.core.management.base import BaseCommand
from django.utils import timezone
from django.conf import settings
from recognition.models import RecognitionEvent, AlarmEvent, SystemConfig, MonitorCamera
import os
import shutil
import datetime
from pathlib import Path

class Command(BaseCommand):
    help = 'Clean up old recognition records, alarm logs, and snapshot files'

    def add_arguments(self, parser):
        parser.add_argument(
            '--days',
            type=int,
            default=None,
            help='Number of days of data to keep (default: read from config or 30)'
        )

    def handle(self, *args, **options):
        days = options['days']
        
        # If days not provided via command line, try to get from SystemConfig
        if days is None:
            try:
                days = int(SystemConfig.get('retention_days', default=30))
            except (ValueError, TypeError):
                days = 30
                
        cutoff_date = timezone.now() - datetime.timedelta(days=days)
        
        self.stdout.write(f"Cleaning up data older than {days} days (before {cutoff_date})...")

        # 1. Clean Database Records
        rec_count, _ = RecognitionEvent.objects.filter(timestamp__lt=cutoff_date).delete()
        alarm_count, _ = AlarmEvent.objects.filter(created_at__lt=cutoff_date).delete()
        
        self.stdout.write(self.style.SUCCESS(f"Deleted {rec_count} recognition events"))
        self.stdout.write(self.style.SUCCESS(f"Deleted {alarm_count} alarm events"))

        # 2. Clean Snapshot Files
        snapshot_root = os.path.join(settings.MEDIA_ROOT, 'snapshots')
        if not os.path.exists(snapshot_root):
            self.stdout.write("Snapshot directory does not exist, skipping file cleanup.")
            return

        files_deleted = 0
        dirs_deleted = 0
        
        # Iterate over date folders (YYYYMMDD)
        for folder_name in os.listdir(snapshot_root):
            folder_path = os.path.join(snapshot_root, folder_name)
            if not os.path.isdir(folder_path):
                continue
                
            # Parse date from folder name
            try:
                folder_date = datetime.datetime.strptime(folder_name, '%Y%m%d').date()
                # Compare dates
                if folder_date < cutoff_date.date():
                    # Delete the entire folder
                    shutil.rmtree(folder_path)
                    dirs_deleted += 1
                    self.stdout.write(f"Deleted snapshot folder: {folder_name}")
                elif folder_date == cutoff_date.date():
                    # Boundary date: delete individual files older than cutoff timestamp
                    cutoff_ts = cutoff_date.timestamp()
                    files_removed = 0
                    for fname in os.listdir(folder_path):
                        fpath = os.path.join(folder_path, fname)
                        try:
                            if os.path.isfile(fpath) and os.path.getmtime(fpath) < cutoff_ts:
                                os.remove(fpath)
                                files_removed += 1
                        except OSError:
                            pass
                    
                    if files_removed > 0:
                        self.stdout.write(f"Cleaned {files_removed} old files in boundary folder: {folder_name}")
                        
                    # If folder is empty, remove it
                    if not os.listdir(folder_path):
                        os.rmdir(folder_path)
                        dirs_deleted += 1
                        self.stdout.write(f"Deleted empty snapshot folder: {folder_name}")
            except ValueError:
                # Skip folders that don't match date format
                continue
                
        self.stdout.write(self.style.SUCCESS(f"Deleted {dirs_deleted} snapshot folders"))

        def safe_delete_video(path_str):
            try:
                p = Path(str(path_str))
                if not p.exists() or not p.is_file():
                    return False
                if p.suffix.lower() not in {'.mp4', '.avi', '.mov', '.mkv'}:
                    return False
                allowed_roots = []
                try:
                    allowed_roots.append((Path(str(settings.MEDIA_ROOT)) / 'uploads' / 'videos').resolve())
                except Exception:
                    pass
                try:
                    base_dir = getattr(settings, 'BASE_DIR', None)
                    drive = Path(str(base_dir)).drive if base_dir else ''
                    if drive:
                        allowed_roots.append(Path(f"{drive}/lpr_media/uploads/videos").resolve())
                except Exception:
                    pass
                rp = p.resolve()
                if allowed_roots and not any(str(rp).lower().startswith(str(root).lower()) for root in allowed_roots):
                    return False
                p.unlink()
                return True
            except Exception:
                return False

        deleted_video_files = 0
        deleted_video_records = 0

        qs = MonitorCamera.objects.filter(source_type='file', created_at__lt=cutoff_date)
        for cam in qs:
            if safe_delete_video(cam.source_address):
                deleted_video_files += 1
        deleted_video_records, _ = qs.delete()

        self.stdout.write(self.style.SUCCESS(f"Deleted {deleted_video_records} uploaded video device records"))
        self.stdout.write(self.style.SUCCESS(f"Deleted {deleted_video_files} uploaded video files"))

        try:
            base_dir = getattr(settings, 'BASE_DIR', None)
            drive = Path(str(base_dir)).drive if base_dir else ''
            if drive:
                spool_dir = Path(f"{drive}/lpr_media/uploads/videos")
                if spool_dir.exists():
                    cutoff_ts = cutoff_date.timestamp()
                    for fp in spool_dir.glob('*'):
                        try:
                            if not fp.is_file():
                                continue
                            if fp.suffix.lower() not in {'.mp4', '.avi', '.mov', '.mkv'}:
                                continue
                            if fp.stat().st_mtime < cutoff_ts:
                                fp.unlink()
                                deleted_video_files += 1
                        except Exception:
                            continue
        except Exception:
            pass
