"""Single-host monitor supervisor. The web process does not open video sources."""
from dataclasses import dataclass, field
import logging
from threading import Event, Thread
import time
from uuid import uuid4

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import close_old_connections
from django.utils import timezone

from recognition.core.scheduler import CleanupScheduler
from recognition.event_history import PENDING, record_alarm
from recognition.live_bridge import FRESH_SECONDS, LiveBridge, WorkerAlreadyRunning, camera_signature
from recognition.models import AlarmEvent, EventType, MonitorCamera


logger = logging.getLogger(__name__)
TERMINAL = {'ended', 'failed'}
RETRY_SECONDS = 4


def _live_results(processor, *, async_analysis, now):
    detections = []
    emitted = {'plate': 0, 'helmet': 0}
    for detection in processor.last_detections:
        kind = detection['kind']
        if kind not in emitted or emitted[kind] >= 12:
            continue
        if async_analysis and not 0 <= now - detection['timestamp'] <= FRESH_SECONDS:
            continue
        confidence = detection['confidence']
        detections.append({
            'kind': kind, 'label': str(detection['label'])[:32],
            'confidence': float(confidence) if confidence is not None and 0 <= confidence <= 1 else None,
        })
        emitted[kind] += 1

    counts = {}
    analyzed_at = processor.flow_analyzed_at
    if analyzed_at is not None and 0 <= time.time() - analyzed_at <= FRESH_SECONDS:
        stats = processor.session_flow_stats.copy()
        counts = {'person': stats['person'], 'vehicle': stats['vehicle']}
    return {'detections': detections, 'counts': counts}


@dataclass
class CameraJob:
    camera: MonitorCamera
    signature: str
    bridge: LiveBridge
    epoch: str
    stop: Event = field(default_factory=Event)
    thread: Thread | None = None
    processor: object = None

    def publish_state(self, status, **details):
        self.bridge.publish_state(self.camera.pk, self.epoch, self.signature, status, **details)

    def request_stop(self):
        self.stop.set()
        if self.processor is not None:
            self.processor.stop()

    def _device_event(self, reason):
        if AlarmEvent.objects.filter(camera=self.camera, event_type=EventType.DEVICE, status__in=PENDING).exists():
            return
        record_alarm(
            camera=self.camera, event_type=EventType.DEVICE,
            message='设备异常', reason=reason,
            dedupe_key=f'device:{self.camera.pk}:{uuid4().hex}',
        )

    def run(self):
        try:
            import cv2
            from recognition.core.video_processor import VideoProcessor

            offline_reported = False
            while not self.stop.is_set():
                version = uuid4().hex
                last_publish = float('-inf')
                frame_seq = 0
                c = self.camera

                def publish_frame(raw, annotated, captured_at):
                    nonlocal last_publish, frame_seq, offline_reported
                    now = time.monotonic()
                    if self.stop.is_set() or now - last_publish < 0.2:
                        return
                    opts = [cv2.IMWRITE_JPEG_QUALITY, 80]
                    raw_ok, raw_jpeg = cv2.imencode('.jpg', raw, opts)
                    annotated_ok, annotated_jpeg = cv2.imencode('.jpg', annotated, opts)
                    if not raw_ok or not annotated_ok:
                        return
                    last_publish = now
                    frame_seq += 1
                    frame_version = f'{version}-{frame_seq}'
                    self.bridge.publish_frame(
                        self.camera.pk, self.epoch, self.signature, frame_version, captured_at,
                        raw_jpeg.tobytes(), annotated_jpeg.tobytes(),
                    )
                    results = _live_results(
                        self.processor, async_analysis=c.run_mode == 'play_first' and c.source_type != 'file', now=now,
                    )
                    self.publish_state('live', version=frame_version, captured_at=captured_at, **results)
                    offline_reported = False

                try:
                    self.publish_state('connecting')
                    close_old_connections()
                    self.processor = VideoProcessor(self.camera.source_address, camera_id=self.camera.pk)
                    self.processor.update_params(
                        brightness=c.brightness, contrast=c.contrast, saturation=c.saturation, sharpness=c.sharpness,
                        roi=tuple(map(int, c.roi_area.split(','))) if c.roi_area else None,
                        target_fps=c.target_fps, run_mode=c.run_mode,
                    )
                    if self.stop.is_set():
                        return
                    status, message = self.processor.run_live(publish_frame, is_file=c.source_type == 'file')
                except Exception:
                    logger.exception('Analysis failed for camera %s', self.camera.pk)
                    status, message = 'offline', '视频源或识别进程发生错误'
                finally:
                    self.processor = None
                if self.stop.is_set():
                    return

                self.publish_state(status, message=message)
                if status in {'offline', 'failed'}:
                    MonitorCamera.objects.filter(pk=self.camera.pk, is_active=True, is_deleted=False).update(
                        status='error', last_heartbeat=timezone.now(), error_message=message,
                    )
                    if not offline_reported:
                        self._device_event(message)
                        offline_reported = True
                if status in TERMINAL or self.stop.wait(RETRY_SECONDS):
                    return
        finally:
            close_old_connections()


class Command(BaseCommand):
    help = 'Continuously analyze enabled devices and publish read-only live frames.'

    def handle(self, **options):
        bridge = LiveBridge()
        try:
            with bridge.owner_lock():
                scheduler = CleanupScheduler()
                if settings.LPR_SCHEDULE_CLEANUP:
                    scheduler.start()
                try:
                    self._serve(bridge)
                finally:
                    scheduler.stop()
        except WorkerAlreadyRunning as exc:
            raise CommandError('A live worker is already running on this host.') from exc

    def _serve(self, bridge):
        epoch = uuid4().hex
        jobs = {}
        self.stdout.write('Live worker started.')
        try:
            while True:
                bridge.publish_worker(epoch)
                close_old_connections()
                try:
                    cameras = {c.pk: c for c in MonitorCamera.objects.filter(is_active=True, is_deleted=False)}
                except Exception:
                    logger.exception('Could not reconcile enabled devices')
                    time.sleep(2)
                    continue
                signatures = {key: camera_signature(camera) for key, camera in cameras.items()}
                for key, job in list(jobs.items()):
                    if signatures.get(key) != job.signature:
                        job.request_stop()
                        if not job.thread.is_alive():
                            bridge.remove_camera(key)
                            del jobs[key]
                    elif not job.thread.is_alive() and bridge.state(cameras[key]).get('status') not in TERMINAL:
                        del jobs[key]
                for key, camera in cameras.items():
                    if key in jobs:
                        continue
                    signature = signatures[key]
                    if camera.source_type == 'file' and (terminal := bridge.finished_file(key, signature)):
                        bridge.publish_state(key, epoch, signature, terminal['status'], message=terminal.get('message', ''))
                        continue
                    job = jobs[key] = CameraJob(camera, signature, bridge, epoch)
                    job.thread = Thread(target=job.run, name=f'camera-{key}', daemon=True)
                    job.thread.start()
                time.sleep(1)
        except KeyboardInterrupt:
            self.stdout.write('Live worker stopping.')
        finally:
            bridge.publish_worker(epoch, online=False)
            for job in jobs.values():
                job.request_stop()
            for job in jobs.values():
                job.thread.join()
