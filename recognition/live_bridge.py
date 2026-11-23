"""Single-host, read-only-to-web handoff for live frames and status."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import time

from django.conf import settings

FRESH_SECONDS = 10
MAX_HEADER_SIZE = 256 * 1024


def runtime_dir():
    return Path(os.environ.get('LPR_LIVE_RUNTIME_DIR') or Path(settings.BASE_DIR) / 'logs' / 'live_runtime')


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf-8')


def _write(path, *chunks):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix='.live-')
    try:
        with os.fdopen(fd, 'wb') as stream:
            for chunk in chunks:
                stream.write(chunk)
        for attempt in range(4):
            try:
                os.replace(temp_name, path)
                break
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.01)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp_name)


def _read_json(path):
    try:
        data = json.loads(path.read_bytes())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _fresh(stamp, now):
    return isinstance(stamp, (int, float)) and 0 <= now - stamp <= FRESH_SECONDS


def camera_signature(camera):
    # Include all settings consumed by the worker, without exposing source URLs.
    profile = camera.camera_profile() if hasattr(camera, 'camera_profile') else {
        field.attname: getattr(camera, field.attname)
        for field in camera._meta.concrete_fields
        if field.name not in {
            'status', 'last_heartbeat', 'online_since', 'error_message', 'name', 'created_at',
        }
    }
    return hashlib.sha256(_json(profile)).hexdigest() if isinstance(profile, str) else hashlib.sha256(
        json.dumps(profile, sort_keys=True, default=str, ensure_ascii=False).encode('utf-8')
    ).hexdigest()


class LiveBridge:
    def __init__(self, directory=None):
        self.directory = Path(directory) if directory is not None else runtime_dir()

    @contextlib.contextmanager
    def owner_lock(self):
        """OS releases the single-host worker lock even after a crash."""
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / 'worker.lock').open('a+b') as handle:
            if os.fstat(handle.fileno()).st_size == 0:
                handle.write(b'\0')
                handle.flush()
            handle.seek(0)
            try:
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise WorkerAlreadyRunning from exc
            yield  # Closing the descriptor releases the lock.

    def publish_worker(self, epoch, *, online=True):
        _write(self.directory / 'worker.json', _json({'epoch': epoch, 'time': time.time(), 'online': online}))

    def worker(self, now=None):
        record = _read_json(self.directory / 'worker.json')
        now = time.time() if now is None else now
        return record if record.get('online') and record.get('epoch') and _fresh(record.get('time'), now) else {}

    def publish_state(self, camera_id, epoch, signature, status, **details):
        record = dict(details, epoch=epoch, signature=signature, status=status)
        _write(self.directory / f'camera-{camera_id}.json', _json(record))

    def publish_frame(self, camera_id, epoch, signature, version, captured_at, raw, annotated):
        header = _json(dict(epoch=epoch, signature=signature, version=version, captured_at=captured_at, raw_size=len(raw)))
        _write(self.directory / f'camera-{camera_id}.jpegpacket', struct.pack('!I', len(header)), header, raw, annotated)

    def finished_file(self, camera_id, signature):
        record = _read_json(self.directory / f'camera-{camera_id}.json')
        if record.get('signature') == signature and record.get('status') in ('ended', 'failed'):
            return record
        return None

    def remove_camera(self, camera_id):
        for suffix in ('json', 'jpegpacket'):
            with contextlib.suppress(FileNotFoundError):
                (self.directory / f'camera-{camera_id}.{suffix}').unlink()

    def state(self, camera, *, worker=None, now=None):
        if camera.is_deleted or not camera.is_active:
            return {'status': 'paused'}
        now = time.time() if now is None else now
        worker = self.worker(now) if worker is None else worker
        if not worker:
            return {'status': 'offline', 'message': '实时识别进程未运行或心跳已过期'}
        record = _read_json(self.directory / f'camera-{camera.id}.json')
        if record.get('epoch') != worker['epoch'] or record.get('signature') != camera_signature(camera):
            return {'status': 'connecting'}
        if record.get('status') == 'live' and not _fresh(record.get('captured_at'), now):
            return {'status': 'offline', 'message': '摄像头画面已过期'}
        return record

    def frame(self, camera, *, annotated=True, now=None):
        now = time.time() if now is None else now
        worker = self.worker(now)
        state = self.state(camera, worker=worker, now=now)
        if state.get('status') != 'live':
            return None
        try:
            with (self.directory / f'camera-{camera.id}.jpegpacket').open('rb') as stream:
                header_size, = struct.unpack('!I', stream.read(4))
                if header_size > MAX_HEADER_SIZE:
                    return None
                header = json.loads(stream.read(header_size))
                if (header['epoch'] != worker['epoch'] or header['signature'] != state['signature']
                        or not _fresh(header['captured_at'], now)):
                    return None
                size = header['raw_size']
                if annotated:
                    stream.seek(size, os.SEEK_CUR)
                    return stream.read() or None
                return stream.read(size) or None
        except (OSError, ValueError, KeyError, TypeError, struct.error):
            return None


class WorkerAlreadyRunning(Exception):
    pass
