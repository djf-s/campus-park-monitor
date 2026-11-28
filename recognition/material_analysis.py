"""Private, offline material analysis. Never call live processors or ORM writers."""
import logging
import math
import mimetypes
import os
import re
import shutil
import sqlite3
import time
import uuid
from contextlib import closing, contextmanager
from pathlib import Path

from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.core.exceptions import ImproperlyConfigured
from django.http import FileResponse, Http404, HttpResponse, JsonResponse, StreamingHttpResponse
from django.shortcuts import redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.csrf import csrf_protect
from django.views.decorators.http import require_GET, require_http_methods, require_safe

logger = logging.getLogger(__name__)
IMAGE_TYPES = {'.jpg': 'JPEG', '.jpeg': 'JPEG', '.png': 'PNG', '.webp': 'WEBP'}
VIDEO_TYPES = {'.mp4', '.avi', '.mov', '.mkv'}
LABELS = {'plate': '车牌', 'person': '行人', 'vehicle': '车辆',
          'wearing_helmet': '佩戴头盔', 'no_helmet': '疑似未戴头盔', 'unknown': '头盔状态未知'}
ASSET_TYPES = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', '.webp': 'image/webp'}
TIMELINE_LIMIT, KEYFRAME_LIMIT = 48, 12
PREVIEW_TYPES = {'.mp4': 'video/mp4', '.mov': 'video/quicktime'}


def storage_root():
    configured = getattr(settings, 'MATERIAL_ANALYSIS_ROOT', None) or os.environ.get('MATERIAL_ANALYSIS_ROOT')
    root = Path(configured or (Path(settings.BASE_DIR).parent / '.lpr_material_analysis')).resolve()
    for value in (settings.BASE_DIR, settings.MEDIA_ROOT, settings.STATIC_ROOT, *settings.STATICFILES_DIRS):
        if isinstance(value, (list, tuple)):
            value = value[1]
        if value:
            public = Path(value).resolve()
            if root == public or public in root.parents or root in public.parents:
                raise ImproperlyConfigured('MATERIAL_ANALYSIS_ROOT must be separate from the application and public files.')
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


@contextmanager
def database():
    import json
    with closing(sqlite3.connect(storage_root() / 'jobs.sqlite3', timeout=10)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute('''CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL, kind TEXT NOT NULL,
            source TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'queued', created REAL NOT NULL,
            frames INTEGER NOT NULL DEFAULT 0, estimate INTEGER, position REAL NOT NULL DEFAULT 0,
            report TEXT, error TEXT NOT NULL DEFAULT ''
        )''')
        conn.execute('CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(state, created)')
        conn.execute('CREATE INDEX IF NOT EXISTS jobs_owner ON jobs(owner, created)')
        with conn:
            yield conn


def upload_limit():
    return int(getattr(settings, 'MATERIAL_ANALYSIS_MAX_BYTES', 200 * 1024 * 1024))


class MaterialError(Exception):
    """An error safe to show to the upload owner."""


def enqueue(owner, upload):
    name = str(upload.name).replace('\\', '/').rsplit('/', 1)[-1][:255]
    suffix = Path(name).suffix.lower()
    if suffix not in IMAGE_TYPES and suffix not in VIDEO_TYPES:
        raise MaterialError('请选择 JPG、PNG、WebP 图片，或 MP4、AVI、MOV、MKV 视频。')
    if not 0 < upload.size <= upload_limit():
        raise MaterialError('文件为空或超过上传大小限制。')
    job_id = str(uuid.uuid4())
    folder = storage_root() / job_id
    folder.mkdir(mode=0o700)
    source = 'original' + suffix
    try:
        with (folder / source).open('xb') as output:
            size = 0
            for chunk in upload.chunks():
                size += len(chunk)
                if size > upload_limit():
                    raise MaterialError('文件超过上传大小限制。')
                output.write(chunk)
            if not size:
                raise MaterialError('文件为空。')
            output.flush()
            os.fsync(output.fileno())
        with database() as conn:
            conn.execute('INSERT INTO jobs(id,owner,name,kind,source,created) VALUES(?,?,?,?,?,?)',
                         (job_id, str(owner), name, 'image' if suffix in IMAGE_TYPES else 'video', source, time.time()))
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return job_id


def owned_job(owner, job_id):
    import json
    with database() as conn:
        row = conn.execute('SELECT * FROM jobs WHERE id=? AND owner=?', (str(job_id), str(owner))).fetchone()
    if row is None:
        raise Http404('未找到材料任务。')
    job = dict(row)
    job['report'] = json.loads(job['report']) if job['report'] else None
    return job


def progress_payload(job):
    estimate = job['estimate']
    percent = (100 if job['state'] == 'completed' else
               min(99, 100 * job['frames'] // estimate) if estimate else None)
    return {'state': job['state'], 'frames': job['frames'], 'estimated_frames': estimate,
            'position_seconds': job['position'], 'percent': percent, 'error': job['error']}


@login_required
@never_cache
@csrf_protect
@require_http_methods(['GET', 'POST'])
def upload_center(request):
    error = ''
    active_kind = 'image'
    if request.method == 'POST':
        if request.POST.get('material_kind') == 'video':
            active_kind = 'video'
        uploads = request.FILES.getlist('material')
        if len(uploads) != 1:
            error = '请每次选择一个图片或视频。'
        else:
            try:
                job_id = enqueue(request.user.pk, uploads[0])
            except MaterialError as exc:
                error = str(exc)
            else:
                return redirect('material_report', job_id=job_id)
    with database() as conn:
        jobs = [dict(row) for row in conn.execute('''SELECT id,name,kind,state,created FROM jobs
                               WHERE owner=? ORDER BY created DESC LIMIT 30''', (str(request.user.pk),))]
    return render(request, 'recognition/material_upload.html', {'jobs': jobs, 'error': error,
                   'active_kind': active_kind,
                   'max_mib': upload_limit() // (1024 * 1024)}, status=400 if error else 200)


@login_required
@never_cache
@require_GET
def material_report(request, job_id):
    job = owned_job(request.user.pk, job_id)
    preview_type = PREVIEW_TYPES.get(Path(job['source']).suffix.lower())
    return render(request, 'recognition/material_report.html', {
        'job': job, 'progress': progress_payload(job), 'preview_type': preview_type,
        'active_kind': job['kind'], 'max_mib': upload_limit() // (1024 * 1024),
    })


@login_required
@never_cache
@require_GET
def material_status(request, job_id):
    return JsonResponse(progress_payload(owned_job(request.user.pk, job_id)))


def _video_response(request, path, content_type):
    """Serve a single byte range so the browser can seek without buffering the whole file."""
    size = path.stat().st_size
    requested = request.headers.get('Range')
    if not requested:
        response = FileResponse(path.open('rb'), content_type=content_type)
    else:
        match = re.fullmatch(r'bytes=([0-9]{0,19})-([0-9]{0,19})', requested)
        start, end = size, size - 1
        if match:
            first, last = match.groups()
            if first:
                start = int(first)
                if last:
                    end = min(end, int(last))
            elif last and int(last) > 0:
                start = max(0, size - int(last))
        if start > end:
            response = HttpResponse(status=416)
            response['Content-Range'] = f'bytes */{size}'
        else:
            length = end - start + 1

            def chunks():
                remaining = length
                with path.open('rb') as stream:
                    stream.seek(start)
                    while remaining:
                        chunk = stream.read(min(remaining, 64 * 1024))
                        if not chunk:
                            break
                        remaining -= len(chunk)
                        yield chunk

            response = StreamingHttpResponse(chunks(), content_type=content_type, status=206)
            response['Content-Range'] = f'bytes {start}-{end}/{size}'
            response['Content-Length'] = str(length)
    response['Accept-Ranges'] = 'bytes'
    return response


@login_required
@never_cache
@require_safe
def material_asset(request, job_id, asset):
    job = owned_job(request.user.pk, job_id)
    report = job['report'] or {}
    if asset == 'preview' and job['kind'] == 'video' and job['state'] == 'completed':
        filename = job['source']
        media_type = PREVIEW_TYPES.get(Path(filename).suffix.lower())
        if not media_type:
            raise Http404('该格式仅提供关键帧。')
        try:
            response = _video_response(request, storage_root() / job['id'] / filename, media_type)
        except FileNotFoundError as exc:
            raise Http404('未找到素材文件。') from exc
        response['X-Content-Type-Options'] = 'nosniff'
        response['Cross-Origin-Resource-Policy'] = 'same-origin'
        return response
    if asset == 'original':
        filename, download_name = job['source'], job['name']
        inline = job['kind'] == 'image' and job['state'] == 'completed'
    elif job['state'] == 'completed' and asset == 'annotated' and job['kind'] == 'image':
        filename, download_name, inline = 'annotated.jpg', 'annotated.jpg', True
    elif (job['state'] == 'completed' and re.fullmatch(r'keyframe-[0-9]+\.jpg', asset)
          and any(item['asset'] == asset for item in report.get('keyframes', []))):
        filename, download_name, inline = asset, asset, True
    else:
        raise Http404('未找到材料文件。')
    try:
        stream = (storage_root() / job['id'] / filename).open('rb')
    except FileNotFoundError as exc:
        raise Http404('未找到材料文件。') from exc
    content_type = ASSET_TYPES[Path(filename).suffix] if inline else 'application/octet-stream'
    response = FileResponse(stream, as_attachment=not inline, filename=download_name, content_type=content_type)
    response['X-Content-Type-Options'] = 'nosniff'
    response['Cross-Origin-Resource-Policy'] = 'same-origin'
    return response


def _positive(value):
    return value if math.isfinite(value) and value > 0 else None


def _counts(detections):
    counts = {key: 0 for key in LABELS}
    for item in detections:
        counts[item['kind']] += 1
    return counts


def _rows(counts):
    return [{'label': LABELS[key], 'count': count} for key, count in counts.items()]


def _image(frame, path, detections, cv2):
    canvas = frame.copy()
    colors = {'plate': (225, 195, 55), 'no_helmet': (65, 80, 240), 'wearing_helmet': (75, 195, 90)}
    height, width = canvas.shape[:2]
    for item in detections:
        x1, y1, x2, y2 = item['box']
        color = colors.get(item['kind'], (220, 135, 60))
        x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
        y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, item['kind'].replace('_', ' '), (x1, max(13, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode('.jpg', canvas)
    if not ok:
        raise MaterialError('无法保存标注图。')
    path.write_bytes(encoded.tobytes())


def _record_progress(job_id, frames, estimate=None, position=0):
    with database() as conn:
        conn.execute('UPDATE jobs SET frames=?, estimate=?, position=? WHERE id=? AND state=\'running\'',
                     (frames, estimate, position, job_id))


class LocalDetector:
    def __init__(self):
        from .core.model_loader import ModelLoader
        self.loader = ModelLoader()
        self.models = self.loader.get_models()
        self.flow = self.loader.get_flow_model()
        self.helmet = self.loader.get_helmet_detector()
        if any(model is None for model in (self.models['detect_model'], self.models['plate_rec_model'],
                                           self.flow, self.helmet)) or not self.helmet.initialized:
            raise MaterialError('本地识别模型未就绪，请联系管理员检查模型权重。')

    def __call__(self, frame):
        import numpy as np
        import torch
        from .core.helmet_detector import detect_coco_objects
        from .core.plate_recognition.plate_rec import get_plate_result
        from .core.utils.datasets import letterbox
        from .core.utils.general import non_max_suppression_face, scale_coords
        models = self.models
        device = models['device']
        with self.loader.inference_lock, torch.inference_mode():
            objects = detect_coco_objects(self.flow, device, frame, 640, 0.25, 0.45, [0, 1, 2, 3, 5, 7])
            results = [{'kind': 'person' if obj['class_id'] == 0 else 'vehicle',
                        'box': [int(v) for v in obj['box']]} for obj in objects]
            results.extend({'kind': hit['status'], 'box': [int(v) for v in hit['box']]}
                           for hit in self.helmet.detect(frame, objects=objects) if hit['status'] in LABELS)
            pixels = letterbox(frame, new_shape=640)[0][:, :, ::-1].transpose(2, 0, 1)
            tensor = torch.from_numpy(np.ascontiguousarray(pixels)).to(device).float().unsqueeze(0) / 255.0
            for plates in non_max_suppression_face(models['detect_model'](tensor)[0], 0.3, 0.45):
                if len(plates):
                    plates[:, :4] = scale_coords(tensor.shape[2:], plates[:, :4], frame.shape).round()
                for plate in plates.tolist():
                    x1, y1, x2, y2 = map(int, plate[:4])
                    height, width = frame.shape[:2]
                    x1, x2, y1, y2 = max(0, x1), min(width, x2), max(0, y1), min(height, y2)
                    if x2 > x1 and y2 > y1:
                        text = get_plate_result(frame[y1:y2, x1:x2], device, models['plate_rec_model'], is_color=True)
                        results.append({'kind': 'plate', 'box': [x1, y1, x2, y2], 'text': str(text or '')})
        return results


def _plate_texts(detections):
    return list(dict.fromkeys(item['text'] for item in detections if item['kind'] == 'plate' and item.get('text')))[:30]


def analyze(job, detect):
    import cv2
    folder = storage_root() / job['id']
    source = folder / job['source']
    if job['kind'] == 'image':
        from PIL import Image, ImageOps, UnidentifiedImageError
        import numpy as np
        try:
            with Image.open(source) as image:
                if image.format != IMAGE_TYPES[source.suffix] or image.width * image.height > 25_000_000:
                    raise MaterialError('图片格式与扩展名不符，或图片尺寸过大。')
                if getattr(image, 'is_animated', False):
                    raise MaterialError('暂不支持动画图片，请上传静态图片或视频。')
                frame = cv2.cvtColor(np.asarray(ImageOps.exif_transpose(image).convert('RGB')), cv2.COLOR_RGB2BGR)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            raise MaterialError('无法读取图片，请确认文件完整且格式受支持。') from exc
        detections = detect(frame)
        _image(frame, folder / 'annotated.jpg', detections, cv2)
        _record_progress(job['id'], 1, 1)
        return {'counts': _rows(_counts(detections)), 'plates': _plate_texts(detections)}
    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            raise MaterialError('无法打开视频，请确认文件完整且编码受支持。')
        return _analyze_video(job, folder, cap, detect, cv2)
    finally:
        cap.release()


def _analyze_video(job, folder, cap, detect, cv2):
    fps = _positive(cap.get(cv2.CAP_PROP_FPS))
    frame_count = _positive(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    estimate = max(1, int(frame_count)) if frame_count else None
    frames, position = 0, 0.0
    timeline, keyframes, flagged = [], [], []
    previous_flag = False
    timeline_stride = keyframe_stride = 1
    peaks = _counts([])
    next_update = 0
    last = None

    def add_keyframe(entry, frame, detections):
        basename = f'keyframe-{entry["frame"]}.jpg'
        scale = min(1.0, 960 / max(frame.shape[:2]))
        if scale < 1:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            detections = [dict(item, box=[round(v * scale) for v in item['box']]) for item in detections]
        _image(frame, folder / basename, detections, cv2)
        keyframes.append(dict(entry, asset=basename))

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame is None or not frame.size:
            raise MaterialError('视频包含无法解码的画面。')
        frames += 1
        stamp = _positive(cap.get(cv2.CAP_PROP_POS_MSEC))
        if stamp is not None and stamp / 1000 > position:
            position = stamp / 1000
        elif fps:
            position = max(position, (frames - 1) / fps)
        detections = detect(frame)
        counts = _counts(detections)
        peaks = {key: max(peaks[key], count) for key, count in counts.items()}
        seconds = round(position, 2) if fps or stamp is not None else None
        entry = {'frame': frames, 'seconds': seconds, 'counts': _rows(counts),
                 'plates': _plate_texts(detections)}
        if counts.get('no_helmet'):
            entry['helmet_alert'] = True
            if not previous_flag and len(flagged) < 12:
                # Keep brief suspected hits even when the overview timeline is thinned.
                flagged.append(entry)
        previous_flag = bool(counts.get('no_helmet'))
        last = entry, frame, detections
        if (frames - 1) % timeline_stride == 0:
            timeline.append(entry)
            if len(timeline) >= TIMELINE_LIMIT:
                timeline_stride *= 2
                timeline = timeline[::2]
        if (frames - 1) % keyframe_stride == 0:
            add_keyframe(*last)
            if len(keyframes) >= KEYFRAME_LIMIT:
                keyframe_stride *= 2
                for removed in keyframes[1::2]:
                    (folder / removed['asset']).unlink()
                keyframes = keyframes[::2]
        now = time.monotonic()
        if now >= next_update:
            _record_progress(job['id'], frames, estimate, round(position, 2))
            next_update = now + 0.75
    if not frames:
        raise MaterialError('未能解码任何视频画面。')
    if estimate and frames + 1 < estimate:
        raise MaterialError('视频在预计结束位置前停止解码，结果未标为完成。')
    if timeline[-1]['frame'] != frames:
        timeline.append(last[0])
    if keyframes[-1]['frame'] != frames:
        add_keyframe(*last)
    _record_progress(job['id'], frames, estimate, round(position, 2))
    merged = {entry['frame']: entry for entry in (*timeline, *flagged)}
    return {'counts': _rows(peaks), 'timeline': [merged[key] for key in sorted(merged)], 'keyframes': keyframes,
            'has_timestamps': bool(fps or position)}


@contextmanager
def worker_lock():
    path = storage_root() / 'worker.lock'
    with path.open('a+b') as handle:
        if os.fstat(handle.fileno()).st_size == 0:
            handle.write(b'0')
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
            raise MaterialError('已有材料分析 worker 正在运行，或无法取得 worker 锁。') from exc
        yield  # The OS releases the lock when the handle closes, including after a process exit.


def _claim():
    with database() as conn:
        conn.execute('BEGIN IMMEDIATE')
        row = conn.execute("SELECT * FROM jobs WHERE state='queued' ORDER BY created, id LIMIT 1").fetchone()
        if row:
            conn.execute("UPDATE jobs SET state='running',frames=0,estimate=NULL,position=0 WHERE id=?", (row['id'],))
    return dict(row) if row else None


def run_worker(*, once=False, interval=2, detector=None):
    import json
    with worker_lock():
        with database() as conn:
            conn.execute("UPDATE jobs SET state='queued',frames=0,estimate=NULL,position=0 WHERE state='running'")
        while True:
            job = _claim()
            if job is None:
                if once:
                    return False
                time.sleep(interval)
                continue
            try:
                folder = storage_root() / job['id']
                for stale in folder.glob('keyframe-*.jpg'):
                    if re.fullmatch(r'keyframe-[0-9]+\.jpg', stale.name):
                        stale.unlink()
                if detector is None:
                    detector = LocalDetector()
                report = analyze(job, detector)
                with database() as conn:
                    conn.execute("UPDATE jobs SET state='completed',report=?,error='' WHERE id=?",
                                 (json.dumps(report, ensure_ascii=False), job['id']))
            except Exception as exc:
                logger.exception('Offline material job %s failed', job['id'])
                error = str(exc) if isinstance(exc, MaterialError) else '材料分析失败，请联系管理员查看 worker 日志。'
                with database() as conn:
                    conn.execute("UPDATE jobs SET state='failed',error=? WHERE id=?", (error, job['id']))
            if once:
                return True
