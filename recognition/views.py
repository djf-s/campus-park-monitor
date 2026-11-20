from django.shortcuts import render, redirect, get_object_or_404
from django.templatetags.static import static
import shutil
import tempfile
import io
import zipfile
import re
from pathlib import Path
from django.core.management import call_command
from django.http import FileResponse, StreamingHttpResponse, JsonResponse, HttpResponse
from django.views.decorators.http import require_http_methods
from django.contrib.auth.decorators import login_required, user_passes_test
from django.contrib import messages
from django.utils import timezone
from django.db import models
from django.db.models import Count
from django.db.models.functions import TruncHour, TruncDate, TruncWeek, TruncMonth
from .models import MonitorCamera, RecognitionEvent, AlarmEvent, AlarmRule, AlarmSuppression, AlarmSound, TrafficFlowStat, ParkingLot, ParkingHistory, HelmetViolation, SystemConfig
from .forms import AlarmRuleForm, MonitorCameraForm
from .core.video_processor import FLOW_VEHICLE_TYPES, VideoProcessor
from .core import global_state
from .media_paths import VIDEO_SUFFIXES, get_video_spool_dir, resolve_video_path, safe_delete_uploaded_video
import subprocess
import threading
import csv
import datetime
import json
import base64
import os

# --- Permissions ---
def is_admin(user):
    return user.is_active and (user.is_superuser or getattr(user, 'role', '') == 'admin')

def admin_required(function=None):
    """
    Decorator for views that checks that the user is logged in and is an admin.
    """
    actual_decorator = user_passes_test(
        is_admin,
        login_url='/', # Redirect to home (or login) if not admin
        redirect_field_name=None
    )
    if function:
        return actual_decorator(function)
    return actual_decorator

@login_required
@require_http_methods(["GET"])
def get_alarm_sounds(request):
    sounds = AlarmSound.objects.all().order_by('-is_default', '-created_at')
    data = []
    
    # 本地提示音，不依赖第三方站点
    data.append({
        'id': 'default_online',
        'name': '系统默认',
        'url': static('sounds/alarm.wav'),
        'is_custom': False
    })
    
    for s in sounds:
        data.append({
            'id': s.id,
            'name': s.name,
            'url': s.file.url,
            'is_custom': True
        })
        
    return JsonResponse({'status': 'success', 'sounds': data})

@login_required
@admin_required
@require_http_methods(['POST'])
def upload_alarm_sound(request):
    if request.method == 'POST' and request.FILES.get('file'):
        try:
            audio_file = request.FILES['file']
            # 简单的文件类型检查
            if not audio_file.name.lower().endswith(('.mp3', '.wav', '.ogg')):
                 return JsonResponse({'status': 'error', 'message': '仅支持 mp3, wav, ogg 格式'}, status=400)
                 
            # 如果没有名字，使用文件名
            if audio_file.size > 10 * 1024 * 1024:
                return JsonResponse({'status': 'error', 'message': '告警音频不能超过 10 MB'}, status=400)
            name = (request.POST.get('name') or audio_file.name)[:100]
            
            sound = AlarmSound.objects.create(name=name, file=audio_file)
            
            return JsonResponse({
                'status': 'success', 
                'sound': {
                    'id': sound.id,
                    'name': sound.name,
                    'url': sound.file.url
                }
            })
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    return JsonResponse({'status': 'error', 'message': 'Invalid request'}, status=400)

@login_required
@admin_required
@require_http_methods(['POST'])
def delete_alarm_sound(request, pk):
    if request.method == 'POST':
        try:
            sound = AlarmSound.objects.get(pk=pk)
            # 删除文件
            if sound.file:
                if os.path.isfile(sound.file.path):
                    os.remove(sound.file.path)
            sound.delete()
            return JsonResponse({'status': 'success'})
        except AlarmSound.DoesNotExist:
            return JsonResponse({'status': 'error', 'message': 'Sound not found'}, status=404)
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)
import cv2
import numpy as np
import uuid
from django.conf import settings
from django.views.decorators.http import require_GET
import time
import logging


# Runtime registry is local to the Django process serving the streams.
processors = {}
_processor_lock = threading.RLock()
logger = logging.getLogger(__name__)


def _stop_processor(key):
    with _processor_lock:
        processor = processors.pop(key, None)
        if processor is not None:
            processor.stop()


def _video_references():
    return {
        resolve_video_path(path)
        for path in MonitorCamera.objects.filter(source_type='file').values_list('source_address', flat=True)
    } | {resolve_video_path(p.source) for p in processors.copy().values() if getattr(p, 'source', None)}


def _task_path(task_id):
    try:
        if str(uuid.UUID(task_id)) != task_id:
            return None
    except (ValueError, TypeError, AttributeError):
        return None
    root = get_video_spool_dir(create=False)
    for suffix in VIDEO_SUFFIXES:
        path = root / f'{task_id}{suffix}'
        if path.is_file():
            return path
    return None


def _owns_task(request, task_id):
    return isinstance(task_id, str) and task_id in request.session.get('video_tasks', ())


def _roi(value):
    if not value:
        return None
    parts = tuple(int(x.strip()) for x in value.split(','))
    if len(parts) != 4 or min(parts[:2]) < 0 or min(parts[2:]) <= 0:
        raise ValueError('ROI 格式为 x,y,w,h，宽高须大于 0')
    return parts


_DETECTION_LABELS = {
    'helmet': {
        'no_helmet': '未戴头盔', 'wearing_helmet': '已戴头盔', 'unknown': '头盔状态待确认',
    },
    'flow': {'Person': '行人', 'Car': '汽车', 'Bus': '巴士', 'Truck': '货车'},
}


def _present_detection(det):
    kind = det.get('kind', 'plate')
    plate = det.get('plate') or ''
    label = det.get('label') or plate
    if kind != 'plate':
        translations = _DETECTION_LABELS.get(kind, {})
        label = translations.get(label, translations.get(plate, label))
        if det.get('track_id') is not None and kind == 'flow':
            label = f"{label} #{det['track_id']}"
    return {**det, 'kind': kind, 'label': label, 'plate': plate,
            'confidence': det.get('confidence', det.get('score'))}


def _configure_camera(processor, camera):
    processor.update_params(
        brightness=camera.brightness, contrast=camera.contrast,
        saturation=camera.saturation, sharpness=camera.sharpness,
        roi=_roi(camera.roi_area), target_fps=camera.target_fps,
        run_mode=camera.run_mode,
    )


def _save_uploaded_video(upload, stem):
    suffix = Path(upload.name).suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise ValueError('请选择 MP4、AVI、MOV 或 MKV 视频')
    path = get_video_spool_dir() / (stem + suffix)
    try:
        with path.open('xb') as stream:
            for chunk in upload.chunks():
                stream.write(chunk)
        cap = cv2.VideoCapture(str(path))
        try:
            ok, _ = cap.read()
        finally:
            cap.release()
        if not ok:
            raise ValueError('视频无法读取或编码不受支持')
    except Exception:
        safe_delete_uploaded_video(path)
        raise
    return path

def _make_jpeg_bytes(text):
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(img, text, (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    ok, buf = cv2.imencode('.jpg', img)
    if not ok:
        return b''
    return buf.tobytes()

def _placeholder_stream(message):
    jpg = _make_jpeg_bytes(message)
    while True:
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpg + b'\r\n')
        time.sleep(1.0)


def get_camera_stream(camera):
    with _processor_lock:
        if not MonitorCamera.objects.filter(pk=camera.pk, is_active=True, is_deleted=False).exists():
            return _placeholder_stream('设备未启用')
        processor = processors.get(camera.pk)
        if processor is None:
            processor = VideoProcessor(camera.source_address, camera_id=camera.pk)
            _configure_camera(processor, camera)
            processors[camera.pk] = processor
    return processor.process_stream()


@login_required
@require_GET
def upload_center(request):
    return render(request, 'recognition/upload_center.html')


@login_required
@require_http_methods(['POST'])
def upload_image(request):
    image_file = request.FILES.get('image')
    if not image_file or image_file.size > 20 * 1024 * 1024:
        messages.error(request, '请选择不超过 20 MB 的图片')
        return redirect('upload_center')
    try:
        img = cv2.imdecode(np.frombuffer(image_file.read(), np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        img = None
    if img is None or img.shape[0] * img.shape[1] > 30_000_000:
        messages.error(request, '图片无效或尺寸过大')
        return redirect('upload_center')
    try:
        processed, detections = VideoProcessor().detect_unified(img, still=True)
        ok, buffer = cv2.imencode('.jpg', processed)
        if not ok:
            raise ValueError('结果图片编码失败')
    except Exception:
        logger.exception('Image analysis failed')
        messages.error(request, '图片分析失败，请检查识别服务后重试')
        return redirect('upload_center')
    return render(request, 'recognition/upload_center.html', {
        'processed_image': base64.b64encode(buffer).decode('ascii'),
        'results': [_present_detection(det) for det in detections],
        'people_count': sum(det.get('kind') == 'flow' and det.get('class_id') == 0 for det in detections),
        'vehicle_count': sum(det.get('kind') == 'flow' and det.get('class_id') in FLOW_VEHICLE_TYPES for det in detections),
    })


@login_required
@require_http_methods(['POST'])
def upload_video(request):
    upload = request.FILES.get('video')
    if upload is None:
        messages.error(request, '请选择视频文件')
        return redirect('upload_center')
    task_id = str(uuid.uuid4())
    try:
        _save_uploaded_video(upload, task_id)
    except (ValueError, OSError) as exc:
        messages.error(request, str(exc))
        return redirect('upload_center')
    request.session['video_tasks'] = [*request.session.get('video_tasks', ())[-49:], task_id]
    return render(request, 'recognition/upload_center.html', {'video_task_id': task_id})


@login_required
@require_GET
def video_feed_task(request, task_id):
    if not _owns_task(request, task_id):
        return HttpResponse(status=404)
    with _processor_lock:
        processor = processors.get(task_id)
        if processor is None:
            path = _task_path(task_id)
            if path is None:
                return HttpResponse(status=404)
            processor = VideoProcessor(str(path))
            processor.update_params(run_mode='play_first')
            processors[task_id] = processor
    overlay = request.GET.get('overlay')
    if overlay in {'0', '1'}:
        processor.set_overlay(overlay == '1')
        return JsonResponse({'status': 'ok'})
    if request.GET.get('seek') is not None:
        try:
            processor.seek(float(request.GET['seek']))
        except ValueError:
            return HttpResponse(status=400)
    return StreamingHttpResponse(processor.process_stream(),
                                 content_type='multipart/x-mixed-replace; boundary=frame')


@login_required
@require_GET
def task_detections_api(request, task_id):
    if not _owns_task(request, task_id):
        return JsonResponse({'detections': []}, status=404)
    processor = processors.get(task_id)
    stats = getattr(processor, 'session_flow_stats', {}) or {}
    return JsonResponse({
        'detections': [_present_detection(det) for det in processor.last_detections] if processor else [],
        'timestamp': processor.current_video_time if processor else 0.0,
        'duration': processor.duration if processor else 0.0,
        'people_count': stats.get('person', 0),
        'vehicle_count': stats.get('vehicle', 0),
    })


@login_required
@require_GET
def task_status_api(request, task_id):
    if not _owns_task(request, task_id):
        return JsonResponse({'exists': False}, status=404)
    exists = _task_path(task_id) is not None
    # Upload probes the first frame before a task is issued.
    return JsonResponse({'exists': exists, 'opened': exists, 'first_frame_ok': exists})

@login_required
@require_GET
def monitor_live_api(request):
    """
    聚合所有活跃摄像头的实时状态：
    1. 最新识别结果 (用于侧边栏刷屏)
    2. 当前进度和时长 (用于进度条)
    3. 最新告警信息 (用于弹窗和声音)
    4. 数据库中所有活跃的监控源 (用于前端初始化)
    """
    try:
        data = {}
        active_events = []
        totals = {'person': 0, 'vehicle': 0}
        now = timezone.now()
        suppressed_plates = set(
            AlarmSuppression.objects.filter(end_time__gt=now).values_list('plate', flat=True)
        )
        
        since = now - datetime.timedelta(seconds=30)
        # 获取最近一段时间内未处理的告警
        # 优化：为了避免重复弹窗，前端会检查 alarm.id，但后端也可以做一些过滤
        # 这里返回最近的所有未处理告警，前端负责去重
        recent_alarms_qs = AlarmEvent.objects.filter(
            status='new',
            created_at__gte=since,
            rule__isnull=False
        ).select_related('rule', 'recognition_event', 'recognition_event__camera').order_by('-created_at', '-pk')[:25]

        recent_alarms = []
        for alarm in recent_alarms_qs:
            plate_number = ''
            if getattr(alarm, 'recognition_event', None):
                plate_number = alarm.recognition_event.plate_number
            normalized_plate = (plate_number or '').replace(" ", "").upper()
            if normalized_plate and normalized_plate in suppressed_plates:
                continue
            recent_alarms.append({
                'id': alarm.id,
                'plate': plate_number,
                'message': alarm.message,
                'time': alarm.created_at.strftime('%H:%M:%S'),
                '_sort': alarm.created_at,
                'type': alarm.rule.rule_type
            })
            
        active_cameras = MonitorCamera.objects.filter(is_active=True, is_deleted=False)
        recent_helmets = HelmetViolation.objects.filter(
            timestamp__gte=since, camera__in=active_cameras, is_correct__isnull=True,
        ).select_related('camera').order_by('-timestamp', '-pk')[:15]
        for violation in recent_helmets:
            recent_alarms.append({
                'id': f'helmet:{violation.pk}',
                'plate': '',
                'message': f'{violation.camera.name} · 检测到骑行人员未戴头盔',
                'time': violation.timestamp.strftime('%H:%M:%S'),
                '_sort': violation.timestamp,
                'type': 'helmet',
            })
        recent_alarms.sort(key=lambda item: item.pop('_sort'), reverse=True)
        running = processors.copy()
        for camera in active_cameras:
            cam_id = camera.pk
            processor = running.get(cam_id)
            stats = getattr(processor, 'session_flow_stats', {}) or {}
            people = int(stats.get('person', 0) or 0)
            vehicles = int(stats.get('vehicle', 0) or 0)
            totals['person'] += people
            totals['vehicle'] += vehicles
            data[cam_id] = {
                'timestamp': processor.current_video_time if processor else 0.0,
                'duration': processor.duration if processor else 0.0,
                'name': camera.name,
                'status': camera.status if processor else 'pending',
                'flow_stats': stats,
                'people_count': people,
                'vehicle_count': vehicles,
            }
            if processor is None:
                continue
            for raw_detection in processor.last_detections or ():
                det = _present_detection(raw_detection)
                plate_text = det['plate']
                alarm_type = det.get('alarm_type', 'normal')
                rule_plate = det.get('rule_plate') or plate_text
                alarm_suppressed = (alarm_type in ('plate', 'static')
                                    and str(rule_plate).replace(' ', '').upper() in suppressed_plates)
                confidence = det.get('confidence', det.get('score'))
                active_events.append({
                    'camera_id': cam_id,
                    'kind': det.get('kind', 'plate'),
                    'label': det['label'],
                    'plate': plate_text,
                    'color': det.get('color', ''),
                    'plate_color': det.get('plate_color', ''),
                    'confidence': confidence,
                    'score': round(confidence * 100) if confidence is not None else None,
                    'color_conf': det.get('color_conf', 0),
                    'static_duration': round(det.get('static_duration') or 0.0, 1),
                    'timestamp': det.get('timestamp', 0.0),
                    'alarm_type': alarm_type,
                    'is_new_alarm': bool(det.get('is_new_alarm')) and not alarm_suppressed,
                    'alarm_key': f"{cam_id}:{det.get('timestamp', 0)}:{alarm_type}:{plate_text}",
                })

        # [NEW] Parking Statistics
        parking_stats = []
        for lot in ParkingLot.objects.all():
            percent = 0
            if lot.total_capacity > 0:
                percent = min(100, int((lot.current_count / lot.total_capacity) * 100))
            
            parking_stats.append({
                'id': lot.id,
                'name': lot.name,
                'total': lot.total_capacity,
                'current': lot.current_count,
                'percent': percent
            })
        
        return JsonResponse({
            'status': 'success',
            'cameras': data,
            'events': active_events,
            'alarms': recent_alarms,  # 新增告警数据
            'totals': totals,
            'parking_stats': parking_stats, # 新增车位统计
        })
    except Exception as e:
        logger.exception(f"Error in monitor_live_api: {e}")
        return JsonResponse({'status': 'error', 'message': str(e)}, status=500)

@login_required
@require_http_methods(["POST"])
def control_camera_api(request):
    """
    轻量级控制接口：Seek, Pause (暂未实现)
    """
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            camera_id = data.get('camera_id')
            action = data.get('action')
            value = data.get('value')
            
            # 尝试转换为 int
            try:
                target_id = int(camera_id)
            except:
                target_id = camera_id # 可能是 task_id
                
            if ((isinstance(target_id, int) and not is_admin(request.user))
                    or (not isinstance(target_id, int) and not _owns_task(request, target_id))):
                return JsonResponse({'status': 'error', 'message': '没有操作权限'}, status=403)
            if target_id in processors:
                processor = processors[target_id]
                if action == 'seek':
                    processor.seek(float(value))
                    return JsonResponse({'status': 'success'})
                
            return JsonResponse({'status': 'error', 'message': 'Camera not running or invalid action'}, status=404)
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)

@login_required
@require_http_methods(["POST"])
def set_overlay_api(request):
    """
    设置是否显示叠加层
    """
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            camera_id = data.get('camera_id')
            enabled = data.get('enabled', True)
            
            try:
                target_id = int(camera_id)
            except:
                target_id = camera_id
                
            if ((isinstance(target_id, int) and not is_admin(request.user))
                    or (not isinstance(target_id, int) and not _owns_task(request, target_id))):
                return JsonResponse({'status': 'error', 'message': '没有操作权限'}, status=403)
            if target_id in processors:
                processors[target_id].set_overlay(enabled)
                return JsonResponse({'status': 'success'})
            return JsonResponse({'status': 'error', 'message': 'Camera not running'}, status=404)
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)


@login_required
@require_http_methods(['POST'])
def stop_camera_api(request):
    try:
        target = json.loads(request.body)['camera_id']
    except (ValueError, TypeError, KeyError):
        return JsonResponse({'status': 'error', 'message': '缺少设备或任务编号'}, status=400)
    if str(target).isdigit():
        if not is_admin(request.user):
            return JsonResponse({'status': 'error', 'message': '需要管理员权限'}, status=403)
        with _processor_lock:
            count = MonitorCamera.objects.filter(pk=int(target), is_deleted=False).update(
                is_active=False, status='offline', online_since=None,
            )
            if not count:
                return JsonResponse({'status': 'error', 'message': '设备不存在'}, status=404)
            _stop_processor(int(target))
    elif _owns_task(request, target):
        with _processor_lock:
            path = _task_path(target)
            _stop_processor(target)
            if path and resolve_video_path(path) not in _video_references():
                safe_delete_uploaded_video(path)
        request.session['video_tasks'] = [t for t in request.session['video_tasks'] if t != target]
    else:
        return JsonResponse({'status': 'error', 'message': '任务不存在'}, status=404)
    return JsonResponse({'status': 'success'})

@login_required
def get_camera_settings(request, camera_id):
    try:
        camera = MonitorCamera.objects.get(id=camera_id, is_deleted=False)
        return JsonResponse({
            'status': 'success',
            'run_mode': camera.run_mode,
            'brightness': camera.brightness,
            'contrast': camera.contrast,
            'saturation': camera.saturation,
            'sharpness': camera.sharpness,
            'target_fps': camera.target_fps,
            'roi': camera.roi_area,
            'parking_lot_id': camera.parking_lot_id,
            'role': camera.role
        })
    except MonitorCamera.DoesNotExist:
        return JsonResponse({'status': 'error', 'message': 'Camera not found'}, status=404)

@login_required
@admin_required
@require_http_methods(["POST"])
def update_camera_settings(request):
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            camera_id = data.get('camera_id')
            brightness = int(data.get('brightness', 0))
            contrast = int(data.get('contrast', 0))
            saturation = int(data.get('saturation', 0))
            sharpness = int(data.get('sharpness', 0))
            target_fps = int(data.get('target_fps', 0))
            frame_skip = int(data.get('frame_skip', 0))
            roi_str = data.get('roi', '')
            run_mode = data.get('run_mode')
            roi_tuple = _roi(roi_str)
            if run_mode and run_mode not in dict(MonitorCamera.RUN_MODE_CHOICES):
                raise ValueError('运行策略无效')
            
            # Parking configuration
            parking_lot_id = data.get('parking_lot_id')
            role = data.get('role')

            camera = MonitorCamera.objects.get(id=camera_id, is_deleted=False)
            camera.brightness = brightness
            camera.contrast = contrast
            camera.saturation = saturation
            camera.sharpness = sharpness
            camera.target_fps = target_fps
            camera.roi_area = roi_str
            # Update parking context before the next inference.
            previous_context = (camera.parking_lot_id, camera.role)
            options = _camera_options({
                'parking_lot_id': camera.parking_lot_id if parking_lot_id is None else parking_lot_id,
                'role': role or camera.role,
                'run_mode': run_mode or camera.run_mode,
            })
            camera.parking_lot_id = options['parking_lot_id']
            camera.role = options['role']
            camera.run_mode = options['run_mode']
            camera.save()
            if previous_context != (camera.parking_lot_id, camera.role):
                _stop_processor(camera.pk)
            
            roi_tuple = _roi(roi_str)
            
            # 实时更新运行中的 Processor
            if int(camera_id) in processors:
                processors[int(camera_id)].update_params(
                    brightness=brightness,
                    contrast=contrast,
                    saturation=saturation,
                    sharpness=sharpness,
                    target_fps=target_fps,
                    frame_skip=frame_skip,
                    roi=roi_tuple,
                    run_mode=run_mode
                )
                
            return JsonResponse({'status': 'success'})
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)

@login_required
@require_http_methods(["POST"])
def update_task_settings(request):
    """更新上传视频任务的参数（不存库，只更新内存）"""
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            task_id = data.get('task_id')
            if not _owns_task(request, task_id):
                return JsonResponse({'status': 'error', 'message': '任务不存在'}, status=404)
            brightness = int(data.get('brightness', 0))
            contrast = int(data.get('contrast', 0))
            saturation = int(data.get('saturation', 0))
            sharpness = int(data.get('sharpness', 0))
            target_fps = int(data.get('target_fps', 0))
            frame_skip = int(data.get('frame_skip', 0))
            roi_str = data.get('roi', '')
            
            roi_tuple = _roi(roi_str)
            
            if task_id in processors:
                processors[task_id].update_params(
                    brightness=brightness,
                    contrast=contrast,
                    saturation=saturation,
                    sharpness=sharpness,
                    target_fps=target_fps,
                    frame_skip=frame_skip,
                    roi=roi_tuple
                )
                return JsonResponse({'status': 'success'})
            else:
                return JsonResponse({'status': 'error', 'message': 'Task not running'}, status=404)
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)

@login_required
def get_camera_snapshot(request, target_id):
    """获取指定监控源或任务的最新截图"""
    if not target_id.isdigit() and not _owns_task(request, target_id):
        return HttpResponse(status=404)
    processor = None
    
    # 1. 尝试作为 int (camera_id)
    if target_id.isdigit():
        cid = int(target_id)
        if cid in processors:
            processor = processors[cid]
            
    # 2. 尝试作为 str (task_id)
    if not processor and target_id in processors:
        processor = processors[target_id]
        
    if not processor or processor.current_frame is None:
        # 返回一个占位图或者错误
        return HttpResponse('No frame available', status=404)
        
    # 编码为 JPEG
    ret, buffer = cv2.imencode('.jpg', processor.current_frame)
    if not ret:
        return HttpResponse('Encode error', status=500)
        
    return HttpResponse(buffer.tobytes(), content_type='image/jpeg')


def _camera_options(data):
    run_mode = data.get('run_mode') or 'analysis_first'
    role = data.get('role') or 'monitor'
    if run_mode not in dict(MonitorCamera.RUN_MODE_CHOICES) or role not in dict(MonitorCamera.ROLE_CHOICES):
        raise ValueError('运行策略或停车场角色无效')
    lot_id = data.get('parking_lot_id')
    if lot_id and not ParkingLot.objects.filter(pk=lot_id).exists():
        raise ValueError('停车场不存在')
    return {'parking_lot_id': int(lot_id) if lot_id else None, 'role': role, 'run_mode': run_mode}


@login_required
@admin_required
@require_http_methods(['POST'])
def upload_test_video_api(request):
    upload = request.FILES.get('video')
    if upload is None:
        return JsonResponse({'status': 'error', 'message': '请选择视频文件'}, status=400)
    path = None
    try:
        options = _camera_options(request.POST)
        path = _save_uploaded_video(upload, f'test_{uuid.uuid4().hex}')
        camera = MonitorCamera.objects.create(
            name=f'测试-{upload.name}'[:100], source_type='file', source_address=path.as_posix(),
            is_temporary=True, **options,
        )
    except ValueError as exc:
        return JsonResponse({'status': 'error', 'message': str(exc)}, status=400)
    except Exception:
        if path:
            safe_delete_uploaded_video(path)
        logger.exception('Failed to add test video source')
        return JsonResponse({'status': 'error', 'message': '创建测试设备失败'}, status=500)
    return JsonResponse({'status': 'success', 'camera_id': camera.pk, 'source': upload.name})


@login_required
@admin_required
@require_http_methods(['POST'])
def connect_manual_source(request):
    try:
        data = json.loads(request.body)
        source = str(data.get('source') or '').strip()
        options = _camera_options(data)
        if not source or len(source) > 500:
            raise ValueError('请输入有效的源地址')
        if source.isdigit():
            source_type, name = 'webcam', f'USB 摄像头 {source}'
        elif source.lower().startswith(('rtsp://', 'rtsps://', 'http://', 'https://')):
            source_type, name = 'rtsp', '网络视频源'
        elif Path(source).is_absolute() and Path(source).is_file() and Path(source).suffix.lower() in VIDEO_SUFFIXES:
            source_type, name = 'file', Path(source).name
        else:
            raise ValueError('请使用 USB 索引、网络流地址或服务器上的视频文件')
        with _processor_lock:
            camera = MonitorCamera.objects.filter(
                source_type=source_type, source_address=source, is_deleted=False, **options,
            ).order_by('pk').first()
            if camera is None:
                camera = MonitorCamera.objects.create(
                    name=name[:100], source_type=source_type, source_address=source, **options,
                )
            elif not camera.is_active:
                camera.is_active = True
                camera.save(update_fields=['is_active'])
        return JsonResponse({'status': 'success', 'camera_id': camera.pk})
    except (ValueError, TypeError, OSError) as exc:
        return JsonResponse({'status': 'error', 'message': str(exc)}, status=400)


@login_required
@require_GET
def monitor_view(request):
    return render(request, 'recognition/monitor.html', {
        'cameras': MonitorCamera.objects.filter(is_active=True, is_deleted=False),
        'page_title': '实时监控',
    })

@login_required
@require_http_methods(['GET'])
def available_sources_api(request):
    """
    枚举本机可用的 USB 摄像头，供前端一键接入。
    仅列出能成功打开的索引（CAP_DSHOW 优先）。
    跳过已经被 processors 使用的USB摄像头，避免冲突。
    """
    # 获取已被使用的USB摄像头索引
    used_usb_indices = set()
    for cam_id in processors.keys():
        if isinstance(cam_id, int):
            try:
                camera = MonitorCamera.objects.get(id=cam_id)
                if camera and camera.source_type == 'webcam':
                    try:
                        idx = int(camera.source_address)
                        used_usb_indices.add(idx)
                    except (ValueError, TypeError):
                        pass
            except Exception:
                pass
    
    def _list_usb(max_indices=10):
        devices = []
        for i in range(max_indices):
                # 跳过已被使用的索引
                if i in used_usb_indices:
                    devices.append({'index': i, 'name': f'USB设备 #{i} (使用中)', 'status': 'busy', 'is_busy': True})
                    continue
                try:
                    cap = cv2.VideoCapture(i, getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY))
                    ok = cap.isOpened()
                    if ok:
                        devices.append({'index': i, 'name': f'USB设备 #{i}', 'status': 'idle'})
                    cap.release()
                except Exception:
                    pass
        # 尝试获取更友好的名称（ffmpeg dshow）
        try:
            out = subprocess.run(
                ['ffmpeg', '-list_devices', 'true', '-f', 'dshow', '-i', 'dummy'],
                capture_output=True, text=True, timeout=2
            )
            text = (out.stderr or '') + (out.stdout or '')
            names = []
            for line in text.splitlines():
                if '(video)' in line and '"' in line:
                    try:
                        name = line.split('"')[1]
                        names.append(name)
                    except Exception:
                        continue
            # 标记 OBS 虚拟摄像机（若存在）
            if any('OBS Virtual Camera' in n for n in names):
                for d in devices:
                    if 'OBS' in d.get('name',''):
                        d['is_virtual'] = True
                # 如果索引未知，也额外提供一个提示项
                if not any(d.get('is_virtual') for d in devices):
                    devices.append({'index': None, 'name': 'OBS Virtual Camera', 'status': 'unknown', 'is_virtual': True})
        except Exception:
            pass
        return devices
    usb = _list_usb()
    
    return JsonResponse({
        'status': 'success',
        'usb_devices': usb
    })


@login_required
@admin_required
@require_http_methods(['POST'])
def quick_add_source_api(request):
    try:
        data = json.loads(request.body)
        options = _camera_options(data)
        value = str(data.get('value') if data.get('value') is not None else '').strip()
        if data.get('type') != 'usb' or not value.isascii() or not value.isdigit() or int(value) > 99:
            raise ValueError('请选择有效的 USB 摄像头')
        with _processor_lock:
            camera = MonitorCamera.objects.filter(
                source_type='webcam', source_address=value, is_deleted=False,
            ).order_by('-is_active', 'pk').first()
            if camera is None:
                camera = MonitorCamera.objects.create(
                    name=str(data.get('name') or f'USB 摄像头 {value}')[:100],
                    source_type='webcam', source_address=value, **options,
                )
            elif not camera.is_active:
                camera.is_active = True
                camera.save(update_fields=['is_active'])
        return JsonResponse({'status': 'success', 'camera_id': camera.pk})
    except (ValueError, TypeError) as exc:
        return JsonResponse({'status': 'error', 'message': str(exc)}, status=400)


@login_required
@require_GET
def monitor_legacy_redirect(request):
    return redirect('monitor')


@login_required
@require_GET
def video_feed(request, camera_id):
    camera = get_object_or_404(MonitorCamera, pk=camera_id, is_active=True, is_deleted=False)
    return StreamingHttpResponse(get_camera_stream(camera),
                                 content_type='multipart/x-mixed-replace; boundary=frame')

@login_required
@admin_required
def rule_list(request):
    rules = AlarmRule.objects.all()
    return render(request, 'recognition/rule_list.html', {'rules': rules})

@login_required
@admin_required
def rule_create(request):
    if request.method == 'POST':
        form = AlarmRuleForm(request.POST)
        if form.is_valid():
            form.save()
            global_state.LAST_RULE_UPDATE = time.time() # 更新规则时间戳
            
            # 立即刷新所有处理器的规则
            for p in processors.values():
                p._load_alarm_rules()
                
            messages.success(request, '告警规则创建成功')
            return redirect('rule_list')
    else:
        form = AlarmRuleForm()
    return render(request, 'recognition/rule_form.html', {'form': form, 'title': '创建规则'})

@login_required
@admin_required
def rule_edit(request, pk):
    rule = get_object_or_404(AlarmRule, pk=pk)
    if request.method == 'POST':
        form = AlarmRuleForm(request.POST, instance=rule)
        if form.is_valid():
            form.save()
            global_state.LAST_RULE_UPDATE = time.time() # 更新规则时间戳
            
            # 立即刷新所有处理器的规则
            for p in processors.values():
                p._load_alarm_rules()
                
            messages.success(request, '告警规则更新成功')
            return redirect('rule_list')
    else:
        form = AlarmRuleForm(instance=rule)
    return render(request, 'recognition/rule_form.html', {'form': form, 'title': '编辑规则'})

@login_required
@admin_required
def rule_delete(request, pk):
    rule = get_object_or_404(AlarmRule, pk=pk)
    if request.method == 'POST':
        rule.delete()
        global_state.LAST_RULE_UPDATE = time.time()
        
        # 立即刷新所有处理器的规则
        for p in processors.values():
            p._load_alarm_rules()
            
        messages.success(request, '告警规则删除成功')
        return redirect('rule_list')
    return render(request, 'recognition/rule_confirm_delete.html', {'rule': rule})

# --- Device Management Views ---

@login_required
@admin_required
def device_list(request):
    devices = MonitorCamera.objects.filter(is_deleted=False).order_by('-created_at')
    return render(request, 'recognition/device_list.html', {'devices': devices})

@login_required
@admin_required
def device_recycle_bin(request):
    devices = MonitorCamera.objects.filter(is_deleted=True).order_by('-deleted_at')
    return render(request, 'recognition/device_recycle_bin.html', {'devices': devices})


@login_required
@admin_required
def device_create(request):
    if request.method == 'POST':
        form = MonitorCameraForm(request.POST)
        if form.is_valid():
            form.save()
            messages.success(request, '设备添加成功')
            return redirect('device_list')
    else:
        form = MonitorCameraForm()
    return render(request, 'recognition/device_form.html', {'form': form, 'title': '添加设备'})

@login_required
@admin_required
def device_edit(request, pk):
    device = get_object_or_404(MonitorCamera, pk=pk, is_deleted=False)
    if request.method == 'POST':
        form = MonitorCameraForm(request.POST, instance=device)
        if form.is_valid():
            device = form.save()
            if (not device.is_active or
                    {'source_address', 'source_type', 'parking_lot', 'role'} & set(form.changed_data)):
                _stop_processor(device.pk)
                MonitorCamera.objects.filter(pk=pk).update(status='offline', online_since=None)
            elif processor := processors.get(device.pk):
                _configure_camera(processor, device)
            messages.success(request, '设备信息更新成功')
            return redirect('device_list')
    else:
        form = MonitorCameraForm(instance=device)
    return render(request, 'recognition/device_form.html', {'form': form, 'title': '编辑设备'})

@login_required
@admin_required
def device_delete(request, pk):
    device = get_object_or_404(MonitorCamera, pk=pk)
    if request.method == 'POST':
        # 如果正在运行，先停止
        _stop_processor(device.id)
        
        # Soft delete
        device.is_deleted = True
        device.deleted_at = timezone.now()
        device.is_active = False
        device.status = 'offline'
        device.online_since = None
        device.save()
        
        messages.success(request, '设备已移入回收站')
        return redirect('device_list')
    return render(request, 'recognition/device_confirm_delete.html', {'device': device})


@login_required
@admin_required
@require_http_methods(['POST'])
def clean_video_cache(request):
    deleted = 0
    cutoff = time.time() - 24 * 60 * 60
    with _processor_lock:
        protected = _video_references()
        for path in get_video_spool_dir(create=False).glob('*'):
            try:
                if path.stat().st_mtime < cutoff and resolve_video_path(path) not in protected:
                    deleted += safe_delete_uploaded_video(path)
            except OSError:
                logger.warning('Skipped inaccessible video cache entry: %s', path.name)
    messages.success(request, f'清除了 {deleted} 个超过 24 小时且未被引用的视频文件')
    return redirect('system_maintenance')

@login_required
@admin_required
def system_maintenance(request):
    """系统维护页面：备份、恢复、自动清理配置"""
    if request.method == 'POST' and 'retention_days' in request.POST:
        try:
            days = int(request.POST.get('retention_days'))
            if days < 1:
                messages.error(request, "保留天数必须大于0")
            else:
                SystemConfig.set('retention_days', days, description="自动清理保留天数")
                messages.success(request, f"配置已保存：保留最近 {days} 天的数据")
        except ValueError:
            messages.error(request, "无效的天数格式")
            
    # 获取当前配置
    retention_days = SystemConfig.get('retention_days', default=30)
    
    return render(request, 'recognition/system_maintenance.html', {
        'retention_days': retention_days
    })

@login_required
@admin_required
def run_cleanup_now(request):
    """手动触发清理"""
    try:
        # 获取配置
        days = int(SystemConfig.get('retention_days', default=30))
        
        # 调用管理命令
        output = io.StringIO()
        call_command('cleanup_records', days=days, stdout=output)
        
        # 处理输出信息，去掉颜色代码等（简单处理）
        res = output.getvalue()
        # 简单清洗 ANSI 颜色代码
        import re
        ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
        clean_res = ansi_escape.sub('', res)
        
        # 提取关键信息行
        summary = []
        for line in clean_res.split('\n'):
            if "Deleted" in line or "Cleaning" in line:
                summary.append(line.strip())
        
        detail_msg = "<br>".join(summary) if summary else "没有发现需要清理的数据"
        messages.success(request, f"清理完成:<br>{detail_msg}")
    except Exception as e:
        messages.error(request, f"清理失败: {str(e)}")
        
    return redirect('system_maintenance')

@login_required
@admin_required
def download_system_backup(request):
    """
    下载全量备份 (数据库JSON + 照片)
    """
    try:
        # 1. 创建临时目录
        with tempfile.TemporaryDirectory() as temp_dir:
            # 2. 导出数据库
            db_file = os.path.join(temp_dir, 'db_dump.json')
            with open(db_file, 'w', encoding='utf-8') as f:
                call_command('dumpdata', exclude=['auth.permission', 'contenttypes', 'sessions'], stdout=f)
            
            # 3. 准备照片目录 (如果有)
            media_snapshots = os.path.join(settings.MEDIA_ROOT, 'snapshots')
            
            # 4. 打包 ZIP
            # 我们将 db_dump.json 和 snapshots 目录一起打包
            zip_buffer = io.BytesIO()
            with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
                # 添加 DB dump
                zf.write(db_file, 'db_dump.json')
                
                # 添加照片
                if os.path.exists(media_snapshots):
                    for root, dirs, files in os.walk(media_snapshots):
                        for file in files:
                            file_path = os.path.join(root, file)
                            # 计算在 zip 中的相对路径
                            rel_path = os.path.relpath(file_path, settings.MEDIA_ROOT)
                            zf.write(file_path, rel_path)
            
            zip_buffer.seek(0)
            
            filename = f"system_backup_{datetime.date.today()}.zip"
            response = HttpResponse(zip_buffer, content_type='application/zip')
            response['Content-Disposition'] = f'attachment; filename="{filename}"'
            return response
            
    except Exception as e:
        logger.exception("Backup failed")
        messages.error(request, f"备份失败: {str(e)}")
        return redirect('system_maintenance')

@login_required
@admin_required
def restore_system_backup(request):
    """
    恢复系统备份
    """
    if request.method == 'POST' and request.FILES.get('backup_file'):
        backup_file = request.FILES['backup_file']
        
        if not backup_file.name.endswith('.zip'):
             messages.error(request, '请上传 ZIP 格式的备份文件')
             return redirect('system_maintenance')
             
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                # 1. 解压文件
                zip_path = os.path.join(temp_dir, 'backup.zip')
                with open(zip_path, 'wb') as f:
                    for chunk in backup_file.chunks():
                        f.write(chunk)
                        
                extract_dir = os.path.join(temp_dir, 'extract')
                os.makedirs(extract_dir, exist_ok=True)
                
                with zipfile.ZipFile(zip_path, 'r') as zf:
                    zf.extractall(extract_dir)
                    
                # 2. 检查并恢复数据库
                db_dump_path = os.path.join(extract_dir, 'db_dump.json')
                if os.path.exists(db_dump_path):
                    try:
                        call_command('loaddata', db_dump_path)
                        messages.success(request, '数据库数据恢复成功')
                    except Exception as e:
                        messages.error(request, f"数据库恢复部分失败: {e}")
                else:
                    messages.warning(request, '备份包中未找到 db_dump.json，跳过数据库恢复')
                    
                # 3. 恢复照片
                src_snapshots = os.path.join(extract_dir, 'snapshots')
                if os.path.exists(src_snapshots):
                    dest_snapshots = os.path.join(settings.MEDIA_ROOT, 'snapshots')
                    if not os.path.exists(dest_snapshots):
                        os.makedirs(dest_snapshots)
                        
                    for root, dirs, files in os.walk(src_snapshots):
                        for file in files:
                            src_file = os.path.join(root, file)
                            rel_path = os.path.relpath(src_file, src_snapshots)
                            dest_file = os.path.join(dest_snapshots, rel_path)
                            
                            os.makedirs(os.path.dirname(dest_file), exist_ok=True)
                            shutil.copy2(src_file, dest_file)
                            
                    messages.success(request, '照片文件恢复成功')
                
            return redirect('system_maintenance')
            
        except Exception as e:
            logger.exception("Restore failed")
            messages.error(request, f"恢复失败: {str(e)}")
            return redirect('system_maintenance')
            
    return redirect('system_maintenance')

@login_required
@admin_required
@require_http_methods(["GET", "POST"])
def manage_parking_lots(request):
    if request.method == 'GET':
        lots = ParkingLot.objects.all().values('id', 'name', 'total_capacity', 'current_count', 'updated_at')
        return JsonResponse({'status': 'success', 'data': list(lots)})
    
    elif request.method == 'POST':
        try:
            data = json.loads(request.body)
            name = data.get('name')
            total_capacity = int(data.get('total_capacity', 100))
            if total_capacity < 1:
                return JsonResponse({'status': 'error', 'message': '车位总数至少为 1'}, status=400)
            if not str(name or '').strip():
                return JsonResponse({'status': 'error', 'message': '名称不能为空'})
                
            lot = ParkingLot.objects.create(name=name, total_capacity=total_capacity)
            return JsonResponse({
                'status': 'success', 
                'message': '创建成功',
                'data': {'id': lot.id, 'name': lot.name, 'total_capacity': lot.total_capacity}
            })
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)})

@login_required
@admin_required
@require_http_methods(["PUT", "DELETE"])
def manage_parking_lot_detail(request, pk):
    try:
        lot = ParkingLot.objects.get(pk=pk)
    except ParkingLot.DoesNotExist:
        return JsonResponse({'status': 'error', 'message': '停车场不存在'}, status=404)
        
    if request.method == 'PUT':
        try:
            data = json.loads(request.body)
            if 'name' in data:
                lot.name = data['name']
            if 'total_capacity' in data:
                lot.total_capacity = int(data['total_capacity'])
            if 'current_count' in data:
                # 允许手动修正当前计数
                lot.current_count = int(data['current_count'])
                
            if lot.total_capacity < 1 or not 0 <= lot.current_count <= lot.total_capacity:
                return JsonResponse({'status': 'error', 'message': '已占用车位须在 0 和车位总数之间'}, status=400)
            lot.save()
            return JsonResponse({'status': 'success', 'message': '更新成功'})
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)})
            
    elif request.method == 'DELETE':
        lot.delete()
        return JsonResponse({'status': 'success', 'message': '删除成功'})

@login_required
@require_http_methods(['POST'])
def suppress_alarm_api(request):
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            plate = data.get('plate')
            duration = int(data.get('duration', 10))
            if not 1 <= duration <= 120:
                return JsonResponse({'status': 'error', 'message': '静默时间须在 1–120 分钟内'}, status=400)
            
            if not plate:
                return JsonResponse({'status': 'error', 'message': 'Missing plate'}, status=400)
            
            # Normalize plate
            plate = plate.replace(" ", "").upper()
                
            now = timezone.now()
            end_time = now + datetime.timedelta(minutes=duration)

            existing = AlarmSuppression.objects.filter(plate=plate, end_time__gt=now).order_by('-end_time').first()
            if existing:
                if end_time > existing.end_time:
                    existing.end_time = end_time
                    existing.reason = f"Manual suppression for {duration} mins"
                    existing.save(update_fields=['end_time', 'reason'])
            else:
                AlarmSuppression.objects.create(
                    plate=plate,
                    end_time=end_time,
                    reason=f"Manual suppression for {duration} mins"
                )

            cleared_ids = []
            try:
                qs = AlarmEvent.objects.filter(
                    status='new',
                    created_at__gte=now - datetime.timedelta(hours=1)
                ).select_related('recognition_event').order_by('-created_at')[:200]
                for a in qs:
                    pn = ''
                    if getattr(a, 'recognition_event', None):
                        pn = a.recognition_event.plate_number or ''
                    if pn.replace(" ", "").upper() == plate:
                        cleared_ids.append(a.id)
                if cleared_ids:
                    AlarmEvent.objects.filter(id__in=cleared_ids).update(
                        status='processed',
                        processed_at=now,
                        remark=f"Suppressed {plate} for {duration} mins"
                    )
            except Exception:
                pass

            return JsonResponse({
                'status': 'success',
                'message': f'Suppressed {plate} for {duration} mins',
                'cleared_alarms': len(cleared_ids)
            })
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)

@login_required
@admin_required
def download_rule_template(request):
    response = HttpResponse(
        content_type='text/csv',
        headers={'Content-Disposition': 'attachment; filename="import_template.csv"'},
    )
    # 添加BOM以支持Excel中文显示
    response.write(u'\ufeff'.encode('utf8'))
    
    writer = csv.writer(response)
    # 写入示例数据
    writer.writerow(['京A88888'])
    writer.writerow(['沪B12345'])
    writer.writerow(['粤B66666'])
    
    return response

@login_required
@admin_required
def rule_import(request):
    if request.method == 'POST':
        try:
            lines = []
            
            # 1. 优先处理文件
            if request.FILES.get('file'):
                csv_file = request.FILES['file']
                lines = csv_file.read().decode('utf-8-sig').splitlines()
            
            # 2. 如果有文本输入，追加处理
            text_content = request.POST.get('text_content', '')
            if text_content.strip():
                lines.extend(text_content.strip().splitlines())
                
            if not lines:
                 return JsonResponse({'status': 'error', 'message': '请上传文件或输入内容'})

            reader = csv.reader(lines)
            
            count = 0
            # Expect header: Name, Type(plate/static), Content
            # Or simple list of plates if just importing plates
            
            # Simple heuristic: if 1 column, assume plates. If 3, assume full format.
            rows = list(reader)
            if not rows:
                 return JsonResponse({'status': 'error', 'message': 'Empty content'})

            # 自动跳过可能的标题行
            header = rows[0]
            start_idx = 0
            if header and len(header) > 0 and ('车牌' in header[0] or '规则' in header[0] or 'Name' in header[0]):
                start_idx = 1
                
            for row in rows[start_idx:]:
                if not row: continue
                
                # 去除空字符串
                row = [c.strip() for c in row if c.strip()]
                if not row: continue

                if len(row) == 1:
                    # Simple plate list
                    # 去除所有空格并转大写
                    plate = row[0].replace(' ', '').upper()
                    if plate:
                        AlarmRule.objects.get_or_create(
                            name=f"导入-{plate}",
                            defaults={'rule_type': 'plate', 'content': plate}
                        )
                        count += 1
                elif len(row) >= 3:
                    # Full format: Name, Type, Content
                    name = row[0]
                    rtype_str = row[1]
                    content = row[2]
                    
                    rtype = 'plate'
                    if '静止' in rtype_str or 'static' in rtype_str.lower():
                        rtype = 'static'
                    elif '重点' in rtype_str or 'plate' in rtype_str.lower():
                        rtype = 'plate'
                        # 如果是重点车牌，清理内容
                        content = content.replace(' ', '').upper()
                        
                    if name and content:
                        AlarmRule.objects.update_or_create(
                            name=name,
                            defaults={'rule_type': rtype, 'content': content}
                        )
                        count += 1
                        
            global_state.LAST_RULE_UPDATE = time.time() # 更新规则时间戳
            
            # 立即刷新所有处理器的规则
            for p in processors.values():
                p._load_alarm_rules()
                
            messages.success(request, f"成功导入 {count} 条规则")
            return JsonResponse({'status': 'success', 'count': count})
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
            
    return JsonResponse({'status': 'error', 'message': 'Invalid request'}, status=400)

@login_required
@admin_required
@require_http_methods(['POST'])
def rule_delete_batch(request):
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            ids = data.get('ids', [])
            if ids:
                AlarmRule.objects.filter(id__in=ids).delete()
                global_state.LAST_RULE_UPDATE = time.time() # 更新规则时间戳
                
                # 立即刷新所有处理器的规则
                for p in processors.values():
                    p._load_alarm_rules()
                    
                messages.success(request, f"成功删除 {len(ids)} 条规则")
            return JsonResponse({'status': 'success'})
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)

@login_required
@admin_required
@require_http_methods(['POST'])
def batch_operate_devices(request):
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            ids = data.get('ids', [])
            action = data.get('action') # 'delete', 'restore', 'permanent_delete'
            
            if not ids:
                return JsonResponse({'status': 'error', 'message': 'No IDs provided'})
                
            devices = MonitorCamera.objects.filter(id__in=ids)
            
            if action == 'delete':
                # Soft delete
                for device in devices:
                    _stop_processor(device.pk)
                
                devices.update(is_deleted=True, deleted_at=timezone.now(), is_active=False, status='offline', online_since=None)
                messages.success(request, f"成功将 {len(ids)} 个设备移入回收站")
                
            elif action == 'restore':
                devices.update(is_deleted=False, deleted_at=None)
                messages.success(request, f"成功恢复 {len(ids)} 个设备")
                
            elif action == 'permanent_delete':
                count = 0
                for device in devices.filter(is_deleted=True):
                    with _processor_lock:
                        _stop_processor(device.pk)
                        path = device.source_address if device.source_type == 'file' else None
                        device.delete()
                        if path and resolve_video_path(path) not in _video_references():
                            safe_delete_uploaded_video(path)
                    count += 1
                messages.success(request, f"永久删除 {count} 个设备")
                
            else:
                return JsonResponse({'status': 'error', 'message': 'Invalid action'})
                
            return JsonResponse({'status': 'success'})
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)


@login_required
def statistics_view(request):
    # 模式选择: 'vehicle' (LPR), 'flow' (Flow Stats), 'parking' (Parking Stats)
    mode = request.GET.get('mode', 'vehicle')
    period = request.GET.get('period', 'day')  # today (hourly), day (7 days), week, month, year
    camera_id = request.GET.get('camera_id')
    
    today = datetime.date.today()
    now = timezone.now()
    start_date = today
    trunc_func = TruncDate
    date_format = '%Y-%m-%d'
    
    if period == 'today':
        start_date = now - datetime.timedelta(hours=24) # Show last 24h or just today? Let's do today from 00:00
        start_date = now.replace(hour=0, minute=0, second=0, microsecond=0)
        trunc_func = TruncHour
        date_format = '%H:00'
    elif period == 'day':
        start_date = today - datetime.timedelta(days=6)
        trunc_func = TruncDate
    elif period == 'week':
        start_date = today - datetime.timedelta(weeks=4)
        trunc_func = TruncWeek
        date_format = '%Y-%W'
    elif period == 'month':
        start_date = today - datetime.timedelta(days=365)
        trunc_func = TruncMonth
        date_format = '%Y-%m'
    
    # 获取所有摄像头用于筛选
    cameras = list(MonitorCamera.objects.all().values('id', 'name'))
    # 添加"上传视频任务"选项
    cameras.append({'id': 'task', 'name': '上传视频/任务'})
    
    context = {
        'mode': mode, 
        'period': period, 
        'cameras': cameras,
        'selected_camera_id': int(camera_id) if camera_id and camera_id.isdigit() else (camera_id if camera_id else None)
    }
    
    if mode == 'vehicle':
        # --- 车辆识别统计 (基于 LPR) ---
        events = RecognitionEvent.objects.filter(timestamp__gte=start_date)
        if camera_id:
            if camera_id == 'task':
                events = events.filter(camera__isnull=True)
            elif camera_id.isdigit():
                events = events.filter(camera_id=camera_id)
        
        # 1. 趋势统计
        stats = events.annotate(date=trunc_func('timestamp')).values('date').annotate(count=Count('id')).order_by('date')
        
        labels = []
        data = []
        stats_dict = {item['date']: item['count'] for item in stats}
        
        if period == 'today':
             current = start_date
             end_time = now
             while current <= end_time:
                 # TruncHour 返回的是带时区的 datetime
                 # 我们需要确保 key 的匹配
                 # stats_dict key 可能是 datetime
                 val = 0
                 # 简单查找
                 for k, v in stats_dict.items():
                     if k.hour == current.hour and k.day == current.day:
                         val = v
                         break
                 
                 labels.append(current.strftime(date_format))
                 data.append(val)
                 current += datetime.timedelta(hours=1)
                 
        elif period == 'day':
            current = start_date
            while current <= today:
                labels.append(current.strftime(date_format))
                # Date match
                val = 0
                for k, v in stats_dict.items():
                     if isinstance(k, datetime.datetime): k = k.date()
                     if k == current:
                         val = v
                         break
                data.append(val)
                current += datetime.timedelta(days=1)
        else:
            for item in stats:
                labels.append(item['date'].strftime(date_format) if item['date'] else '未知')
                data.append(item['count'])
            
        # 2. 车辆颜色分布
        color_stats = events.values('car_color').annotate(count=Count('id')).order_by('-count')
        color_labels = [item['car_color'] if item['car_color'] else '未知' for item in color_stats]
        color_data = [item['count'] for item in color_stats]
        
        # 3. 车牌属地分布 (Top 10)
        plate_stats = {}
        for event in events:
            if event.plate_number:
                origin = event.plate_number[0]
                plate_stats[origin] = plate_stats.get(origin, 0) + 1
        
        sorted_plates = sorted(plate_stats.items(), key=lambda x: x[1], reverse=True)[:10]
        plate_labels = [k for k, v in sorted_plates]
        plate_data = [v for k, v in sorted_plates]
        
        context.update({
            'trend_labels': json.dumps(labels),
            'trend_data': json.dumps(data),
            'color_labels': json.dumps(color_labels),
            'color_data': json.dumps(color_data),
            'plate_labels': json.dumps(plate_labels),
            'plate_data': json.dumps(plate_data),
        })
        
    elif mode == 'flow':
        # --- 人流/车流统计 (基于 Flow Stats) ---
        stats = TrafficFlowStat.objects.filter(start_time__gte=start_date)
        if camera_id:
            if camera_id == 'task':
                stats = stats.filter(camera__isnull=True)
            elif camera_id.isdigit():
                stats = stats.filter(camera_id=camera_id)
            
        daily_flow = stats.annotate(date=trunc_func('start_time')).values('date').annotate(
            person_total=models.Sum('person_count'),
            vehicle_total=models.Sum('vehicle_count')
        ).order_by('date')
        
        labels = []
        person_data = []
        vehicle_data = []
        
        flow_dict = {item['date']: item for item in daily_flow}
        
        # 简化处理：直接使用数据，不做严格填充以避免复杂的日期/时间类型匹配问题
        # 除非是 'day' 模式，因为那个比较好处理
        
        if period == 'today':
             current = start_date
             end_time = now
             while current <= end_time:
                 labels.append(current.strftime(date_format))
                 
                 p_val = 0
                 v_val = 0
                 for k, item in flow_dict.items():
                     if k.hour == current.hour and k.day == current.day:
                         p_val = item['person_total']
                         v_val = item['vehicle_total']
                         break
                 
                 person_data.append(p_val)
                 vehicle_data.append(v_val)
                 current += datetime.timedelta(hours=1)
                 
        elif period == 'day':
            current = start_date
            while current <= today:
                labels.append(current.strftime(date_format))
                # Find match
                p_val = 0
                v_val = 0
                for k, item in flow_dict.items():
                     if isinstance(k, datetime.datetime): k = k.date()
                     if k == current:
                         p_val = item['person_total']
                         v_val = item['vehicle_total']
                         break
                person_data.append(p_val)
                vehicle_data.append(v_val)
                current += datetime.timedelta(days=1)
        else:
            for item in daily_flow:
                labels.append(item['date'].strftime(date_format) if item['date'] else '未知')
                person_data.append(item['person_total'])
                vehicle_data.append(item['vehicle_total'])
            
        context.update({
            'flow_labels': json.dumps(labels),
            'person_data': json.dumps(person_data),
            'vehicle_data': json.dumps(vehicle_data),
        })

    elif mode == 'parking':
        # --- 车位统计 ---
        history = ParkingHistory.objects.filter(timestamp__gte=start_date)
        if camera_id and camera_id.isdigit():
             # Parking history is per lot, camera is linked to lot.
             # If camera_id provided, find the lot associated with it
             try:
                 cam = MonitorCamera.objects.get(id=camera_id)
                 if cam.parking_lot:
                     history = history.filter(parking_lot=cam.parking_lot)
             except:
                 pass
        
        # 聚合平均占用数
        parking_stats = history.annotate(date=trunc_func('timestamp')).values('date').annotate(
            avg_occupied=models.Avg('occupied_count'),
            avg_available=models.Avg('available_count')
        ).order_by('date')
        
        labels = []
        occupied_data = []
        available_data = []
        
        stats_dict = {item['date']: item for item in parking_stats}
        
        if period == 'today':
             current = start_date
             end_time = now
             while current <= end_time:
                 labels.append(current.strftime(date_format))
                 occ = 0
                 avl = 0
                 for k, item in stats_dict.items():
                     if k.hour == current.hour and k.day == current.day:
                         occ = item['avg_occupied']
                         avl = item['avg_available']
                         break
                 occupied_data.append(round(occ, 1))
                 available_data.append(round(avl, 1))
                 current += datetime.timedelta(hours=1)

        elif period == 'day':
            current = start_date
            while current <= today:
                labels.append(current.strftime(date_format))
                # Find match
                occ = 0
                avl = 0
                for k, item in stats_dict.items():
                     if isinstance(k, datetime.datetime): k = k.date()
                     if k == current:
                         occ = item['avg_occupied']
                         avl = item['avg_available']
                         break
                occupied_data.append(round(occ, 1))
                available_data.append(round(avl, 1))
                current += datetime.timedelta(days=1)
        else:
            for item in parking_stats:
                labels.append(item['date'].strftime(date_format) if item['date'] else '未知')
                occupied_data.append(round(item['avg_occupied'], 1))
                available_data.append(round(item['avg_available'], 1))

        # 获取当前车位状态 (用于饼图)
        current_lots = ParkingLot.objects.all()
        if camera_id and camera_id.isdigit():
             try:
                 cam = MonitorCamera.objects.get(id=camera_id)
                 if cam.parking_lot:
                     current_lots = current_lots.filter(id=cam.parking_lot.id)
             except:
                 pass
                 
        current_total = sum([p.total_capacity for p in current_lots])
        current_occupied = sum([p.current_count for p in current_lots])
        current_available = current_total - current_occupied
        
        context.update({
            'parking_labels': json.dumps(labels),
            'occupied_data': json.dumps(occupied_data),
            'available_data': json.dumps(available_data),
            'current_dist_labels': json.dumps(['已占用', '剩余']),
            'current_dist_data': json.dumps([current_occupied, current_available])
        })
    
    return render(request, 'recognition/statistics.html', context)

@login_required
def export_statistics_data(request):
    mode = request.GET.get('mode', 'vehicle')
    period = request.GET.get('period', 'day')
    camera_id = request.GET.get('camera_id')
    
    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = f'attachment; filename="stats_{mode}_{period}_{datetime.date.today()}.csv"'
    response.write('\ufeff'.encode('utf8')) # BOM for Excel
    
    writer = csv.writer(response)
    
    today = datetime.date.today()
    now = timezone.now()
    start_date = today
    
    if period == 'today':
        start_date = now.replace(hour=0, minute=0, second=0, microsecond=0)
    elif period == 'day':
        start_date = today - datetime.timedelta(days=6)
    elif period == 'week':
        start_date = today - datetime.timedelta(weeks=4)
    elif period == 'month':
        start_date = today - datetime.timedelta(days=365)
        
    if mode == 'vehicle':
        writer.writerow(['车牌号', '颜色', '置信度', '时间', '来源设备'])
        events = RecognitionEvent.objects.filter(timestamp__gte=start_date)
        if camera_id:
            events = events.filter(camera_id=camera_id)
            
        for event in events:
            cam_name = event.camera.name if event.camera else 'Unknown'
            writer.writerow([event.plate_number, event.car_color, event.confidence, event.timestamp, cam_name])
            
    elif mode == 'flow':
        writer.writerow(['时间', '设备', '人流量', '车流量'])
        stats = TrafficFlowStat.objects.filter(start_time__gte=start_date)
        if camera_id:
            if camera_id == 'task':
                stats = stats.filter(camera__isnull=True)
            elif camera_id.isdigit():
                stats = stats.filter(camera_id=camera_id)
            
        for stat in stats:
            cam_name = stat.camera.name if stat.camera else 'Uploaded Video/Task'
            writer.writerow([stat.start_time, cam_name, stat.person_count, stat.vehicle_count])
            
    elif mode == 'parking':
        writer.writerow(['时间', '停车场', '已用车位', '剩余车位'])
        history = ParkingHistory.objects.filter(timestamp__gte=start_date)
        if camera_id and camera_id.isdigit():
             try:
                 cam = MonitorCamera.objects.get(id=camera_id)
                 if cam.parking_lot:
                     history = history.filter(parking_lot=cam.parking_lot)
             except:
                 pass
                 
        for h in history:
            writer.writerow([h.timestamp, h.parking_lot.name, h.occupied_count, h.available_count])
            
    return response
