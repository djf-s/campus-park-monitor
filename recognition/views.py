from django.shortcuts import render, redirect, get_object_or_404
from django.urls import reverse
import shutil
import tempfile
import io
import zipfile
import re
from pathlib import Path
from django.core.management import call_command
from django.http import FileResponse, StreamingHttpResponse, JsonResponse, HttpResponse
from django.views.decorators import gzip
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.contrib.auth.decorators import login_required, user_passes_test
from django.contrib import messages
from django.core.paginator import Paginator
from django.utils import timezone
from django.db import models
from django.db.models import Count
from django.db.models.functions import TruncHour, TruncDate, TruncWeek, TruncMonth
from .models import MonitorCamera, RecognitionEvent, AlarmEvent, AlarmRule, AlarmSuppression, AlarmSound, TrafficFlowStat, ParkingLot, ParkingHistory, HelmetViolation, SystemConfig
from .forms import AlarmRuleForm, MonitorCameraForm
from .core.video_processor import VideoProcessor
from .core import global_state
import subprocess
import threading
import csv
import datetime
import json
import base64
import os

# --- Permissions ---
def is_admin(user):
    return user.is_active and getattr(user, 'role', '') == 'admin'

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
@admin_required
def get_alarm_sounds(request):
    sounds = AlarmSound.objects.all().order_by('-is_default', '-created_at')
    data = []
    
    # 添加默认在线音频
    data.append({
        'id': 'default_online',
        'name': '系统默认 (在线)',
        'url': 'https://assets.mixkit.co/active_storage/sfx/2869/2869-preview.mp3',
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
@csrf_exempt
def upload_alarm_sound(request):
    if request.method == 'POST' and request.FILES.get('file'):
        try:
            audio_file = request.FILES['file']
            # 简单的文件类型检查
            if not audio_file.name.lower().endswith(('.mp3', '.wav', '.ogg')):
                 return JsonResponse({'status': 'error', 'message': '仅支持 mp3, wav, ogg 格式'}, status=400)
                 
            # 如果没有名字，使用文件名
            name = request.POST.get('name', audio_file.name)
            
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
@csrf_exempt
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
import os
from django.conf import settings
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
from django.views.decorators.http import require_GET
from django.views.decorators.csrf import csrf_exempt
import traceback
import time
import logging

# ... (前部分代码保持不变) ...

# 全局存储处理器实例，避免重复加载模型
processors = {}

logger = logging.getLogger(__name__)

def _cleanup_task_resources(task_id):
    """
    停止任务并清理相关资源（如果是临时上传文件则删除）
    """
    path_to_delete = None
    if task_id in processors:
        p = processors[task_id]
        path_to_delete = getattr(p, 'source', None)
        try:
            p.stop()
        except Exception as e:
            logger.error(f"Error stopping processor {task_id}: {e}")
        del processors[task_id]
    
    # 如果是临时任务（UUID字符串），尝试删除文件
    # 注意：MonitorCamera 的 ID 是 int，只有上传任务是 str (uuid)
    if isinstance(task_id, str) and not task_id.isdigit():
        if path_to_delete:
             _safe_delete_uploaded_video(path_to_delete)
        else:
             # 尝试构建路径
             try:
                 spool_path = _get_video_spool_dir() / f"{task_id}.mp4"
                 if spool_path.exists():
                     _safe_delete_uploaded_video(str(spool_path))
             except Exception:
                 pass

def _get_video_spool_dir():
    base_dir = getattr(settings, 'BASE_DIR', None)
    if base_dir:
        try:
            drive = Path(str(base_dir)).drive
        except Exception:
            drive = ''
    else:
        drive = ''
    if drive:
        root = Path(f"{drive}/lpr_media/uploads/videos")
    else:
        root = Path(tempfile.gettempdir()) / 'lpr_media' / 'uploads' / 'videos'
    root.mkdir(parents=True, exist_ok=True)
    return root

def _safe_delete_uploaded_video(path_str):
    if not path_str:
        return False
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
            allowed_roots.append(_get_video_spool_dir().resolve())
        except Exception:
            pass
        rp = p.resolve()
        if allowed_roots and not any(str(rp).lower().startswith(str(root).lower()) for root in allowed_roots):
            return False
        p.unlink()
        return True
    except Exception:
        return False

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

def get_camera_stream(camera_id):
    if camera_id not in processors:
        camera = MonitorCamera.objects.get(id=camera_id)
        # 传入 camera_id 以便入库
        processors[camera_id] = VideoProcessor(camera.source_address, camera_id=camera_id)
        
        # 确保模式被设置 (尤其是刚上传的视频)
        if hasattr(camera, 'mode') and camera.mode:
            processors[camera_id].set_mode(camera.mode)
        
        # 初始化参数
        roi_tuple = None
        if camera.roi_area:
            try:
                parts = [int(x.strip()) for x in camera.roi_area.split(',')]
                if len(parts) == 4:
                    roi_tuple = tuple(parts)
            except:
                pass
                
        processors[camera_id].update_params(
            brightness=camera.brightness,
            contrast=camera.contrast,
            saturation=camera.saturation,
            sharpness=camera.sharpness,
            roi=roi_tuple,
            target_fps=camera.target_fps,
            run_mode=camera.run_mode
        )
        
    return processors[camera_id].process_stream()

def get_task_stream(task_id, seek_time=None, overlay=None, mode=None):
    """
    专门用于处理上传视频任务的流生成器
    task_id 对应文件名
    """
    if task_id not in processors:
        spool_path = str(_get_video_spool_dir() / f"{task_id}.mp4")
        if os.path.exists(spool_path):
            video_path = spool_path
        else:
            video_rel = f'uploads/videos/{task_id}.mp4'
            try:
                video_path = default_storage.path(video_rel)
            except Exception:
                video_path = str(settings.MEDIA_ROOT / 'uploads' / 'videos' / f"{task_id}.mp4")
        if not os.path.exists(video_path):
            logger.warning(f"task video not found task_id={task_id} path={video_path}")
            return _placeholder_stream('未找到上传文件')
            
        try:
            p = VideoProcessor(video_path, camera_id=None)
            if mode:
                p.set_mode(mode)
            # 默认设置为播放优先，确保上传视频流畅播放
            p.update_params(run_mode='play_first')
            processors[task_id] = p
            logger.info(f"task video processor created task_id={task_id} path={video_path} mode={mode}")
        except Exception as e:
            logger.exception(f"Failed to initialize VideoProcessor for task_id={task_id}: {e}")
            return _placeholder_stream(f'分析服务启动失败: {str(e)[:20]}...')
    
    # Update mode if provided (for existing processors too)
    if mode and task_id in processors:
        processors[task_id].set_mode(mode)

    # 如果有 seek 请求，设置处理器状态
    if seek_time is not None and task_id in processors:
        try:
            processors[task_id].seek(seek_time)
        except Exception as e:
            logger.warning(f"Failed to seek task_id={task_id}: {e}")
    
    # 处理叠加层开关
    if overlay is not None and task_id in processors:
        try:
            processors[task_id].set_overlay(int(overlay))
            # 如果只是切换开关，不需要重新建立流连接，返回简单的 JSON 响应即可
            # 除非是页面刷新首次加载，但那时 overlay 通常为 None
            if overlay is not None:
                return JsonResponse({'status': 'ok', 'overlay': overlay})
        except Exception as e:
            logger.warning(f"Failed to set overlay task_id={task_id}: {e}")

    try:
        gen = processors[task_id].process_stream()
    except Exception as e:
        logger.exception(f"Failed to start stream for task_id={task_id}: {e}")
        return _placeholder_stream(f'流生成失败: {str(e)[:20]}...')
        
    return StreamingHttpResponse(gen, content_type='multipart/x-mixed-replace; boundary=frame')

@login_required
def upload_center(request):
    """
    上传中心页面。
    如果是 GET 请求，说明是新开页面或刷新，清理之前的临时任务。
    """
    if request.method == 'GET':
        for key in list(processors.keys()):
            if isinstance(key, str) and not key.isdigit():
                _cleanup_task_resources(key)
    return render(request, 'recognition/upload_center.html')

@login_required
def upload_image(request):
    if request.method == 'POST' and request.FILES.get('image'):
        image_file = request.FILES['image']
        
        # 读取图片数据
        img_data = image_file.read()
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            messages.error(request, '无效的图片文件')
            return redirect('upload_center')
            
        # 调用 VideoProcessor 进行处理
        # 实例化一个临时的处理器 (利用单例模型加载，开销很小)
        processor = VideoProcessor()
        processed_img, detections = processor.detect_and_draw(img)
        
        # 编码回图片
        ret, buffer = cv2.imencode('.jpg', processed_img)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # 准备结果数据
        results = []
        for det in detections:
            results.append({
                'plate': det['plate'],
                'color': det['color'],
                'confidence': 0.95 # 模拟
            })
            
        return render(request, 'recognition/upload_center.html', {
            'processed_image': img_base64,
            'results': results
        })
        
    return redirect('upload_center')

@login_required
def upload_video(request):
    if request.method == 'POST' and request.FILES.get('video'):
        video_file = request.FILES['video']
        mode = request.POST.get('mode', 'lpr') # Get selected mode
        
        # 自动清理旧的临时文件 (>24小时)
        try:
             spool_dir = _get_video_spool_dir()
             now = time.time()
             if spool_dir.exists():
                 for f in spool_dir.glob("*.mp4"):
                     # 检查最后修改时间
                     if now - f.stat().st_mtime > 86400: # 24 hours
                         try:
                             f.unlink()
                         except Exception:
                             pass
        except Exception:
             pass

        # 保存视频文件
        task_id = str(uuid.uuid4())
        dst_path = _get_video_spool_dir() / f"{task_id}.mp4"
        with open(dst_path, 'wb') as f:
            for chunk in video_file.chunks():
                f.write(chunk)
        
        messages.success(request, '视频上传成功，正在开始分析...')
        return render(request, 'recognition/upload_center.html', {
            'video_task_id': task_id,
            'mode': mode
        })
        
    return redirect('upload_center')

@csrf_exempt
def video_feed_task(request, task_id):
    print(f"DEBUG: video_feed_task called for {task_id}")
    seek_time = request.GET.get('seek')
    overlay = request.GET.get('overlay')
    mode = request.GET.get('mode')
    return get_task_stream(task_id, seek_time, overlay, mode=mode)

@require_GET
def task_detections_api(request, task_id):
    p = processors.get(task_id)
    if not p:
        return JsonResponse({'detections': [], 'timestamp': 0.0})
    # logger.debug(f"task_detections_api task_id={task_id} count={len(p.last_detections)}")
    return JsonResponse({
        'detections': p.last_detections,
        'timestamp': p.current_video_time
    })

@require_GET
def task_status_api(request, task_id):
    # 1. 优先检查缓存的处理器，如果存在说明已经打开成功
    if task_id in processors:
        return JsonResponse({
            'exists': True, 
            'opened': True, 
            'first_frame_ok': True, 
            'backend_used': 'cached'
        })

    spool_path = str(_get_video_spool_dir() / f"{task_id}.mp4")
    if os.path.exists(spool_path):
        video_path = spool_path
    else:
        video_rel = f'uploads/videos/{task_id}.mp4'
        try:
            video_path = default_storage.path(video_rel)
        except Exception:
            video_path = str(settings.MEDIA_ROOT / 'uploads' / 'videos' / f"{task_id}.mp4")
    exists = os.path.exists(video_path)
    
    # 简化逻辑：只要文件存在，就认为可以尝试播放
    # 具体的打开错误由 video_feed_task 处理并返回占位流
    status = {
        'exists': exists, 
        'opened': exists, 
        'first_frame_ok': exists, 
        'backend_used': None
    }
    
    if not status['exists']:
        status['suggestion'] = '未找到上传文件，可能是保存失败或路径异常'
        
    return JsonResponse(status)

@login_required
@require_GET
def processor_debug_api(request, target_id):
    key = int(target_id) if target_id.isdigit() else target_id
    p = processors.get(key)
    if not p:
        return JsonResponse({'exists': False})
    flow_model_loaded = getattr(p, 'flow_model', None) is not None
    deepsort_loaded = getattr(p, 'deepsort', None) is not None
    return JsonResponse({
        'exists': True,
        'mode': getattr(p, 'mode', None),
        'flow_ready': bool(getattr(p, 'flow_ready', False)),
        'flow_model_loaded': flow_model_loaded,
        'deepsort_loaded': deepsort_loaded,
        'flow_init_error': getattr(p, 'flow_init_error', None),
        'last_flow_save_error': getattr(p, 'last_flow_save_error', None),
        'cap_backend': getattr(p, 'cap_backend', None),
        'timestamp': getattr(p, 'current_video_time', 0.0),
        'duration': getattr(p, 'duration', 0.0),
    })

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
        
        # 获取最近一段时间内未处理的告警
        # 优化：为了避免重复弹窗，前端会检查 alarm.id，但后端也可以做一些过滤
        # 这里返回最近的所有未处理告警，前端负责去重
        recent_alarms_qs = AlarmEvent.objects.filter(
            status='new',
            created_at__gte=now - datetime.timedelta(seconds=30),
            rule__isnull=False
        ).select_related('rule', 'recognition_event', 'recognition_event__camera').order_by('-created_at')
        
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
                'type': alarm.rule.rule_type
            })
            
        # [NEW] 从数据库获取所有活跃的监控源，确保页面刷新后能恢复
        active_cameras = MonitorCamera.objects.filter(is_active=True)
        for camera in active_cameras:
            # 如果该摄像头不在 processors 中，添加一个基本条目
            if camera.id not in processors:
                data[camera.id] = {
                    'timestamp': 0.0,
                    'duration': 0.0,
                    'mode': camera.mode or 'lpr',
                    'name': camera.name,
                    'source': camera.source_address,
                    'status': 'pending'  # 标记为待启动状态
                }
        
        for cam_id, processor in processors.items():
            # ... (existing logic)
            # 收集该摄像头的最新检测
            # 注意：last_detections 可能包含多个目标
            if processor.last_detections:
                for det in processor.last_detections:
                    # 构造标准化的事件对象
                    plate_text = det.get('plate', 'Unknown')
                    # 如果是 Flow 模式，plate 字段可能就是类别名 (e.g. Car, Person)
                    alarm_type = det.get('alarm_type', 'normal')
                    is_new_alarm = bool(det.get('is_new_alarm', False))
                    try:
                        if alarm_type in ('plate', 'static') and is_new_alarm and suppressed_plates:
                            rule_plate = det.get('rule_plate') or plate_text or ''
                            normalized_plate = str(rule_plate).replace(" ", "").upper()
                            if normalized_plate and normalized_plate in suppressed_plates:
                                is_new_alarm = False
                    except Exception:
                        pass
                    
                    active_events.append({
                        'camera_id': cam_id,
                        'plate': plate_text,
                        'color': det.get('color', 'Unknown'),
                        'plate_color': det.get('plate_color', 'Unknown'),
                        'score': int(det.get('score', 0) * 100), # 转换为百分比整数
                        'color_conf': det.get('color_conf', 0),
                        'static_duration': round(det.get('static_duration', 0.0), 1),
                        'timestamp': det.get('timestamp', 0.0),
                        'alarm_type': alarm_type, # 新增：传递告警类型
                        'is_new_alarm': is_new_alarm,
                        'alarm_key': f"{cam_id}:{round(float(det.get('timestamp', 0.0) or 0.0), 3)}:{alarm_type}:{plate_text}"
                    })
            
            # 收集状态信息
            data[cam_id] = {
                'timestamp': processor.current_video_time,
                'duration': processor.duration,
                'mode': getattr(processor, 'mode', 'lpr'),
                'flow_stats': getattr(processor, 'session_flow_stats', None) if getattr(processor, 'mode', 'lpr') == 'flow' else None
            }
            if data[cam_id]['mode'] == 'flow':
                stats = data[cam_id]['flow_stats'] or {}
                totals['person'] += int(stats.get('person', 0) or 0)
                totals['vehicle'] += int(stats.get('vehicle', 0) or 0)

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
@csrf_exempt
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
@csrf_exempt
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
                
            if target_id in processors:
                processors[target_id].set_overlay(enabled)
                return JsonResponse({'status': 'success'})
            return JsonResponse({'status': 'error', 'message': 'Camera not running'}, status=404)
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)

@login_required
@csrf_exempt
def stop_camera_api(request):
    """停止指定的摄像头或视频任务，并从数据库中移除"""
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            camera_id = data.get('camera_id')
            
            # 尝试转换为 int
            try:
                target_id = int(camera_id)
            except:
                target_id = camera_id
                
            # 1. 停止运行中的处理器 (如果是任务，还会清理文件)
            if target_id in processors:
                _cleanup_task_resources(target_id)
                logger.info(f"Stopped processor for {target_id}")
            
            # 2. [FIX] 从数据库中彻底删除设备记录
            # 只有这样，刷新页面后才不会再次出现
            if isinstance(target_id, int):
                try:
                    cam = MonitorCamera.objects.filter(id=target_id).first()
                    if cam and cam.source_type == 'file':
                        _safe_delete_uploaded_video(cam.source_address)
                    count, _ = MonitorCamera.objects.filter(id=target_id).delete()
                    if count > 0:
                        logger.info(f"Deleted MonitorCamera {target_id} from database")
                except Exception as e:
                    logger.error(f"Failed to delete MonitorCamera {target_id}: {e}")
            
            return JsonResponse({'status': 'success'})
        except Exception as e:
            logger.exception("Error stopping camera")
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)

@login_required
def get_camera_settings(request, camera_id):
    try:
        camera = MonitorCamera.objects.get(id=camera_id)
        return JsonResponse({
            'status': 'success',
            'mode': camera.mode,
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
@csrf_exempt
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
            mode = data.get('mode') # New mode parameter
            run_mode = data.get('run_mode') # Parallel Mode Switch
            
            # Parking configuration
            parking_lot_id = data.get('parking_lot_id')
            role = data.get('role')

            camera = MonitorCamera.objects.get(id=camera_id)
            camera.brightness = brightness
            camera.contrast = contrast
            camera.saturation = saturation
            camera.sharpness = sharpness
            camera.target_fps = target_fps
            camera.roi_area = roi_str
            if mode:
                camera.mode = mode
            if run_mode:
                camera.run_mode = run_mode
            
            # Update parking config
            if parking_lot_id is not None:
                if parking_lot_id == '':
                    camera.parking_lot = None
                else:
                    camera.parking_lot_id = int(parking_lot_id)
            
            if role:
                camera.role = role

            camera.save()
            
            # 解析 ROI
            roi_tuple = None
            if roi_str:
                try:
                    parts = [int(x.strip()) for x in roi_str.split(',')]
                    if len(parts) == 4:
                        roi_tuple = tuple(parts)
                except:
                    pass
            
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
                    mode=mode,
                    run_mode=run_mode
                )
                
            return JsonResponse({'status': 'success'})
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)

@login_required
@csrf_exempt
def update_task_settings(request):
    """更新上传视频任务的参数（不存库，只更新内存）"""
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            task_id = data.get('task_id')
            brightness = int(data.get('brightness', 0))
            contrast = int(data.get('contrast', 0))
            saturation = int(data.get('saturation', 0))
            sharpness = int(data.get('sharpness', 0))
            target_fps = int(data.get('target_fps', 0))
            frame_skip = int(data.get('frame_skip', 0))
            roi_str = data.get('roi', '')
            
            # 解析 ROI
            roi_tuple = None
            if roi_str:
                try:
                    parts = [int(x.strip()) for x in roi_str.split(',')]
                    if len(parts) == 4:
                        roi_tuple = tuple(parts)
                except:
                    pass
            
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
    # 尝试解析为整数 (camera_id)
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

@login_required
@csrf_exempt
def upload_test_video_api(request):
    if request.method == 'POST' and request.FILES.get('video'):
        try:
            video_file = request.FILES['video']
            mode = request.POST.get('mode', 'lpr') # Accept mode
            run_mode = request.POST.get('run_mode', 'analysis_first') # Accept run_mode, default to analysis_first if not provided
            parking_lot_id = request.POST.get('parking_lot_id') # New param
            role = request.POST.get('role') # New param
            
            print(f"DEBUG: upload_test_video_api received mode={mode}, run_mode={run_mode}, filename={video_file.name}")
            
            # 保存视频文件
            ext = os.path.splitext(video_file.name)[1]
            if not ext:
                ext = '.mp4'
            filename = f"test_{uuid.uuid4().hex}{ext}"
            dst_path = _get_video_spool_dir() / filename
            with open(dst_path, 'wb') as f:
                for chunk in video_file.chunks():
                    f.write(chunk)
            
            # 强制使用正斜杠，兼容 Windows/OpenCV
            abs_path = str(dst_path).replace('\\', '/')
                
            # 创建 MonitorCamera
            camera_data = {
                'name': f"测试-{video_file.name}",
                'source_type': 'file',
                'source_address': abs_path,
                'is_active': True,
                'mode': mode,
                'run_mode': run_mode,
                'is_temporary': True
            }
            
            if parking_lot_id:
                camera_data['parking_lot_id'] = int(parking_lot_id)
            if role:
                camera_data['role'] = role
                
            camera = MonitorCamera.objects.create(**camera_data)
            
            # 预热 Processor 以确保模式正确加载
            if camera.id not in processors:
                try:
                    p = VideoProcessor(camera.source_address, camera_id=camera.id)
                    p.set_mode(mode)
                    # 确保参数也更新到 Processor 实例中
                    p.update_params(run_mode=run_mode)
                    processors[camera.id] = p
                    logger.info(f"Initialized processor for uploaded video camera {camera.id} with mode {mode}, run_mode {run_mode}")
                except Exception as e:
                    logger.error(f"Failed to pre-init processor for camera {camera.id}: {e}")
            
            return JsonResponse({
                'status': 'success',
                'camera_id': camera.id,
                'source': video_file.name
            })
            
        except Exception as e:
            logger.exception("Upload test video failed")
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
            
    return JsonResponse({'status': 'error', 'message': 'Invalid request'}, status=400)

@login_required
def connect_manual_source(request):
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            source = data.get('source')
            mode = data.get('mode', 'lpr') # Accept mode
            parking_lot_id = data.get('parking_lot_id') # New param
            role = data.get('role') # New param
            
            print(f"DEBUG: connect_manual_source received mode={mode}, source={source}")
            
            if not source:
                return JsonResponse({'status': 'error', 'message': '请输入有效的源地址'}, status=400)
            
            # 查找或创建专用的"手动输入设备"
            # 如果指定了停车场，最好创建新设备，而不是复用"手动输入设备"
            # 为了简单，我们每次都创建新设备，或者根据 source 地址判断
            
            if parking_lot_id:
                 # 创建新的专用设备
                camera = MonitorCamera.objects.create(
                    name=f"手动-{source[:10]}...",
                    source_type='rtsp',
                    source_address=source,
                    is_active=True,
                    mode=mode,
                    parking_lot_id=int(parking_lot_id),
                    role=role
                )
            else:
                # 兼容旧逻辑
                camera, created = MonitorCamera.objects.get_or_create(
                    name="手动输入设备",
                    defaults={
                        'source_type': 'rtsp', # 默认类型，实际由Processor处理
                        'source_address': source,
                        'is_active': True,
                        'mode': mode
                    }
                )
                # 如果已存在，更新地址
                if not created:
                    camera.source_address = source
                    camera.is_active = True
                    camera.mode = mode
                    camera.save()
            
            # 清除缓存，强制重新加载Processor
            if camera.id in processors:
                del processors[camera.id]
                
            return JsonResponse({'status': 'success', 'camera_id': camera.id})
            
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)

@login_required
def monitor_view(request):
    """
    实时监控页面 (通用入口)
    根据 GET 参数 mode 决定模式，默认为 'lpr'
    """
    mode = request.GET.get('mode', 'lpr')
    
    # 停止所有临时任务 (Cleanup)
    # 只清理临时上传任务（UUID字符串），保留持久化的监控源（整数ID）
    for cam_id in list(processors.keys()):
        if isinstance(cam_id, str) and not cam_id.isdigit():
            _cleanup_task_resources(cam_id)
    
    # 根据模式设置标题和默认行为
    titles = {
        'lpr': '车辆识别监控',
        'flow': '人流/车流统计监控',
        'helmet': '头盔检测监控',
        'parking': '车位管理监控'
    }
    
    # 获取所有活跃摄像头
    cameras = MonitorCamera.objects.filter(is_active=True)
    
    # 如果是 parking 模式，我们不需要强制切换摄像头的识别模式(lpr/flow/helmet)
    # 因为 parking 模式依赖于底层的 lpr 或 flow。
    # 但为了简单，如果用户没指定，我们可以默认设为 lpr，或者保持原样。
    # 这里我们只针对 lpr/flow/helmet 三种基础模式进行强制切换。
    if mode in ['lpr', 'flow', 'helmet']:
        for camera in cameras:
            if camera.mode != mode:
                camera.mode = mode
                camera.save()
    
    # [NEW] Prepare Parking Dashboard Data
    parking_dashboard_data = []
    if mode == 'parking':
        lots = ParkingLot.objects.all()
        for lot in lots:
            entry_cams = MonitorCamera.objects.filter(parking_lot=lot, role='entry', is_active=True)
            exit_cams = MonitorCamera.objects.filter(parking_lot=lot, role='exit', is_active=True)
            monitor_cams = MonitorCamera.objects.filter(parking_lot=lot, role='monitor', is_active=True)
            
            parking_dashboard_data.append({
                'lot': lot,
                'entry_cams': entry_cams,
                'exit_cams': exit_cams,
                'monitor_cams': monitor_cams
            })
    
    return render(request, 'recognition/monitor.html', {
        'cameras': cameras,
        'page_mode': mode,
        'page_title': titles.get(mode, '实时监控'),
        'parking_dashboard_data': parking_dashboard_data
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
@csrf_exempt
def quick_add_source_api(request):
    """
    一键接入：根据来源类型创建并启用设备，返回 camera_id。
    入参：{type: 'usb'|'rtsp'|'file', value: 索引或URL或绝对路径, name?: 可选, mode?: 可选}
    """
    if request.method != 'POST':
        return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)
    try:
        data = json.loads(request.body)
        src_type = data.get('type')
        value = data.get('value')
        name = data.get('name')
        mode = data.get('mode') or 'lpr'
        run_mode = data.get('run_mode') or 'play_first'
        
        if not src_type or value is None:
            return JsonResponse({'status': 'error', 'message': '参数缺失'}, status=400)
        
        if src_type == 'usb':
            idx = str(value)
            camera = MonitorCamera.objects.create(
                name=name or f'本机USB-{idx}',
                source_type='webcam',
                source_address=idx,
                is_active=True,
                mode=mode,
                run_mode=run_mode
            )
        elif src_type == 'rtsp':
            url = str(value)
            camera = MonitorCamera.objects.create(
                name=name or f'本机RTSP',
                source_type='rtsp',
                source_address=url,
                is_active=True,
                mode=mode,
                run_mode=run_mode
            )
        elif src_type == 'file':
            path = str(value).replace('\\', '/')
            camera = MonitorCamera.objects.create(
                name=name or os.path.basename(path),
                source_type='file',
                source_address=path,
                is_active=True,
                mode=mode,
                run_mode=run_mode
            )
        else:
            return JsonResponse({'status': 'error', 'message': '不支持的类型'}, status=400)
        
        if camera.id in processors:
            del processors[camera.id]
        
        return JsonResponse({'status': 'success', 'camera_id': camera.id})
    except Exception as e:
        return JsonResponse({'status': 'error', 'message': str(e)}, status=500)

@login_required
def monitor_flow_view(request):
    return redirect(reverse('monitor') + '?mode=flow')

@login_required
def monitor_helmet_view(request):
    return redirect(reverse('monitor') + '?mode=helmet')

@login_required
def monitor_parking_view(request):
    return redirect(reverse('monitor') + '?mode=parking')

@login_required
def video_feed(request, camera_id):
    return StreamingHttpResponse(get_camera_stream(camera_id),
                               content_type='multipart/x-mixed-replace; boundary=frame')

@login_required
def get_latest_events(request):
    # 获取最近10条识别记录
    events = RecognitionEvent.objects.select_related('camera').order_by('-timestamp')[:10]
    data = []
    
    # 获取未处理的告警
    alarms = AlarmEvent.objects.filter(status='new').select_related('recognition_event').order_by('-created_at')[:5]
    alarm_data = []
    
    for alarm in alarms:
        alarm_data.append({
            'id': alarm.id,
            'message': alarm.message,
            'plate': alarm.recognition_event.plate_number,
            'time': alarm.created_at.strftime('%H:%M:%S')
        })
    
    for event in events:
        data.append({
            'plate': event.plate_number,
            'confidence': int(event.confidence * 100), # 转换为百分比
            'color': event.car_color,
            'color_conf': int(event.car_color_confidence * 100), # 转换为百分比
            'static_duration': round(event.static_duration, 1),
            'time': event.timestamp.strftime('%H:%M:%S'),
            'camera': event.camera.name if event.camera else 'Unknown'
        })
        
    return JsonResponse({
        'events': data,
        'alarms': alarm_data
    })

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
    device = get_object_or_404(MonitorCamera, pk=pk)
    if request.method == 'POST':
        form = MonitorCameraForm(request.POST, instance=device)
        if form.is_valid():
            device = form.save()
            
            # 如果设备正在运行，需要更新参数或重启
            if device.id in processors:
                # 简单起见，如果修改了源地址或模式，可能需要重启
                # 这里我们至少更新参数
                processors[device.id].update_params(
                    brightness=device.brightness,
                    contrast=device.contrast,
                    saturation=device.saturation,
                    sharpness=device.sharpness,
                    target_fps=device.target_fps,
                    roi=None, # TODO: parse roi
                    mode=device.mode
                )
                # 解析 ROI
                if device.roi_area:
                    try:
                        parts = [int(x.strip()) for x in device.roi_area.split(',')]
                        if len(parts) == 4:
                            processors[device.id].update_params(roi=tuple(parts))
                    except:
                        pass
                        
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
        if device.id in processors:
            processors[device.id].stop()
            del processors[device.id]
        
        # Soft delete
        device.is_deleted = True
        device.deleted_at = timezone.now()
        device.is_active = False # Deactivate
        device.save()
        
        messages.success(request, '设备已移入回收站')
        return redirect('device_list')
    return render(request, 'recognition/device_confirm_delete.html', {'device': device})

@csrf_exempt
@login_required
def mark_helmet_violation(request, pk):
    """
    标记头盔检测记录为正确或错误
    """
    if request.method != 'POST':
        return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)
        
    try:
        violation = HelmetViolation.objects.get(pk=pk)
        data = json.loads(request.body)
        is_correct = data.get('is_correct')
        
        if is_correct is None:
            return JsonResponse({'status': 'error', 'message': 'Missing is_correct field'}, status=400)
            
        violation.is_correct = bool(is_correct)
        violation.save()
        
        logger.info(f"User {request.user} marked HelmetViolation {pk} as {'Correct' if is_correct else 'Incorrect'}")
        
        return JsonResponse({'status': 'success'})
        
    except HelmetViolation.DoesNotExist:
        return JsonResponse({'status': 'error', 'message': 'Record not found'}, status=404)
    except Exception as e:
        logger.error(f"Error marking helmet violation: {e}")
        return JsonResponse({'status': 'error', 'message': str(e)}, status=500)

@csrf_exempt
@login_required
def mark_recognition_event(request, pk):
    """
    标记车牌识别记录为正确或错误
    """
    if request.method != 'POST':
        return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)
        
    try:
        event = RecognitionEvent.objects.get(pk=pk)
        data = json.loads(request.body)
        is_correct = data.get('is_correct')
        
        if is_correct is None:
            return JsonResponse({'status': 'error', 'message': 'Missing is_correct field'}, status=400)
            
        event.is_correct = bool(is_correct)
        event.save()
        
        logger.info(f"User {request.user} marked RecognitionEvent {pk} as {'Correct' if is_correct else 'Incorrect'}")
        
        return JsonResponse({'status': 'success'})
        
    except RecognitionEvent.DoesNotExist:
        return JsonResponse({'status': 'error', 'message': 'Record not found'}, status=404)
    except Exception as e:
        logger.error(f"Error marking recognition event: {e}")
        return JsonResponse({'status': 'error', 'message': str(e)}, status=500)

@login_required
def history_view(request):
    events = RecognitionEvent.objects.select_related('camera').all()
    cameras = MonitorCamera.objects.all()
    
    # 筛选参数
    plate = request.GET.get('plate')
    color = request.GET.get('color')
    camera_id = request.GET.get('camera_id')
    date_from = request.GET.get('date_from')
    date_to = request.GET.get('date_to')
    
    conf_min = request.GET.get('conf_min')
    conf_max = request.GET.get('conf_max')
    static_min = request.GET.get('static_min')
    static_max = request.GET.get('static_max')
    
    sort_by = request.GET.get('sort_by', 'timestamp')
    order = request.GET.get('order', 'desc')
    
    # 过滤逻辑
    if plate:
        if '*' in plate:
            # 支持通配符搜索，将 * 替换为 regex 的 .*
            pattern = plate.replace('*', '.*')
            events = events.filter(plate_number__iregex=pattern)
        else:
            events = events.filter(plate_number__icontains=plate)
            
    if color:
        events = events.filter(car_color__icontains=color)
        
    if camera_id:
        events = events.filter(camera_id=camera_id)
        
    if date_from:
        events = events.filter(timestamp__date__gte=date_from)
    if date_to:
        events = events.filter(timestamp__date__lte=date_to)
        
    if conf_min:
        try:
            events = events.filter(confidence__gte=float(conf_min))
        except ValueError:
            pass
    if conf_max:
        try:
            events = events.filter(confidence__lte=float(conf_max))
        except ValueError:
            pass
            
    if static_min:
        try:
            events = events.filter(static_duration__gte=float(static_min))
        except ValueError:
            pass
    if static_max:
        try:
            events = events.filter(static_duration__lte=float(static_max))
        except ValueError:
            pass
            
    # 排序
    allowed_sort_fields = {
        'timestamp': 'timestamp',
        'confidence': 'confidence',
        'static_duration': 'static_duration'
    }
    
    sort_field = allowed_sort_fields.get(sort_by, 'timestamp')
    if order == 'desc':
        sort_field = '-' + sort_field
        
    events = events.order_by(sort_field)
        
    # 分页
    paginator = Paginator(events, 20)
    page_number = request.GET.get('page')
    page_obj = paginator.get_page(page_number)
    
    context = {
        'page_obj': page_obj,
        'cameras': cameras,
        # 传递当前筛选状态
        'plate': plate,
        'color': color,
        'camera_id': int(camera_id) if camera_id and camera_id.isdigit() else '',
        'date_from': date_from,
        'date_to': date_to,
        'conf_min': conf_min,
        'conf_max': conf_max,
        'static_min': static_min,
        'static_max': static_max,
        'sort_by': sort_by,
        'order': order
    }
    
    return render(request, 'recognition/history.html', context)

@login_required
def helmet_history_view(request):
    """
    头盔检测历史记录视图
    """
    events = HelmetViolation.objects.select_related('camera').all()
    cameras = MonitorCamera.objects.all()
    
    # 筛选参数
    camera_id = request.GET.get('camera')
    date_from = request.GET.get('date_from')
    date_to = request.GET.get('date_to')
    conf_min = request.GET.get('conf_min')
    conf_max = request.GET.get('conf_max')
    
    if camera_id:
        events = events.filter(camera_id=camera_id)
    if date_from and date_from != 'None':
        events = events.filter(timestamp__date__gte=date_from)
    if date_to and date_to != 'None':
        events = events.filter(timestamp__date__lte=date_to)
    if conf_min and conf_min != 'None':
        try:
            events = events.filter(confidence__gte=float(conf_min))
        except ValueError:
            pass
    if conf_max and conf_max != 'None':
        try:
            events = events.filter(confidence__lte=float(conf_max))
        except ValueError:
            pass
        
    # [优化] 自动清理过期的头盔检测记录 (保留最近7天)
    # 这是一个简单的触发式清理，更好的做法是使用 Celery 或 Crontab
    # 为了避免每次请求都触发，可以使用随机概率
    import random
    if random.random() < 0.1: # 10% 概率触发清理
        try:
            # 获取保留天数配置 (默认 30 天)
            try:
                days = int(SystemConfig.get('retention_days', default=30))
            except (ValueError, TypeError):
                days = 30
            
            cutoff_date = timezone.now() - datetime.timedelta(days=days)
            # 先找到要删除的记录
            old_records = HelmetViolation.objects.filter(timestamp__lt=cutoff_date)
            # 删除关联的图片文件
            for record in old_records:
                if record.snapshot_path:
                    try:
                        file_path = os.path.join(settings.MEDIA_ROOT, record.snapshot_path)
                        if os.path.exists(file_path):
                            os.remove(file_path)
                    except Exception:
                        pass
            # 批量删除数据库记录
            deleted_count, _ = old_records.delete()
            if deleted_count > 0:
                print(f"Auto-cleaned {deleted_count} old helmet violation records.")
        except Exception as e:
            print(f"Auto-cleanup failed: {e}")

    # 排序
    events = events.order_by('-timestamp')
    
    # 分页
    paginator = Paginator(events, 20)
    page_number = request.GET.get('page')
    page_obj = paginator.get_page(page_number)
    
    context = {
        'page_obj': page_obj,
        'cameras': cameras,
        'camera_id': int(camera_id) if camera_id and camera_id.isdigit() else '',
        'date_from': date_from,
        'date_to': date_to,
        'conf_min': conf_min,
        'conf_max': conf_max,
    }
    
    return render(request, 'recognition/helmet_history.html', context)

@login_required
def export_helmet_csv(request):
    events = HelmetViolation.objects.select_related('camera').all()
    
    ids = request.GET.get('ids')
    if ids:
        id_list = ids.split(',')
        events = events.filter(id__in=id_list)
    else:
        # Filters
        camera_id = request.GET.get('camera')
        date_from = request.GET.get('date_from')
        date_to = request.GET.get('date_to')
        conf_min = request.GET.get('conf_min')
        conf_max = request.GET.get('conf_max')
        
        if camera_id:
            events = events.filter(camera_id=camera_id)
        if date_from and date_from != 'None':
            events = events.filter(timestamp__date__gte=date_from)
        if date_to and date_to != 'None':
            events = events.filter(timestamp__date__lte=date_to)
        if conf_min and conf_min != 'None':
            try:
                events = events.filter(confidence__gte=float(conf_min))
            except ValueError:
                pass
        if conf_max and conf_max != 'None':
            try:
                events = events.filter(confidence__lte=float(conf_max))
            except ValueError:
                pass

    response = HttpResponse(
        content_type='text/csv',
        headers={'Content-Disposition': f'attachment; filename="helmet_violations_{datetime.date.today()}.csv"'},
    )
    response.write(u'\ufeff'.encode('utf8'))
    
    writer = csv.writer(response)
    writer.writerow(['时间', '来源设备', '违规类型', '置信度', '人工复核'])
    
    for event in events:
        is_correct_str = "未复核"
        if event.is_correct is True:
            is_correct_str = "正确"
        elif event.is_correct is False:
            is_correct_str = "误报"
            
        writer.writerow([
            event.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            event.camera.name if event.camera else '未知设备',
            '未戴头盔',
            f"{event.confidence:.2f}",
            is_correct_str
        ])
        
    return response

@login_required
@admin_required
def clean_video_cache(request):
    """
    手动清理上传视频缓存
    """
    try:
        # 1. Stop all task processors
        count = 0
        for key in list(processors.keys()):
            if isinstance(key, str) and not key.isdigit():
                _cleanup_task_resources(key)
                count += 1
        
        # 2. Clean spool directory
        spool_dir = _get_video_spool_dir()
        deleted_files = 0
        if spool_dir.exists():
            for f in spool_dir.glob("*.mp4"):
                try:
                    # 检查是否被占用? Windows下如果被占用会报错
                    # 简单尝试删除
                    f.unlink()
                    deleted_files += 1
                except Exception:
                    pass
                    
        messages.success(request, f"清理完成: 停止了 {count} 个任务, 删除了 {deleted_files} 个文件")
    except Exception as e:
        messages.error(request, f"清理失败: {str(e)}")
    return redirect('system_maintenance')

@login_required
def download_helmet_photos(request):
    import zipfile
    import io
    
    events = HelmetViolation.objects.select_related('camera').all()
    
    ids = request.GET.get('ids')
    if ids:
        id_list = ids.split(',')
        events = events.filter(id__in=id_list)
    else:
        # Filters (same as above, limited to 500)
        camera_id = request.GET.get('camera')
        date_from = request.GET.get('date_from')
        date_to = request.GET.get('date_to')
        conf_min = request.GET.get('conf_min')
        conf_max = request.GET.get('conf_max')
        
        if camera_id:
            events = events.filter(camera_id=camera_id)
        if date_from and date_from != 'None':
            events = events.filter(timestamp__date__gte=date_from)
        if date_to and date_to != 'None':
            events = events.filter(timestamp__date__lte=date_to)
        if conf_min and conf_min != 'None':
            try:
                events = events.filter(confidence__gte=float(conf_min))
            except ValueError:
                pass
        if conf_max and conf_max != 'None':
            try:
                events = events.filter(confidence__lte=float(conf_max))
            except ValueError:
                pass
        events = events[:500]

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
        for event in events:
            if not event.snapshot_path:
                continue
            
            file_path = os.path.join(settings.MEDIA_ROOT, event.snapshot_path)
            if not os.path.exists(file_path):
                continue
                
            time_str = event.timestamp.strftime('%Y%m%d%H%M%S')
            cam_name = event.camera.name if event.camera else "Unknown"
            
            def clean(s): return re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', '', str(s))
            
            new_name = f"{time_str}_{clean(cam_name)}_no_helmet.jpg"
            zf.write(file_path, new_name)
            
    buffer.seek(0)
    response = HttpResponse(buffer, content_type='application/zip')
    response['Content-Disposition'] = f'attachment; filename="helmet_snapshots_{datetime.date.today()}.zip"'
    return response

@login_required
@admin_required
@csrf_exempt
def delete_batch_helmet_events(request):
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            ids = data.get('ids', [])
            if not ids:
                return JsonResponse({'status': 'error', 'message': 'No IDs provided'})
            
            events = HelmetViolation.objects.filter(id__in=ids)
            count = 0
            for event in events:
                if event.snapshot_path:
                    path = os.path.join(settings.MEDIA_ROOT, event.snapshot_path)
                    if os.path.exists(path):
                        try:
                            os.remove(path)
                        except Exception:
                            pass
                count += 1
            
            events.delete()
            return JsonResponse({'status': 'success', 'count': count})
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)

@login_required
@csrf_exempt
def batch_rerecognize_helmet_events(request):
    """
    批量重识别头盔记录
    """
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            ids = data.get('ids', [])
            if not ids:
                return JsonResponse({'status': 'error', 'message': 'No IDs provided'})

            events = HelmetViolation.objects.filter(id__in=ids)
            success_count = 0
            
            import cv2
            import numpy as np
            from recognition.core.video_processor import VideoProcessor
            
            # 实例化处理器并初始化头盔检测器
            processor = VideoProcessor(camera_id='temp', source_address='temp')
            # 强制设置模式为 helmet 以触发 _init_helmet_detector
            processor.mode = 'helmet' 
            processor._init_helmet_detector()
            
            if not processor.helmet_ready:
                 return JsonResponse({'status': 'error', 'message': 'Helmet detector failed to initialize'})

            for event in events:
                if not event.snapshot_path:
                    continue
                    
                path = os.path.join(settings.MEDIA_ROOT, event.snapshot_path)
                if not os.path.exists(path):
                    continue
                    
                try:
                    # 读取图片
                    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        continue
                        
                    # 调用头盔检测
                    # 改为直接调用底层头盔检测，跳过"人+车"的严格绑定逻辑，适应局部抓拍图
                    results = processor.helmet_detector._detect_with_helmet(img)
                    print(f"DEBUG: Rerecognize event {event.id}, results: {len(results)}")
                    
                    if results:
                        # 取置信度最高的检测结果
                        # _detect_with_helmet 返回的是 [{'bbox':..., 'conf':..., 'status':...}]
                        best_res = max(results, key=lambda x: x['conf'])
                        print(f"DEBUG: Best result: {best_res['status']} {best_res['conf']}")
                        
                        # Draw the new detection on the image (Re-generate record visualization)
                        # Only draw the best result to avoid clutter
                        box = best_res['bbox']
                        conf = best_res['conf']
                        status = best_res['status']
                        
                        # Determine color
                        color = (0, 0, 255) # Red (BGR) for no_helmet
                        label = f"No Helmet {conf:.2f}"
                        if status == 'wearing_helmet':
                            color = (0, 255, 0) # Green for wearing
                            label = f"Helmet {conf:.2f}"
                            
                        # Draw box
                        cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), color, 2)
                        # Draw label background
                        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                        cv2.rectangle(img, (box[0], box[1] - 20), (box[0] + tw, box[1]), color, -1)
                        # Draw label text
                        cv2.putText(img, label, (box[0], box[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        
                        # Overwrite the snapshot file
                        # Use cv2.imencode + tobytes to handle special characters in path if needed, 
                        # but here we use the path directly if it worked for reading. 
                        # Wait, reading used numpy fromfile. Writing should too.
                        is_success, buffer = cv2.imencode(".jpg", img)
                        if is_success:
                            buffer.tofile(path)
                        
                        if status == 'no_helmet':
                            # 依然是未戴头盔，更新置信度
                            event.confidence = conf
                            event.save()
                        elif status == 'wearing_helmet':
                            # 检测到戴头盔了 -> 说明原记录是误报
                            # 自动标记为"误报" (is_correct=False)
                            event.is_correct = False
                            # 更新置信度
                            event.confidence = conf
                            event.save()
                        else:
                            # Unknown status
                            pass
                    else:
                        print(f"DEBUG: No results found for event {event.id}")
                        # 如果什么都没检测到（可能图片截取问题或模型漏检），暂时不更新
                        pass
                    
                    # 只要处理流程走通，无论结果如何都计数，给用户反馈“已处理”
                    success_count += 1
                        
                except Exception as e:
                    print(f"Helmet re-recognize error for {event.id}: {e}")
                    continue

            return JsonResponse({'status': 'success', 'count': success_count})
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)

@csrf_exempt
def handle_browser_extension_request(request):
    """
    静默处理浏览器插件（如作业帮）发出的无关请求，避免后台报 404 警告。
    """
    return JsonResponse({'status': 'ok'}, status=200)

@login_required
def export_history_csv(request):
    events = RecognitionEvent.objects.select_related('camera').all()
    
    # 优先检查 IDs 参数
    ids = request.GET.get('ids')
    if ids:
        id_list = ids.split(',')
        events = events.filter(id__in=id_list)
    else:
        # 复用筛选逻辑
        plate = request.GET.get('plate')
        color = request.GET.get('color')
        camera_id = request.GET.get('camera_id')
        date_from = request.GET.get('date_from')
        date_to = request.GET.get('date_to')
        
        conf_min = request.GET.get('conf_min')
        conf_max = request.GET.get('conf_max')
        static_min = request.GET.get('static_min')
        static_max = request.GET.get('static_max')
        
        sort_by = request.GET.get('sort_by', 'timestamp')
        order = request.GET.get('order', 'desc')
        
        if plate:
            if '*' in plate:
                pattern = plate.replace('*', '.*')
                events = events.filter(plate_number__iregex=pattern)
            else:
                events = events.filter(plate_number__icontains=plate)
                
        if color:
            events = events.filter(car_color__icontains=color)
            
        if camera_id:
            events = events.filter(camera_id=camera_id)
            
        if date_from:
            events = events.filter(timestamp__date__gte=date_from)
        if date_to:
            events = events.filter(timestamp__date__lte=date_to)
            
        if conf_min:
            try:
                events = events.filter(confidence__gte=float(conf_min))
            except ValueError:
                pass
        if conf_max:
            try:
                events = events.filter(confidence__lte=float(conf_max))
            except ValueError:
                pass
                
        if static_min:
            try:
                events = events.filter(static_duration__gte=float(static_min))
            except ValueError:
                pass
        if static_max:
            try:
                events = events.filter(static_duration__lte=float(static_max))
            except ValueError:
                pass
                
        # 排序
        allowed_sort_fields = {
            'timestamp': 'timestamp',
            'confidence': 'confidence',
            'static_duration': 'static_duration'
        }
        
        sort_field = allowed_sort_fields.get(sort_by, 'timestamp')
        if order == 'desc':
            sort_field = '-' + sort_field
            
        events = events.order_by(sort_field)
        
    response = HttpResponse(
        content_type='text/csv',
        headers={'Content-Disposition': f'attachment; filename="recognition_history_{datetime.date.today()}.csv"'},
    )
    
    # 添加BOM以支持Excel中文显示
    response.write(u'\ufeff'.encode('utf8'))
    
    writer = csv.writer(response)
    writer.writerow(['识别时间', '车牌号', '车辆颜色', '置信度', '静止时长(秒)', '来源设备', '照片文件名'])
    
    for event in events:
        snapshot_name = os.path.basename(event.snapshot_path) if event.snapshot_path else ''
        writer.writerow([
            event.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            event.plate_number,
            event.car_color,
            event.confidence,
            event.static_duration,
            event.camera.name if event.camera else 'Unknown',
            snapshot_name
        ])
        
    return response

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
            
            if not name:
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
                
            lot.save()
            return JsonResponse({'status': 'success', 'message': '更新成功'})
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)})
            
    elif request.method == 'DELETE':
        lot.delete()
        return JsonResponse({'status': 'success', 'message': '删除成功'})

@login_required
def download_photos_zip(request):
    """批量下载照片 (ZIP)"""
    import zipfile
    import io
    
    events = RecognitionEvent.objects.select_related('camera').all()
    
    ids = request.GET.get('ids')
    if ids:
        id_list = ids.split(',')
        events = events.filter(id__in=id_list)
    else:
        # 复用筛选逻辑 (如果没有 IDs，则使用当前筛选条件)
        # ... (略去重复筛选代码，为简化起见，如果没有 IDs，只允许导出前 100 条或报错？)
        # 考虑到性能，如果未选择 ID，则应用当前 URL 参数过滤
        plate = request.GET.get('plate')
        color = request.GET.get('color')
        # ... 简单实现几个主要过滤
        if plate:
            if '*' in plate:
                events = events.filter(plate_number__iregex=plate.replace('*', '.*'))
            else:
                events = events.filter(plate_number__icontains=plate)
        if color:
            events = events.filter(car_color__icontains=color)
            
        # 限制数量，防止服务器炸裂
        events = events[:500] 

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
        for event in events:
            if not event.snapshot_path:
                continue
                
            file_path = os.path.join(settings.MEDIA_ROOT, event.snapshot_path)
            if not os.path.exists(file_path):
                continue
                
            # 重命名文件: 时间_车牌_颜色_位置_告警类型.jpg
            # 告警类型需要推断 (DB 没有存 alarm_type 字段? 之前 VideoProcessor 存 snapshot 时用了 alarm_type，但 event 里没存)
            # 我们根据 static_duration 和是否在 AlarmEvent 里来推断？
            # 或者简单点，如果有 static_duration > 0 就是静止超时，否则正常？
            # 更好的方式：利用文件名如果已经符合规则。如果旧文件不符合，我们尝试重命名。
            
            # 推断告警类型
            alarm_type_str = "正常记录"
            if event.static_duration > 0:
                alarm_type_str = "静止超时"
            # 检查是否有对应的 AlarmEvent
            if AlarmEvent.objects.filter(recognition_event=event).exists():
                # 简单粗暴，如果有告警记录，就标为告警（可能是重点车牌或静止）
                # 进一步查询
                alarm = AlarmEvent.objects.filter(recognition_event=event).first()
                if alarm and alarm.rule:
                    alarm_type_str = alarm.rule.get_rule_type_display()
            
            time_str = event.timestamp.strftime('%Y%m%d%H%M%S')
            cam_name = event.camera.name if event.camera else "Unknown"
            
            # 清理文件名
            def clean(s): return re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', '', str(s))
            
            new_name = f"{time_str}_{clean(event.plate_number)}_{clean(event.car_color)}_{clean(cam_name)}_{clean(alarm_type_str)}.jpg"
            
            zf.write(file_path, new_name)
            
    buffer.seek(0)
    response = HttpResponse(buffer, content_type='application/zip')
    response['Content-Disposition'] = f'attachment; filename="snapshots_{datetime.date.today()}.zip"'
    return response

@login_required
@admin_required
@csrf_exempt
def delete_batch_events(request):
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            ids = data.get('ids', [])
            if not ids:
                return JsonResponse({'status': 'error', 'message': 'No IDs provided'})
                
            # 删除记录 (Django 会级联删除 AlarmEvent)
            # 但我们需要手动删除图片文件
            events = RecognitionEvent.objects.filter(id__in=ids)
            count = 0
            for event in events:
                if event.snapshot_path:
                    path = os.path.join(settings.MEDIA_ROOT, event.snapshot_path)
                    if os.path.exists(path):
                        try:
                            os.remove(path)
                        except Exception:
                            pass
                count += 1
            
            events.delete()
            return JsonResponse({'status': 'success', 'count': count})
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)

@login_required
@csrf_exempt
def batch_rerecognize_events(request):
    """
    批量重识别
    """
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            ids = data.get('ids', [])
            if not ids:
                return JsonResponse({'status': 'error', 'message': 'No IDs provided'})

            events = RecognitionEvent.objects.filter(id__in=ids)
            success_count = 0
            
            # 导入识别核心
            import cv2
            import numpy as np
            from recognition.core.video_processor import VideoProcessor
            
            # 实例化处理器 (仅用于调用识别方法，不开启摄像头)
            processor = VideoProcessor(camera_id='temp', source_address='temp')
            
            for event in events:
                if not event.snapshot_path:
                    continue
                    
                path = os.path.join(settings.MEDIA_ROOT, event.snapshot_path)
                if not os.path.exists(path):
                    continue
                    
                # 读取图片
                # 注意：cv2.imread 不支持中文路径，需用 np.fromfile
                try:
                    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        continue
                        
                    # 调用识别
                    # 使用 detect_and_draw 进行全流程检测（定位+识别）
                    try:
                        _, detections = processor.detect_and_draw(img)
                    except Exception as e:
                        print(f"Detect error for {event.id}: {e}")
                        continue
                    
                    if detections:
                        # 取置信度最高的一个
                        # 注意：detect_and_draw 返回的字段是 'score' 而不是 'confidence'
                        best_res = max(detections, key=lambda x: x['score'])
                        
                        # 更新字段
                        event.plate_number = best_res['plate']
                        event.confidence = best_res['score']
                        event.plate_color = best_res.get('plate_color', 'Unknown')
                        event.car_color = best_res.get('color', 'Unknown')
                        
                        event.save()
                        success_count += 1
                        
                except Exception as e:
                    print(f"Re-recognize error for {event.id}: {e}")
                    continue

            return JsonResponse({'status': 'success', 'count': success_count})
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)

@login_required
def alarm_history_view(request):
    alarms = AlarmEvent.objects.select_related('rule', 'recognition_event', 'recognition_event__camera').all()
    
    # 筛选
    plate = request.GET.get('plate')
    rule_type = request.GET.get('rule_type')
    status = request.GET.get('status')
    date_from = request.GET.get('date_from')
    date_to = request.GET.get('date_to')
    
    if plate:
        alarms = alarms.filter(recognition_event__plate_number__icontains=plate)
    if rule_type:
        alarms = alarms.filter(rule__rule_type=rule_type)
    if status:
        alarms = alarms.filter(status=status)
    if date_from:
        alarms = alarms.filter(created_at__date__gte=date_from)
    if date_to:
        alarms = alarms.filter(created_at__date__lte=date_to)
        
    # 分页
    paginator = Paginator(alarms, 20)
    page_number = request.GET.get('page')
    page_obj = paginator.get_page(page_number)
    
    return render(request, 'recognition/alarm_history.html', {
        'page_obj': page_obj,
        'plate': plate,
        'rule_type': rule_type,
        'status': status,
        'date_from': date_from,
        'date_to': date_to
    })

@login_required
def export_alarm_csv(request):
    alarms = AlarmEvent.objects.select_related('rule', 'recognition_event', 'recognition_event__camera').all()
    
    # 复用筛选逻辑
    plate = request.GET.get('plate')
    rule_type = request.GET.get('rule_type')
    status = request.GET.get('status')
    date_from = request.GET.get('date_from')
    date_to = request.GET.get('date_to')
    
    if plate:
        alarms = alarms.filter(recognition_event__plate_number__icontains=plate)
    if rule_type:
        alarms = alarms.filter(rule__rule_type=rule_type)
    if status:
        alarms = alarms.filter(status=status)
    if date_from:
        alarms = alarms.filter(created_at__date__gte=date_from)
    if date_to:
        alarms = alarms.filter(created_at__date__lte=date_to)
        
    response = HttpResponse(
        content_type='text/csv',
        headers={'Content-Disposition': f'attachment; filename="alarm_history_{datetime.date.today()}.csv"'},
    )
    
    # 添加BOM以支持Excel中文显示
    response.write(u'\ufeff'.encode('utf8'))
    
    writer = csv.writer(response)
    writer.writerow(['告警时间', '车牌号', '告警类型', '告警消息', '触发位置', '处理状态'])
    
    for alarm in alarms:
        rtype = alarm.rule.get_rule_type_display() if alarm.rule else '未知'
        cam_name = alarm.recognition_event.camera.name if (alarm.recognition_event and alarm.recognition_event.camera) else '未知'
        writer.writerow([
            alarm.created_at.strftime('%Y-%m-%d %H:%M:%S'),
            alarm.recognition_event.plate_number,
            rtype,
            alarm.message,
            cam_name,
            alarm.get_status_display()
        ])
        
    return response

@login_required
@csrf_exempt
def mark_alarm_processed(request, pk):
    if request.method == 'POST':
        try:
            alarm = AlarmEvent.objects.get(pk=pk)
            alarm.status = 'processed'
            alarm.processed_at = timezone.now()
            alarm.save()
            return JsonResponse({'status': 'success'})
        except AlarmEvent.DoesNotExist:
             return JsonResponse({'status': 'error', 'message': 'Alarm not found'}, status=404)
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)

@login_required
@csrf_exempt
def suppress_alarm_api(request):
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            plate = data.get('plate')
            duration = int(data.get('duration', 10)) # minutes
            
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
@csrf_exempt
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
@csrf_exempt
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
                    if device.id in processors:
                        processors[device.id].stop()
                        del processors[device.id]
                
                devices.update(is_deleted=True, deleted_at=timezone.now(), is_active=False)
                messages.success(request, f"成功将 {len(ids)} 个设备移入回收站")
                
            elif action == 'restore':
                devices.update(is_deleted=False, deleted_at=None)
                messages.success(request, f"成功恢复 {len(ids)} 个设备")
                
            elif action == 'permanent_delete':
                count = 0
                for device in devices:
                    # Clean up files
                    if device.source_type == 'file':
                        _safe_delete_uploaded_video(device.source_address)
                    
                    # Clean up related events (Cascaded usually, but good to be explicit if needed)
                    # Django CASCADE handles RecognitionEvent, AlarmEvent etc.
                    device.delete()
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
