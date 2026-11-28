import logging
import time
from urllib.parse import urlencode, urlsplit
from django.conf import settings
from django.shortcuts import render, redirect, get_object_or_404
from django.templatetags.static import static
import shutil
import tempfile
import io
import zipfile
import re
from pathlib import Path
from django.core.management import call_command
from django.http import FileResponse, JsonResponse, HttpResponse
from django.urls import reverse
from django.views.decorators.http import require_GET, require_http_methods
from django.contrib.auth.decorators import login_required, user_passes_test
from django.contrib import messages
from django.utils import timezone
from django.db import models, transaction
from .models import AlarmRule, AlarmSound, MonitorCamera, ParkingHistory, ParkingLot, SystemConfig
from .forms import AlarmRuleForm, MonitorCameraForm
from .live_bridge import LiveBridge
from .event_history import pending_count, pending_events
from .media_paths import VIDEO_SUFFIXES, get_video_spool_dir, resolve_video_path, safe_delete_uploaded_video
import csv
import datetime
import json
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
@require_GET
def get_alarm_sounds(request):
    sound = AlarmSound.objects.filter(is_default=True).order_by('-pk').first()
    return JsonResponse({'url': sound.file.url if sound else static('sounds/alarm.wav')})


@login_required
@admin_required
@require_http_methods(['GET', 'POST'])
def alarm_sound_settings(request):
    if request.method == 'POST':
        action = request.POST.get('action')
        if action == 'upload':
            audio = request.FILES.get('file')
            if not audio or Path(audio.name).suffix.lower() not in {'.mp3', '.wav', '.ogg'} or audio.size > 10 * 1024 * 1024:
                messages.error(request, '请选择不超过 10 MB 的 MP3、WAV 或 OGG 文件')
            else:
                AlarmSound.objects.create(name=(request.POST.get('name', '').strip() or audio.name)[:100], file=audio)
                messages.success(request, '已添加提示音')
        elif action == 'default':
            AlarmSound.objects.filter(is_default=True).update(is_default=False)
            pk = request.POST.get('sound', '')
            if pk.isascii() and pk.isdecimal() and len(pk) < 10:
                AlarmSound.objects.filter(pk=pk).update(is_default=True)
            messages.success(request, '已更新默认提示音')
        elif action == 'delete':
            pk = request.POST.get('sound', '')
            if not pk.isascii() or not pk.isdecimal() or len(pk) >= 10:
                return HttpResponse(status=400)
            sound = get_object_or_404(AlarmSound, pk=pk)
            sound.file.delete(save=False)
            sound.delete()
            messages.success(request, '已删除提示音')
        else:
            return HttpResponse(status=400)
        return redirect('alarm_sound_settings')
    return render(request, 'recognition/alarm_sound_settings.html', {
        'sounds': AlarmSound.objects.order_by('-is_default', '-created_at'),
    })



logger = logging.getLogger(__name__)


def _video_references():
    return {
        resolve_video_path(path)
        for path in MonitorCamera.objects.filter(source_type='file').values_list('source_address', flat=True)
    }


@login_required
@require_GET
def monitor_view(request):
    # A shortcut can highlight a result panel; never use it as a detector setting.
    panel = request.GET.get('panel', '')
    return render(request, 'recognition/monitor.html', {
        'selected_panel': panel if panel in {'plates', 'flow', 'helmet'} else '',
    })


@login_required
@require_GET
def monitor_legacy_redirect(request, panel):
    return redirect(f"{reverse('monitor')}?panel={panel}")


@login_required
@require_http_methods(['POST'])
def connect_manual_source(request):
    """Register a source only; all capture is owned by the live worker."""
    if not is_admin(request.user):
        return JsonResponse({'status': 'error', 'message': '仅管理员可接入设备。'}, status=403)
    try:
        data = json.loads(request.body)
        source = data['source']
        if not isinstance(source, str) or not 0 < len(source := source.strip()) <= 500:
            raise ValueError
        if source.isascii() and source.isdecimal() and int(source) <= 99:
            source = str(int(source))
            source_type, name = 'webcam', f'USB 摄像头 {source}'
        elif '://' in source:
            parsed = urlsplit(source)
            if parsed.scheme not in {'rtsp', 'http', 'https'} or not parsed.hostname:
                raise ValueError
            # Reading port also validates its range and representation.
            parsed.port
            source_type, name = 'rtsp', '网络视频源'
        elif Path(source).is_absolute() and Path(source).suffix.lower() in VIDEO_SUFFIXES and Path(source).is_file():
            source_type, name = 'file', Path(source).name
        else:
            raise ValueError
    except (ValueError, KeyError, TypeError, OSError):
        return JsonResponse({'status': 'error', 'message': '请输入 USB 索引、RTSP / HTTP 地址或服务器上的视频文件。'}, status=400)

    with transaction.atomic():
        camera = MonitorCamera.objects.select_for_update().filter(
            source_type=source_type, source_address=source, is_deleted=False,
        ).order_by('-is_active', 'pk').first()
        if camera is None:
            camera = MonitorCamera.objects.create(name=name[:100], source_type=source_type, source_address=source)
        elif not camera.is_active:
            camera.is_active = True
            camera.save(update_fields=['is_active'])
    return JsonResponse({'status': 'success', 'camera_id': camera.pk})


@login_required
@require_GET
def monitor_live_api(request):
    bridge = LiveBridge()
    worker = bridge.worker()
    cameras = []
    for camera in MonitorCamera.objects.filter(is_active=True, is_deleted=False).select_related('parking_lot').order_by('name', 'pk'):
        state = bridge.state(camera, worker=worker)
        status = state['status'] if worker else 'unavailable'
        cameras.append({
            'id': camera.pk, 'name': camera.name, 'status': status,
            'source_type': camera.source_type, 'source_label': camera.get_source_type_display(),
            'role': camera.role, 'edit_url': reverse('device_edit', args=[camera.pk]) if is_admin(request.user) else '',
            'parking_name': camera.parking_lot.name if camera.parking_lot_id else '',
            'parking_url': (f"{reverse('statistics')}?{urlencode({'mode': 'parking', 'lot': camera.parking_lot_id})}#parking-title"
                            if camera.parking_lot_id else ''),
            'detections': state.get('detections', []) if status == 'live' else [],
            'counts': state.get('counts', {}) if status == 'live' else {},
            'frame_url': reverse('video_feed', args=[camera.pk]) if status == 'live' else '',
            'frame_version': state.get('version'),
        })
    selected = pending_events()
    def display_time(value):
        return (timezone.localtime(value) if timezone.is_aware(value) else value).strftime('%m-%d %H:%M:%S')

    events = [{
        'id': f"{row['kind']}:{row['event_id']}", 'title': row['type_label'],
        'camera': row['device_name'], 'time': display_time(row['event_time']),
        'url': row['detail_url'], 'type': row['business_type'], 'status': row['status_label'],
        'plate': row['plate'], 'evidence_url': row['evidence_url'],
    } for row in selected]
    response = JsonResponse({'worker_online': bool(worker), 'cameras': cameras, 'events': events,
                             'pending_count': pending_count()})
    response['Cache-Control'] = 'no-store'
    return response


@login_required
@require_GET
def video_feed(request, camera_id):
    camera = get_object_or_404(MonitorCamera, pk=camera_id, is_active=True, is_deleted=False)
    frame = LiveBridge().frame(camera, annotated=request.GET.get('annotated') == '1')
    response = HttpResponse(frame or b'', content_type='image/jpeg', status=200 if frame else 404)
    response['Cache-Control'] = 'private, no-store'
    response['X-Content-Type-Options'] = 'nosniff'
    return response


@login_required
@admin_required
@require_http_methods(['POST'])
def device_active(request, pk):
    camera = get_object_or_404(MonitorCamera, pk=pk, is_deleted=False)
    action = request.POST.get('action')
    if action not in ('enable', 'pause'):
        return HttpResponse(status=400)
    MonitorCamera.objects.filter(pk=camera.pk, is_deleted=False).update(
        is_active=action == 'enable', status='offline', online_since=None, error_message='',
    )
    messages.success(request, '已启用，等待连接' if action == 'enable' else '已停用，历史记录保留')
    return redirect('device_list')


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

        messages.success(request, '告警规则删除成功')
        return redirect('rule_list')
    return render(request, 'recognition/rule_confirm_delete.html', {'rule': rule})

# --- Device Management Views ---

@login_required
@admin_required
def device_list(request):
    devices = MonitorCamera.objects.filter(is_deleted=False).order_by('-created_at')
    bridge = LiveBridge()
    worker = bridge.worker()
    for device in devices:
        state = bridge.state(device, worker=worker)
        device.desk_status = state['status'] if worker or not device.is_active else 'unavailable'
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
                MonitorCamera.objects.filter(pk=pk).update(status='offline', online_since=None)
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
@require_http_methods(['POST'])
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
@require_http_methods(['GET', 'POST'])
def parking_settings(request, pk=None):
    lot = get_object_or_404(ParkingLot, pk=pk) if pk is not None else None
    all_devices = MonitorCamera.objects.filter(is_deleted=False).order_by('name', 'pk')
    devices = all_devices.filter(models.Q(parking_lot__isnull=True) | models.Q(parking_lot=lot))
    if request.method == 'POST':
        name = request.POST.get('name', '').strip()
        try:
            capacity = int(request.POST.get('capacity', ''))
            occupied = int(request.POST.get('occupied', ''))
            entry = {int(value) for value in request.POST.getlist('entry')}
            exits = {int(value) for value in request.POST.getlist('exit')}
            if (not name or len(name) > 100 or not 1 <= capacity <= 1_000_000 or not 0 <= occupied <= capacity
                    or entry & exits):
                raise ValueError
        except ValueError:
            messages.error(request, '请填写有效名称、容量和占用数。同一设备不能同时作为入口和出口。')
        else:
            with transaction.atomic():
                chosen = list(all_devices.select_for_update().filter(pk__in=entry | exits))
                old_lot = ParkingLot.objects.select_for_update().get(pk=pk) if pk else None
                if (len(chosen) != len(entry | exits)
                        or any(cam.parking_lot_id not in (None, pk) for cam in chosen)):
                    messages.error(request, '设备不存在，或已绑定其他停车场。')
                else:
                    previous = (old_lot.current_count, old_lot.total_capacity) if old_lot else None
                    lot = old_lot or ParkingLot()
                    lot.name, lot.total_capacity, lot.current_count = name, capacity, occupied
                    lot.save()
                    all_devices.filter(parking_lot=lot, role__in=['entry', 'exit']).exclude(
                        pk__in=entry | exits,
                    ).update(parking_lot=None, role='monitor')
                    all_devices.filter(pk__in=entry).update(parking_lot=lot, role='entry')
                    all_devices.filter(pk__in=exits).update(parking_lot=lot, role='exit')
                    if previous != (occupied, capacity):
                        ParkingHistory.objects.create(parking_lot=lot, occupied_count=occupied,
                                                      available_count=capacity - occupied)
                    messages.success(request, '停车配置已保存')
                    return redirect(reverse('statistics') + f'?lot={lot.pk}')
    return render(request, 'recognition/parking_settings.html', {
        'lot': lot, 'devices': devices, 'lots': ParkingLot.objects.order_by('name', 'pk'),
    })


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
                devices.update(is_deleted=True, deleted_at=timezone.now(), is_active=False, status='offline', online_since=None)
                messages.success(request, f"成功将 {len(ids)} 个设备移入回收站")
                
            elif action == 'restore':
                devices.update(is_deleted=False, deleted_at=None)
                messages.success(request, f"成功恢复 {len(ids)} 个设备")
                
            elif action == 'permanent_delete':
                count = 0
                for device in devices.filter(is_deleted=True):
                    device.delete()
                    count += 1
                messages.success(request, f"永久删除 {count} 个设备")
                
            else:
                return JsonResponse({'status': 'error', 'message': 'Invalid action'})
                
            return JsonResponse({'status': 'success'})
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)
