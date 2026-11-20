from datetime import datetime
import logging
import uuid

import cv2
import torch
import numpy as np
import os
import time
import re
import random
import threading
import queue
from django.utils import timezone
from django.db import close_old_connections, transaction
from recognition.models import (
    AlarmEvent, AlarmRule, AlarmSuppression, HelmetViolation,
    MonitorCamera, RecognitionEvent, TrafficFlowStat,
)
from django.conf import settings
try:
    from PIL import Image, ImageDraw, ImageFont
    _PIL_AVAILABLE = True
except Exception:
    _PIL_AVAILABLE = False

from .model_loader import CORE_DIR, ModelLoader
from .utils.general import non_max_suppression_face, scale_coords
from .utils.datasets import letterbox
from .plate_recognition.plate_rec import get_plate_result
from .plate_recognition.color_rec import plate_color_rec
from .car_recognition.car_rec import get_color_and_score
from .helmet_detector import detect_coco_objects
from .iou_tracker import IoUTracker
from . import global_state

# DeepSort imports
from .deep_sort_pytorch.utils.parser import get_config
from .deep_sort_pytorch.deep_sort import DeepSort


logger = logging.getLogger(__name__)
FLOW_VEHICLE_TYPES = {2: 'car', 5: 'bus', 7: 'truck'}

def calculate_iou(box1, box2):
    """
    计算两个矩形框的 IoU (Intersection over Union)
    box: [x1, y1, x2, y2]
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    union = area1 + area2 - intersection
    
    if union <= 0:
        return 0
    
    return intersection / union

class VideoProcessor:
    def __init__(self, source_address=None, camera_id=None):
        # --- Critical State Initialization (Must be first) ---
        self.current_video_time = 0.0 # 当前视频时间戳(秒)
        self.duration = 0.0         # 视频总时长(秒)
        self.last_detections = []   # 最新检测结果
        
        # 默认运行模式：如果是文件上传任务(camera_id=None)，默认设为 'play_first'；
        # 如果是监控摄像头(camera_id!=None)，默认为 'analysis_first' (或由外部 update_params 设置)
        if camera_id is None:
            self.run_mode = 'play_first'
        else:
            self.run_mode = 'analysis_first'
            
        self.stopped = False        # 停止标志
        self.show_overlay = True    # 是否显示叠加层
        self.current_frame = None   # 缓存当前最新帧
        self.analysis_queue = queue.Queue(maxsize=1) # 异步分析队列 (只保留最新一帧)
        self.latest_analysis_result = None # 异步分析结果缓存
        self.analysis_thread = None
        self._inference_lock = threading.RLock()
        # -----------------------------------------------------

        self.source = source_address
        self.camera_id = camera_id
        print(f"DEBUG: VideoProcessor initialized. Source: {self.source}, Camera ID: {self.camera_id}")
        self.cap_backend = None
        
        # 使用单例加载模型
        self.model_loader = ModelLoader()
        models = self.model_loader.get_models()
        
        self.device = models['device']
        self.detect_model = models['detect_model']
        self.plate_rec_model = models['plate_rec_model']
        self.color_model = models['plate_color_model']
        self.car_color_model = models['car_color_model']

        self.flow_model = None
        self.deepsort = None
        self.flow_ready = False
        self.flow_init_error = None
        self.last_flow_save_error = None
        
        self.helmet_detector = None
        self.helmet_ready = False
        self.helmet_init_error = None
        self.recent_helmet_violations = []

        try:
            self.flow_model = self.model_loader.get_flow_model()
            self.deepsort = self._create_flow_tracker()
            self.flow_ready = True
        except Exception as exc:
            self.flow_init_error = str(exc)
            logger.exception("Could not initialize traffic flow tracking")

        self.processed_ids = set() # Track IDs processed in current interval
        self.last_flow_save_time = time.time()
        self.session_flow_stats = {'person': 0, 'vehicle': 0, 'types': {}}
        self.person_conf_thres = 0.45
        self.person_min_h_ratio = 0.03
        self.person_min_area_ratio = 0.0004
        self.person_min_aspect_ratio = 1.2
        self.person_count_min_frames = 10
        
        # Class Stability History
        # { track_id: [class_id1, class_id2, ...] }
        self.track_class_history = {}
        
        # Line Crossing Counting State
        # Format: { track_id: { line_idx: 'big' or 'small' } }
        self.track_side_status = {} 
        # Counters for line crossing
        # List of dicts: [{'up': 0, 'down': 0}, ...]
        self.line_counts = []
        
        # Multiple Lines
        # List of [x1, y1, x2, y2, color, thickness]
        self.count_lines = [] 
        
        self.current_flow_stats = {
            'person': 0,
            'vehicle': 0,
            'types': {}
        }
        
        self.img_size = 640
        self.conf_thres = 0.25 # Lowered from 0.45 to 0.25 to improve recall
        self.iou_thres = 0.5
        overlay_cfg = getattr(settings, 'LPR_OVERLAY', {})
        self.overlay_font_scale = overlay_cfg.get('font_scale', 0.75)
        self.overlay_line_spacing = overlay_cfg.get('line_spacing', 20)
        self.overlay_color = tuple(overlay_cfg.get('text_color', (0, 255, 0)))
        
        # 缓存机制：记录上一次识别到的车牌和时间 {plate_no: timestamp}
        self.last_seen_plates = {}
        self.parking_session_tracker = {}
        self.parking_box_tracks = {}
        self.parking_box_track_next_id = 1
        self.parking_box_iou_threshold = 0.25
        self.parking_box_ttl = 5.0
        self.parking_box_min_hits = 3
        self.parking_line_confirm_frames = 2
        self.parking_count_line_rel_y = 0.5
        self.parking_count_cooldown_seconds = 2.0
        self.parking_last_count_time = {}
        # --- Parking Track State Machine ---
        # { track_id: {
        #     'state': 'entering' | 'present' | 'counted' | 'exiting',
        #     'first_seen': timestamp,
        #     'last_seen': timestamp,
        #     'count_trigger_time': timestamp, # When it was counted
        #     'role_at_trigger': 'entry' | 'exit', # Which gate triggered it
        #     'entry_vector': (dx, dy), # Direction when entered
        #     'is_rollback_candidate': bool
        # } }
        self.parking_tracks = {}
        self.parking_min_dwell = 0.5 # 500ms
        self.parking_rollback_window = 10.0 # 10s allowed for rollback
        
        self.last_alarm_times = {} # 记录上一次触发告警的时间 {plate_no: timestamp}
        self.parking_track_id_counter = 0
        self.confirmed_alarm_tracks = [] # 记录确认的告警轨迹 [{'box':..., 'plate':..., 'timestamp':...}]
        self.debounce_seconds = 5.0 # 相同车牌N秒内不重复记录
        self.last_saved_vehicle = {} # 去重缓存: {normalized_plate: {'box':[x1,y1,x2,y2], 'time':ts}}
        
        # 加载重点车牌列表 (初始化时加载一次，后续可以考虑定时刷新)
        self.alarm_plates = {}
        self.static_rules = [] # List of (threshold, rule_obj) (Global Rules)
        self.specific_static_rules = {} # Map: normalized_plate -> (threshold, rule_obj)
        self.last_suppression_update = 0.0
        self._load_alarm_rules()
        self.last_rule_check_time = time.time() # 记录上次检查规则的时间
        
        self.seek_request = None  # 存储 seek 目标（秒）
        self.stream_generation = 0
        self._stream_condition = threading.Condition()
        self._stream_thread = None
        self._stream_viewers = 0
        self._stream_chunk = None
        self._stream_sequence = 0
        
        # --- Save/Write Frequency Controls ---
        self.save_min_interval_per_plate = getattr(settings, 'LPR_SAVE_MIN_INTERVAL_PER_PLATE', 30.0)  # seconds
        self.global_rate_per_min = max(1, int(getattr(settings, 'LPR_GLOBAL_RATE_PER_MIN', 30)))       # tokens/min
        # token bucket
        self._bucket_capacity = self.global_rate_per_min
        self._bucket_tokens = self._bucket_capacity
        self._bucket_last_refill = time.time()
        
        # 画面参数
        self.brightness = 0
        self.contrast = 0
        self.saturation = 0
        self.sharpness = 0
        self.roi = None # (x, y, w, h)
        self.target_fps = 0 # 0 表示不限制
        self.frame_skip = 0 # 跳帧数 (0=不跳, 1=每2帧取1帧, 3=每4帧取1帧)
        
        # 静止检测相关
        # 结构: {plate_no: {'last_center': (x, y), 'last_box': [x1, y1, x2, y2], 'static_start_time': video_timestamp, 'last_update_time': video_timestamp}}
        self.vehicle_tracks = {}
        self.static_speed_threshold = 10.0 # 像素/秒，小于此速度认为静止
        self.static_iou_threshold = 0.90 # IoU 阈值，大于此值认为静止

    def _get_parking_role_and_lot(self):
        if not self.camera_id:
            return None, None
        if not hasattr(self, 'camera_role_cache'):
            self.camera_role_cache = {'role': None, 'parking_lot_id': None, 'time': 0}
        if time.time() - self.camera_role_cache.get('time', 0) > 10.0:
            cam = MonitorCamera.objects.only('role', 'parking_lot_id').get(id=self.camera_id)
            self.camera_role_cache = {'role': cam.role, 'parking_lot_id': cam.parking_lot_id, 'time': time.time()}
        return self.camera_role_cache.get('role'), self.camera_role_cache.get('parking_lot_id')

    def _get_parking_count_line_y(self, frame_h):
        try:
            rel = float(self.parking_count_line_rel_y)
        except Exception:
            rel = 0.5
        rel = max(0.1, min(0.9, rel))
        return int(frame_h * rel)

    def _parking_update_from_boxes(self, boxes, timestamp, role, parking_lot_id, line_y):
        tracks = self.parking_box_tracks
        if tracks:
            for tid in list(tracks.keys()):
                if timestamp - tracks[tid]['last_seen'] > self.parking_box_ttl:
                    del tracks[tid]

        if not boxes:
            return

        assigned = set()
        for box in boxes:
            try:
                cy = (box[1] + box[3]) / 2.0
            except Exception:
                continue
            side = 1 if cy >= line_y else 0
            best_id = None
            best_iou = 0.0
            for tid, trk in tracks.items():
                if tid in assigned:
                    continue
                iou = calculate_iou(trk['box'], box)
                if iou > best_iou:
                    best_iou = iou
                    best_id = tid

            if best_id is not None and best_iou >= self.parking_box_iou_threshold:
                trk = tracks[best_id]
                trk['box'] = box
                trk['last_seen'] = timestamp
                trk['hit_streak'] = trk.get('hit_streak', 0) + 1
                trk['current_side'] = side
                assigned.add(best_id)
            else:
                tid = self.parking_box_track_next_id
                self.parking_box_track_next_id += 1
                tracks[tid] = {
                    'box': box,
                    'last_seen': timestamp,
                    'hit_streak': 1,
                    'counted': False,
                    'last_side': side,
                    'side_pending': None,
                    'side_pending_frames': 0,
                    'current_side': side,
                }
                assigned.add(tid)

        for tid in assigned:
            trk = tracks.get(tid)
            if not trk:
                continue
            side = trk.get('current_side', trk.get('last_side', 0))
            last_side = trk.get('last_side', side)
            if side == last_side:
                trk['side_pending'] = None
                trk['side_pending_frames'] = 0
                continue

            pending = trk.get('side_pending')
            if pending == side:
                trk['side_pending_frames'] = trk.get('side_pending_frames', 0) + 1
            else:
                trk['side_pending'] = side
                trk['side_pending_frames'] = 1

            if trk.get('side_pending_frames', 0) < self.parking_line_confirm_frames:
                continue

            trk['last_side'] = side
            trk['side_pending'] = None
            trk['side_pending_frames'] = 0

            if trk.get('counted'):
                continue
            if trk.get('hit_streak', 0) < self.parking_box_min_hits:
                continue

            key = (role, parking_lot_id)
            last_time = self.parking_last_count_time.get(key, -1e18)
            if timestamp - last_time < self.parking_count_cooldown_seconds:
                continue

            trk['counted'] = True
            self.parking_last_count_time[key] = timestamp
            if role == 'entry':
                self._trigger_parking_change(parking_lot_id, -1)
                print(f"ParkingCount entry camera={self.camera_id} lot={parking_lot_id} track={tid}")
            elif role == 'exit':
                self._trigger_parking_change(parking_lot_id, 1)
                print(f"ParkingCount exit camera={self.camera_id} lot={parking_lot_id} track={tid}")

    def _update_parking_logic_iou(self, box, timestamp, role, parking_lot_id):
        """
        基于简单的会话(Session)逻辑进行车位计数 (15s Gap)
        - 只有当车辆出现(New Session)时计数
        - 只有当车辆消失 > 15秒 (Session Expired) 后再次出现才算新的
        """
        best_iou = 0
        best_track_id = None
        
        # 1. 尝试匹配现有会话 (Session)
        # self.parking_session_tracker = { track_id: {'box': [], 'last_seen': ts} }
        for tid, session in self.parking_session_tracker.items():
            iou = calculate_iou(session['box'], box)
            if iou > 0.5 and iou > best_iou:
                best_iou = iou
                best_track_id = tid
        
        if best_track_id is not None:
            # 匹配成功：更新最后一次出现时间
            self.parking_session_tracker[best_track_id]['box'] = box
            self.parking_session_tracker[best_track_id]['last_seen'] = timestamp
            # 不计数，因为还在同一个会话中
        else:
            # 匹配失败：新车辆出现 (New Session) -> 触发计数
            # 生成新 Session ID
            new_id = f"{timestamp}_{random.randint(1000, 9999)}"
            self.parking_session_tracker[new_id] = {
                'box': box,
                'last_seen': timestamp,
                'first_seen': timestamp
            }
            
            # 触发计数变更
            if role == 'entry':
                # 入场: 车位 -1 (Occupied +1)
                self._trigger_parking_change(parking_lot_id, -1)
                print(f"Parking Entry Counted (New Session {new_id})")
            elif role == 'exit':
                # 出场: 车位 +1 (Occupied -1)
                self._trigger_parking_change(parking_lot_id, 1)
                print(f"Parking Exit Counted (New Session {new_id})")
        
        # 2. 清理过期会话 (Session Cleanup)
        # 如果超过 15秒 没出现，移除会话
        keys_to_remove = []
        for tid, session in self.parking_session_tracker.items():
            if timestamp - session['last_seen'] > 15.0:
                keys_to_remove.append(tid)
        
        for k in keys_to_remove:
            del self.parking_session_tracker[k]
            # print(f"Parking Session {k} expired (>15s)")

    def _trigger_parking_change(self, parking_lot_id, delta):
        try:
            from recognition.models import ParkingLot
            from recognition.models import ParkingHistory
            with transaction.atomic():
                lot = ParkingLot.objects.select_for_update().get(id=parking_lot_id)
                if delta == -1:
                    lot.current_count = min(lot.total_capacity, lot.current_count + 1)
                elif delta == 1:
                    lot.current_count = max(0, lot.current_count - 1)
                lot.save(update_fields=['current_count'])
                last_history = ParkingHistory.objects.filter(parking_lot=lot).order_by('-timestamp').first()
                should_create_history = True
                if last_history:
                    dt = timezone.now() - last_history.timestamp
                    if dt.total_seconds() < 60:
                        should_create_history = False
                if should_create_history:
                    ParkingHistory.objects.create(
                        parking_lot=lot,
                        occupied_count=lot.current_count,
                        available_count=lot.total_capacity - lot.current_count
                    )
        except Exception as e:
            print(f"Failed to update parking lot: {e}")
        return

    def _create_flow_tracker(self):
        cfg = get_config()
        cfg.merge_from_file(str(CORE_DIR / 'deep_sort_pytorch/configs/deep_sort.yaml'))
        params = cfg.DEEPSORT
        path = CORE_DIR / params.REID_CKPT
        if not path.is_file():
            logger.info("Using weight-free IoU tracker (DeepSORT weights are not installed)")
            return IoUTracker()
        return DeepSort(
            str(path),
            max_dist=params.MAX_DIST,
            min_confidence=params.MIN_CONFIDENCE,
            nms_max_overlap=params.NMS_MAX_OVERLAP,
            max_iou_distance=params.MAX_IOU_DISTANCE,
            max_age=params.MAX_AGE,
            n_init=params.N_INIT,
            nn_budget=params.NN_BUDGET,
            use_cuda=self.device.type == 'cuda',
        )

    def stop(self):
        """停止视频流处理并保存尚未落库的流量。"""
        with self._inference_lock:
            self.stopped = True
            self.save_flow_stats()
        with self._stream_condition:
            self._stream_condition.notify_all()
        self._update_camera_status('offline')

    def _write_flow_stats(self, stats, start_time):
        if not stats['person'] and not stats['vehicle']:
            return
        TrafficFlowStat.objects.create(
            camera_id=self.camera_id,
            start_time=start_time,
            end_time=timezone.now(),
            person_count=stats['person'],
            vehicle_count=stats['vehicle'],
            vehicle_types=stats['types'],
        )

    def save_flow_stats(self):
        """保存视频流量区间，写入失败时保留计数以便重试。"""
        with self._inference_lock:
            start_time = datetime.fromtimestamp(
                self.last_flow_save_time, tz=timezone.get_default_timezone() if settings.USE_TZ else None,
            )
            try:
                self._write_flow_stats(self.current_flow_stats, start_time)
            except Exception as exc:
                self.last_flow_save_error = str(exc)
                logger.exception("Could not save traffic flow statistics")
                return
            self.last_flow_save_error = None
            self.processed_ids.clear()
            self.track_class_history.clear()
            self.current_flow_stats = {'person': 0, 'vehicle': 0, 'types': {}}
            self.last_flow_save_time = time.time()

    def seek(self, seconds):
        """设置跳转目标，下一次 process_stream 循环时生效"""
        self.seek_request = float(seconds)
        # 跳转时清除轨迹缓存，避免误判静止
        self.vehicle_tracks.clear()
    
    def set_overlay(self, enabled):
        self.show_overlay = bool(enabled)
        
    def _init_helmet_detector(self):
        self.helmet_detector = self.model_loader.get_helmet_detector()
        self.helmet_ready = self.helmet_detector.initialized
        self.helmet_init_error = self.helmet_detector.init_error
        if self.helmet_init_error:
            logger.error("Could not initialize helmet detection: %s", self.helmet_init_error)

    def update_params(self, brightness=0, contrast=0, saturation=0, sharpness=0, roi=None, target_fps=0, frame_skip=0, run_mode=None):
        """实时更新图像处理参数"""
        self.brightness = int(brightness)
        self.contrast = int(contrast)
        self.saturation = int(saturation)
        self.sharpness = int(sharpness)
        self.roi = roi
        self.target_fps = int(target_fps)
        self.frame_skip = int(frame_skip)
        if run_mode in ('analysis_first', 'play_first'):
            with self._inference_lock:
                self.run_mode = run_mode

    def _queue_analysis(self, frame, timestamp, frame_origin, snapshot_frame, generation):
        if self.analysis_thread is None:
            with self._inference_lock:
                if self.analysis_thread is None and not self.stopped:
                    self.analysis_thread = threading.Thread(target=self._background_analysis_loop, daemon=True)
                    self.analysis_thread.start()
        frame_info = (frame.copy(), timestamp, frame_origin, snapshot_frame, generation)
        try:
            self.analysis_queue.put_nowait(frame_info)
        except queue.Full:
            # 视频优先时保留最新的待分析帧。
            try:
                self.analysis_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.analysis_queue.put_nowait(frame_info)
            except queue.Full:
                pass

    def _background_analysis_loop(self):
        """播放优先时，后台线程只分析队列里的新帧。"""
        while not self.stopped:
            try:
                frame, timestamp, frame_origin, snapshot_frame, generation = self.analysis_queue.get(timeout=1)
            except queue.Empty:
                continue
            try:
                close_old_connections()
                with self._inference_lock:
                    if self.stopped or generation != self.stream_generation or self.run_mode != 'play_first':
                        continue
                    _, detections = self._run_unified(
                        frame, timestamp, still=False, draw=False,
                        frame_origin=frame_origin, snapshot_frame=snapshot_frame,
                    )
                    self.latest_analysis_result = detections
                    self.last_detections = self._offset_detections(detections, frame_origin)
            except Exception:
                logger.exception("Background frame analysis failed")
            finally:
                close_old_connections()

    def _draw_simple_overlay(self, img, detections):
        """轻量级绘制 (仅用于 Play First 模式)"""
        if not detections or not self.show_overlay:
            return img
            
        try:
            # 简单的 OpenCV 绘图，不使用 PIL 以追求极致速度
            for det in detections:
                box = det.get('box')
                if not box:
                    continue
                    
                x1, y1, x2, y2 = map(int, box)
                
                # 根据告警类型决定颜色
                color = (0, 255, 0) # Green
                
                # 尝试解析颜色字符串
                det_color = det.get('color')
                if isinstance(det_color, str):
                    color = {
                        'red': (0, 0, 255), 'yellow': (0, 255, 255),
                        'blue': (255, 0, 0), 'cyan': (255, 255, 0),
                    }.get(det_color.lower(), color) if det['kind'] != 'plate' else color
                
                if det.get('alarm_type') == 'plate':
                    color = (0, 0, 255) # Red
                elif det.get('alarm_type') == 'static':
                    color = (0, 255, 255) # Yellow
                
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                
                # 简单标签
                label = det.get('label') or ''
                if label:
                    # 仅绘制英文/数字，避开中文乱码问题 (OpenCV putText 不支持中文)
                    # 过滤非 ASCII
                    safe_label = re.sub(r'[^\x00-\x7F]+', '', str(label))
                    if safe_label:
                        cv2.putText(img, safe_label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        
        except Exception as e:
            # 绘图失败不影响播放
            pass
        return img

    def _load_alarm_rules(self):
        try:
            # Load plate rules
            plate_rules = AlarmRule.objects.filter(is_active=True, rule_type='plate')
            # Normalize: Remove all whitespaces from the plate number in rule
            # Use 'replace' to strip all spaces (including internal ones)
            self.alarm_plates = {}
            for rule in plate_rules:
                normalized_plate = rule.content.replace(" ", "").upper()
                self.alarm_plates[normalized_plate] = rule
            
            # Load static rules
            static_rules_qs = AlarmRule.objects.filter(is_active=True, rule_type='static')
            self.static_rules = []
            self.specific_static_rules = {}
            
            for rule in static_rules_qs:
                try:
                    content = rule.content.strip()
                    # Support both English and Chinese colons
                    if ":" in content or "：" in content:
                        # Specific rule: "Plate:Time"
                        separator = ":" if ":" in content else "："
                        parts = content.split(separator, 1)
                        plate_str = parts[0].replace(" ", "").upper()
                        threshold = float(parts[1])
                        self.specific_static_rules[plate_str] = (threshold, rule)
                    else:
                        # Global rule: "Time"
                        threshold = float(content)
                        self.static_rules.append((threshold, rule))
                except ValueError:
                    print(f"Invalid static threshold: {rule.content}")
                    
            return self.alarm_plates # Compatible return for legacy calls if any
        except Exception as e:
            print(f"Error loading rules: {e}")
            return {}

    def _update_suppression_cache(self):
        # Update every 30 seconds
        if time.time() - self.last_suppression_update < 30:
            return

        try:
            now = timezone.now()
            active_suppressions = AlarmSuppression.objects.filter(end_time__gt=now)
            self.suppressed_plates = {s.plate: s.end_time for s in active_suppressions}
            self.last_suppression_update = time.time()
        except Exception as e:
            print(f"Error updating suppression cache: {e}")

    def _update_camera_status(self, status, error_msg=None):
        """Update camera status in DB"""
        if not self.camera_id:
            return
            
        try:
            camera = MonitorCamera.objects.get(id=self.camera_id)
            
            # If transitioning to online from non-online, set start time
            if status == 'online':
                if camera.status != 'online' or not camera.online_since:
                    camera.online_since = timezone.now()
                camera.error_message = "" # Clear error
            elif status in ['offline', 'error']:
                # If going offline, maybe calculate runtime? 
                # Runtime is dynamic (now - online_since), so no need to persist duration field unless we want history.
                # For now, just reset/keep online_since? 
                # Usually online_since is cleared when offline? No, keep it to know when it started, 
                # but if it's offline, runtime is valid until it went offline.
                # Let's just update status.
                pass

            camera.status = status
            camera.last_heartbeat = timezone.now()
            
            if error_msg:
                camera.error_message = str(error_msg)
                
            camera.save(update_fields=['status', 'last_heartbeat', 'online_since', 'error_message'])
        except Exception as e:
            print(f"Failed to update camera status: {e}")

    def _create_device_alarm(self, message):
        """Create device alarm"""
        if not self.camera_id:
            return
            
        try:
            # Check for recent similar alarms to avoid spam (e.g. 5 mins)
            # Use Django timezone
            from django.utils import timezone as django_tz
            import datetime
            cutoff = django_tz.now() - datetime.timedelta(minutes=5)
            
            exists = AlarmEvent.objects.filter(
                camera_id=self.camera_id, 
                message=message,
                created_at__gt=cutoff
            ).exists()
            
            if not exists:
                AlarmEvent.objects.create(
                    camera_id=self.camera_id,
                    message=message,
                    status='new'
                )
                print(f"Device Alarm Created: {message}")
        except Exception as e:
            print(f"Failed to create device alarm: {e}")

    def process_stream(self):
        """订阅该处理器的共享 MJPEG 流。"""
        with self._stream_condition:
            if self.stopped:
                return
            self._stream_viewers += 1
            self._start_stream_locked()
            sequence = self._stream_sequence - 1

        try:
            while True:
                with self._stream_condition:
                    self._stream_condition.wait_for(
                        lambda: self.stopped or self._stream_thread is None
                        or (self._stream_chunk is not None and self._stream_sequence != sequence)
                    )
                    if self.stopped or self._stream_thread is None:
                        return
                    sequence = self._stream_sequence
                    chunk = self._stream_chunk
                yield chunk
        finally:
            with self._stream_condition:
                self._stream_viewers -= 1
                if self._stream_viewers == 0:
                    self.stream_generation += 1
                    self._stream_chunk = None
                    self._stream_condition.notify_all()

    def _start_stream_locked(self):
        if self._stream_thread is None and not self.stopped:
            self.stream_generation += 1
            self._stream_thread = threading.Thread(
                target=self._serve_stream, args=(self.stream_generation,), daemon=True,
            )
            self._stream_thread.start()

    def _serve_stream(self, generation):
        capture = None

        def open_capture():
            nonlocal capture
            if capture is not None:
                capture.release()
            capture = self._open_capture(source)
            return capture

        try:
            with self._inference_lock:
                self.latest_analysis_result = None
                self.last_detections = []
            try:
                source = int(self.source)
            except (TypeError, ValueError):
                source = self.source
            cap = open_capture()
            for chunk in self._stream_frames(source, cap, open_capture, generation):
                with self._stream_condition:
                    if self.stopped or generation != self.stream_generation:
                        break
                    self._stream_chunk = chunk
                    self._stream_sequence += 1
                    self._stream_condition.notify_all()
        except Exception:
            logger.exception("Video stream failed")
        finally:
            try:
                if capture is not None:
                    capture.release()
                self.save_flow_stats()
                self._update_camera_status('offline')
            finally:
                close_old_connections()
                with self._stream_condition:
                    self._stream_thread = None
                    # 旧流退出期间到达的观看者由下一条流接管。
                    if self._stream_viewers and generation != self.stream_generation:
                        self._start_stream_locked()
                    self._stream_condition.notify_all()

    def _stream_frames(self, source, cap, open_capture, my_generation):
        if cap and cap.isOpened():
            self._update_camera_status('online')
        else:
            self._update_camera_status('error', "无法连接设备")
            self._create_device_alarm("设备连接失败: 无法打开视频源")
            
        last_heartbeat_time = time.time()
        
        # 检查源是否为图片文件（通过扩展名判断，更稳健）
        # is_image_source = False
        # if isinstance(source, str) and source.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        #     is_image_source = True
        
        # first_frame = None
        # if is_image_source:
        #      ret, first_frame = cap.read()
        #      if not ret:
        #          if cap: cap.release()
        #          return

        if isinstance(source, str):
            # 初始跳转逻辑
            if self.seek_request is not None:
                try:
                    cap.set(cv2.CAP_PROP_POS_MSEC, self.seek_request * 1000)
                    print(f"Seek to {self.seek_request}s")
                    self.seek_request = None
                except Exception as e:
                    print(f"Seek error: {e}")

        frame_count = 0
        is_local_file = isinstance(source, str) and os.path.isfile(source)
        playback_clock = None
        last_playback_timestamp = None
        read_fail_streak = 0
        max_read_fail_streak = 30
        last_open_attempt_time = 0.0
        open_backoff_seconds = 2.0
        while True: # 无限循环，直到外部中断或视频无法读取
            if self.stopped:
                print("Stream stopped by user request")
                break
            
            # Heartbeat (every 10s)
            if time.time() - last_heartbeat_time > 10.0:
                self._update_camera_status('online')
                last_heartbeat_time = time.time()

            start_time = time.time()
            frame_count += 1
            
            # 检查版本，如果发现新的流已经启动，则当前流自动退出
            if self.stream_generation != my_generation:
                print(f"Stream generation {my_generation} aborted (newer gen {self.stream_generation} detected)")
                break

            if cap is None or not cap.isOpened():
                now = time.time()
                if now - last_open_attempt_time >= open_backoff_seconds:
                    last_open_attempt_time = now
                    try:
                        if cap is not None:
                            cap.release()
                    except Exception:
                        pass
                    cap = open_capture()
                    if cap and cap.isOpened():
                        self._update_camera_status('online')
                        open_backoff_seconds = 2.0
                        continue
                    self._update_camera_status('error', "无法打开视频源")
                    open_backoff_seconds = min(10.0, open_backoff_seconds * 1.5)

                msg = "无法打开视频源"
                try:
                    if isinstance(source, str):
                        if not (source.startswith('rtsp://') or source.startswith('http://') or source.startswith('https://')):
                            msg = "文件不存在" if not os.path.exists(source) else "无法解码视频文件"
                        else:
                            msg = "无法连接视频流"
                    else:
                        msg = "无法打开摄像头"
                except Exception:
                    pass

                processed_frame = np.zeros((360, 640, 3), dtype=np.uint8)
                cv2.putText(processed_frame, msg, (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                self.current_frame = processed_frame.copy()
                self.last_detections = []
                ret, buffer = cv2.imencode('.jpg', processed_frame)
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                time.sleep(1.0)
                continue

            processed_frame = None
            try:
                # if is_image_source:
                #     frame = first_frame.copy()
                #     time.sleep(1.0) 
                # else:
                if cap is None or not cap.isOpened():
                    time.sleep(0.2)
                    continue
                
                # 运行时跳转逻辑
                if self.seek_request is not None and isinstance(source, str):
                    try:
                        cap.set(cv2.CAP_PROP_POS_MSEC, self.seek_request * 1000)
                        print(f"Runtime Seek to {self.seek_request}s")
                        self.seek_request = None
                        playback_clock = None
                        continue # 跳转后重新 read
                    except Exception as e:
                        print(f"Runtime Seek error: {e}")
                
                ret, frame = cap.read()
                if not ret:
                    if isinstance(source, str):
                        try:
                            total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                            pos_frames = cap.get(cv2.CAP_PROP_POS_FRAMES)
                        except Exception:
                            total_frames = 0
                            pos_frames = 0

                        if is_local_file and total_frames and pos_frames >= max(0, total_frames - 1):
                            # Never silently replay: that would count the same footage twice.
                            break

                        read_fail_streak += 1
                        if read_fail_streak >= max_read_fail_streak:
                            try:
                                cap.release()
                            except Exception:
                                pass
                            cap = open_capture()
                            read_fail_streak = 0
                            if cap and cap.isOpened():
                                self._update_camera_status('online')
                            else:
                                self._update_camera_status('error', "无法解码视频文件")
                            time.sleep(0.2)
                            continue

                        time.sleep(0.05)
                        continue
                        # ret, frame = cap.read()
                        # if not ret:
                        #     # 重置失败，尝试重新打开
                        #     if cap: cap.release()
                        #     cap = open_capture()
                        #     if cap is None or not cap.isOpened():
                        #         break
                        #     ret, frame = cap.read()
                        #     if not ret: break
                    else:
                        # 摄像头流暂时中断
                        self._update_camera_status('error', "读取视频流失败")
                        self._create_device_alarm("设备运行异常: 视频流中断")
                        time.sleep(0.1)
                        continue
                else:
                    read_fail_streak = 0
                
                # Resize if image is too large (e.g. > 1280 width) to improve performance
                h_orig, w_orig = frame.shape[:2]
                if w_orig > 1280:
                    scale = 1280.0 / w_orig
                    new_h = int(h_orig * scale)
                    frame = cv2.resize(frame, (1280, new_h))
                else:
                    frame = frame
                
                # 如果获取到了帧，先赋值给 processed_frame，确保异常时有图可画
                processed_frame = frame

                timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                self.current_video_time = timestamp

                if is_local_file and self.run_mode == 'play_first':
                    now = time.monotonic()
                    if playback_clock is None or timestamp < last_playback_timestamp:
                        playback_clock = now - timestamp
                    last_playback_timestamp = timestamp
                    delay = playback_clock + timestamp - now
                    if delay > 0:
                        with self._stream_condition:
                            self._stream_condition.wait_for(
                                lambda: self.stopped or my_generation != self.stream_generation,
                                timeout=delay,
                            )
                        if self.stopped or my_generation != self.stream_generation:
                            break

                # 跳帧逻辑 (快进)
                # 如果设置了 frame_skip > 0，则跳过部分帧的推理
                # 但仍然需要更新 processed_frame 以便流继续播放（虽然可能是快进的效果）
                should_skip_inference = False
                if self.frame_skip > 0:
                    if frame_count % (self.frame_skip + 1) != 0:
                        should_skip_inference = True
                
                if should_skip_inference:
                     # 仅做简单的缩放或原样输出，不跑检测模型
                     # 这样可以极大提高处理速度
                     ret, buffer = cv2.imencode('.jpg', processed_frame)
                     if ret:
                         frame_bytes = buffer.tobytes()
                         yield (b'--frame\r\n'
                                b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                     continue

                self.current_frame = frame.copy() # 缓存当前帧用于截图
                
                # 帧率控制
                if self.target_fps > 0:
                    time_per_frame = 1.0 / self.target_fps
                    elapsed = time.time() - start_time
                    if elapsed < time_per_frame:
                        time.sleep(time_per_frame - elapsed)
                
                # 规则热重载检查 (每 30 帧检查一次，或者每秒检查一次)
                if frame_count % 30 == 0:
                    if global_state.LAST_RULE_UPDATE > self.last_rule_check_time:
                        print(f"Reloading rules... (New update at {global_state.LAST_RULE_UPDATE})")
                        self._load_alarm_rules()
                        self.last_rule_check_time = time.time()

                # 图像预处理 (ROI裁剪 & 增强)
                processed_frame_for_detect = frame.copy()
                
                # 1. ROI 裁剪
                roi_offset_x, roi_offset_y = 0, 0
                if self.roi:
                    x, y, w, h = self.roi
                    # 边界检查
                    fh, fw = frame.shape[:2]
                    x = max(0, min(x, fw))
                    y = max(0, min(y, fh))
                    w = max(1, min(w, fw - x))
                    h = max(1, min(h, fh - y))
                    
                    processed_frame_for_detect = frame[y:y+h, x:x+w]
                    roi_offset_x, roi_offset_y = x, y
                
                # 2. 图像增强 (亮度、对比度、饱和度、锐化)
                if self.brightness != 0 or self.contrast != 0 or self.saturation != 0 or self.sharpness != 0:
                    
                    # 2.1 亮度与对比度
                    if self.brightness != 0 or self.contrast != 0:
                        # 优化对比度算法：基于中灰点 (127.5) 拉伸
                        # alpha: 1.0 + contrast/100
                        # beta: brightness
                        alpha = 1.0 + (self.contrast / 100.0)
                        beta = self.brightness
                        
                        # 公式: new = alpha * (old - 127.5) + 127.5 + beta
                        # 这种方式能保证对比度调整时画面不会整体偏移
                        # 为了性能，可以合并运算：new = alpha * old + (127.5 * (1 - alpha) + beta)
                        effective_beta = 127.5 * (1 - alpha) + beta
                        processed_frame_for_detect = cv2.convertScaleAbs(processed_frame_for_detect, alpha=alpha, beta=effective_beta)

                    # 2.2 饱和度
                    if self.saturation != 0:
                        # 转换到 HSV
                        hsv = cv2.cvtColor(processed_frame_for_detect, cv2.COLOR_BGR2HSV)
                        h, s, v = cv2.split(hsv)
                        
                        # 调整 S 通道
                        # 映射: -100~100 -> 0.0~2.0
                        sat_scale = 1.0 + (self.saturation / 100.0)
                        s = cv2.convertScaleAbs(s, alpha=sat_scale, beta=0)
                        
                        # 合并回 BGR
                        hsv = cv2.merge([h, s, v])
                        processed_frame_for_detect = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
                        
                    # 2.3 锐化
                    if self.sharpness != 0:
                        # 使用简单的锐化核
                        # kernel = [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]
                        # 强度可以通过与原图混合来控制
                        
                        # 先做一次标准锐化
                        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
                        sharpened = cv2.filter2D(processed_frame_for_detect, -1, kernel)
                        
                        # 混合: result = original * (1 - strength) + sharpened * strength
                        # strength: 0.0 ~ 1.0 (对应 sharpness 0~100)
                        # 如果 sharpness < 0，可以做模糊? 暂时只支持正向锐化，或者负向做高斯模糊
                        
                        if self.sharpness > 0:
                            strength = self.sharpness / 100.0
                            processed_frame_for_detect = cv2.addWeighted(processed_frame_for_detect, 1.0 - strength, sharpened, strength, 0)
                        else:
                            # 负值做模糊
                            ksize = int(abs(self.sharpness) / 10) | 1 # 奇数
                            if ksize > 1:
                                processed_frame_for_detect = cv2.GaussianBlur(processed_frame_for_detect, (ksize, ksize), 0)

                frame_origin = (roi_offset_x, roi_offset_y)
                if self.run_mode == 'play_first':
                    self._queue_analysis(
                        processed_frame_for_detect, timestamp, frame_origin, self.current_frame, my_generation,
                    )
                    processed_frame = self._draw_simple_overlay(
                        processed_frame_for_detect.copy(), self.latest_analysis_result or [],
                    )
                    if self.show_overlay and self.flow_ready:
                        self._draw_flow_counts(processed_frame)
                else:
                    with self._inference_lock:
                        if my_generation != self.stream_generation:
                            break
                        processed_frame, detections = self._run_unified(
                            processed_frame_for_detect, timestamp, still=False, draw=self.show_overlay,
                            frame_origin=frame_origin, snapshot_frame=self.current_frame,
                        )
                        self.last_detections = self._offset_detections(detections, frame_origin)
            except Exception as e:
                print(f"process_stream error: {e}")
                # 即使检测出错，如果 frame 存在，也应该继续输出视频流
                if processed_frame is None and 'frame' in locals() and frame is not None:
                    processed_frame = frame
                
                # 在画面上绘制错误信息，帮助诊断 "啥也没有" 的问题
                if processed_frame is not None:
                    try:
                        err_msg = f"Error: {str(e)}"
                        cv2.putText(processed_frame, "SYSTEM ERROR", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                        cv2.putText(processed_frame, err_msg, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        
                        import traceback
                        tb_lines = traceback.format_exc().splitlines()
                        y_err = 180
                        for line in tb_lines[-3:]: # Show last 3 lines
                            if len(line) > 80: line = line[:80] + "..."
                            cv2.putText(processed_frame, line, (10, y_err), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                            y_err += 20
                    except:
                        pass

                if processed_frame is None:
                    time.sleep(0.2)
                    continue
            
            ret, buffer = cv2.imencode('.jpg', processed_frame)
            if not ret:
                continue
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    def _detect_helmets(self, frame, canvas, objects, timestamp):
        detections = []
        colors = {
            'no_helmet': ('Red', (0, 0, 255), '未戴头盔'),
            'wearing_helmet': ('Green', (0, 255, 0), '已戴头盔'),
            'unknown': ('Yellow', (0, 255, 255), '检测中'),
        }
        for result in self.helmet_detector.detect(frame, objects):
            box = result['box']
            label = result['status']
            confidence = result.get('score')
            color_name, color, display = colors[label]
            detections.append({
                'kind': 'helmet', 'label': label, 'confidence': confidence,
                'box': box, 'plate': label, 'color': color_name,
                'score': confidence, 'timestamp': timestamp,
                'alarm_type': 'helmet_violation' if label == 'no_helmet' else 'normal', 'crop': None,
            })
            if canvas is not None:
                x1, y1, x2, y2 = box
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
                canvas = self._draw_text(canvas, (x1, y1), [display], [label], color)
        return canvas, detections

    def _open_capture(self, source):
        def _windows_short_path(path_str):
            if os.name != 'nt':
                return None
            try:
                import ctypes
                kernel32 = ctypes.windll.kernel32
                kernel32.GetShortPathNameW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint]
                kernel32.GetShortPathNameW.restype = ctypes.c_uint
                required = kernel32.GetShortPathNameW(path_str, None, 0)
                if not required:
                    return None
                buf = ctypes.create_unicode_buffer(required + 1)
                out_len = kernel32.GetShortPathNameW(path_str, buf, required + 1)
                if out_len:
                    return buf.value
            except Exception:
                return None
            return None

        def _spool_dir():
            try:
                from pathlib import Path
                base_dir = getattr(settings, 'BASE_DIR', None)
                anchor = Path(str(base_dir)).anchor if base_dir else Path.cwd().anchor
                root = Path(anchor) / 'lpr_media' / 'uploads' / 'videos'
                os.makedirs(str(root), exist_ok=True)
                return str(root)
            except Exception:
                return None

        is_url = isinstance(source, str) and (source.startswith(('rtsp://','http://','https://','rtmp://','rtmps://')))
        candidates = [source]

        if isinstance(source, str) and not is_url:
            variants = [source.replace('/', '\\'), source.replace('\\', '/')]
            for v in variants:
                if v and v not in candidates:
                    candidates.append(v)

            resolved = None
            try:
                if not os.path.isabs(source):
                    resolved = os.path.join(str(settings.MEDIA_ROOT), source)
            except Exception:
                resolved = None
            if resolved and resolved not in candidates:
                candidates.append(resolved)
                candidates.append(resolved.replace('\\', '/'))

            existing = [c for c in candidates if isinstance(c, str) and os.path.exists(c)]
            if existing:
                short = _windows_short_path(existing[0])
                if short and short not in candidates:
                    candidates.insert(0, short)

        ffmpeg_backend = getattr(cv2, "CAP_FFMPEG", cv2.CAP_ANY)
        dshow_backend = getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY)
        is_file = isinstance(source, str) and (os.path.splitext(source)[1].lower() in {'.mp4', '.avi', '.mov', '.mkv'})
        if is_url or is_file:
            backends = [ffmpeg_backend, cv2.CAP_ANY, dshow_backend]
        else:
            backends = [cv2.CAP_ANY, ffmpeg_backend, dshow_backend]

        def _try_open(one_source):
            for b in backends:
                try:
                    cap = cv2.VideoCapture(one_source, b)
                    ok = cap.isOpened()
                    print(f"open backend {b}: {ok}")
                    if ok:
                        self.cap_backend = b
                        try:
                            fps = cap.get(cv2.CAP_PROP_FPS)
                            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                            if fps > 0 and frame_count > 0:
                                self.duration = frame_count / fps
                                print(f"Video duration: {self.duration:.2f}s (FPS: {fps})")
                            else:
                                if isinstance(one_source, str) and one_source.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                                    self.duration = 600.0
                                    print(f"Warning: Could not get duration for {one_source}, defaulting to 600s")
                                else:
                                    self.duration = 0.0
                        except Exception:
                            self.duration = 0.0
                        return cap
                    cap.release()
                except Exception as e:
                    print(f"open error backend {b}: {e}")
                    continue
            return None

        for c in candidates:
            cap = _try_open(c)
            if cap:
                return cap

        if isinstance(source, str) and not is_url and os.path.exists(source):
            try:
                import shutil
                import uuid
                spool_root = _spool_dir()
                if spool_root:
                    src_abs = os.path.abspath(source)
                    if os.path.abspath(spool_root) not in src_abs:
                        ext = os.path.splitext(src_abs)[1] or '.mp4'
                        dst = os.path.join(spool_root, f"spool_{uuid.uuid4().hex}{ext}")
                        shutil.copyfile(src_abs, dst)
                        cap = _try_open(dst)
                        if cap:
                            return cap
            except Exception:
                pass

        self.cap_backend = None
        return None

    @staticmethod
    def _offset_detections(detections, origin):
        x, y = origin
        if not (x or y):
            return detections
        shifted = []
        for det in detections:
            result = det.copy()
            for field in ('box', 'vehicle_box'):
                box = det.get(field)
                if box and box[0] is not None:
                    result[field] = [box[0] + x, box[1] + y, box[2] + x, box[3] + y]
            shifted.append(result)
        return shifted

    def _save_detections(self, detections, frame, *, still):
        self._save_plate_detections([det for det in detections if det['kind'] == 'plate'], frame)
        self._save_helmet_violations(detections, frame, still=still)
        if not still and time.time() - self.last_flow_save_time >= (60 if self.camera_id else 5):
            self.save_flow_stats()

    def _save_helmet_violations(self, detections, frame, *, still):
        current_time = time.time()
        self.recent_helmet_violations = [
            entry for entry in self.recent_helmet_violations
            if current_time - entry['timestamp'] < 5.0
        ]
        for det in detections:
            if det['kind'] != 'helmet' or det['label'] != 'no_helmet':
                continue
            box = det['box']
            if not still and any(calculate_iou(box, entry['box']) > 0.5 for entry in self.recent_helmet_violations):
                continue
            confidence = det['confidence']
            snapshot_path = self._save_snapshot(
                frame, 'no_helmet', color='Red', location=self.camera_id or 'Upload',
                alarm_type='helmet_violation', crop_box=box,
            )
            try:
                HelmetViolation.objects.create(
                    camera_id=self.camera_id, confidence=confidence, snapshot_path=snapshot_path,
                )
            except Exception:
                logger.exception("Could not save helmet violation")
                continue
            if not still:
                self.recent_helmet_violations.append({'box': box, 'timestamp': current_time})

    def _save_plate_detections(self, detections, frame):
        current_time = time.time()
        for det in detections:
            plate_no = det.get('plate')
            if not plate_no:
                continue
            plate_key = plate_no.replace(" ", "").upper()
            car_color = det['color']
            confidence = det['confidence']
            alarm_type = det.get('alarm_type')
            is_new_alarm = det.get('is_new_alarm', False)
            box = det['box']
            vehicle_box = det.get('vehicle_box')
            has_vehicle_box = self._is_snapshot_vehicle_box(vehicle_box, box, frame.shape)

            # 同车牌位置去重（与上次保存的蓝框 IoU≥0.85 即认为重复，不看时间）
            try:
                prev = self.last_saved_vehicle.get(plate_key)
                save_box_for_iou = vehicle_box if has_vehicle_box else box
                if prev and calculate_iou(prev.get('box', []), save_box_for_iou) >= 0.85 and (not is_new_alarm):
                    continue
            except Exception:
                pass
            
            # 防抖动逻辑：同车牌最小间隔
            last_rec_time = self.last_seen_plates.get(plate_key, 0)
            time_since_last = current_time - last_rec_time
            should_save = (time_since_last > self.save_min_interval_per_plate) 
            
            if alarm_type and is_new_alarm:
                 should_save = True
            
            # 全局令牌桶（新告警绕过，但仍记录 last_seen 以避免连发）
            if should_save and not is_new_alarm:
                if not self._acquire_bucket_token():
                    should_save = False
            
            # --- Block B: General Recognition Logging ---
            if should_save:
                try:
                    snapshot_path = ""
                    if is_new_alarm or time_since_last > 60.0 or last_rec_time == 0:
                        snapshot_path = self._save_snapshot(
                            frame, plate_no, color=car_color, location=self.camera_id or 'Upload',
                            alarm_type=alarm_type, crop_box=vehicle_box if has_vehicle_box else box,
                        )

                    car_color_conf = det.get('color_conf', 0) / 100.0
                    
                    # 格式化坐标（优先保存整车框坐标）
                    save_coords = vehicle_box if has_vehicle_box else box
                    coords_str = ",".join(map(str, save_coords)) if len(save_coords) == 4 else ""
                    
                    rec_event = RecognitionEvent.objects.create(
                        camera_id=self.camera_id,
                        plate_number=plate_no,
                        car_color=car_color,
                        car_color_confidence=car_color_conf,
                        plate_color=det.get('plate_color'),
                        confidence=confidence,
                        static_duration=det.get('static_duration', 0.0),
                        coordinates=coords_str, # 新增坐标字段
                        snapshot_path=snapshot_path
                    )
                    self.last_seen_plates[plate_key] = current_time
                    try:
                        save_box_for_iou = vehicle_box if has_vehicle_box else box
                        self.last_saved_vehicle[plate_key] = {'box': save_box_for_iou, 'time': current_time}
                    except Exception:
                        pass
                    
                    if is_new_alarm:
                        self._check_alarm(rec_event, rule_plate=det.get('rule_plate'))
                        
                        if random.random() < 0.1:
                            count = AlarmEvent.objects.count()
                            limit = 1000
                            if count > limit:
                                delete_count = count - limit
                                ids = list(AlarmEvent.objects.order_by('created_at').values_list('id', flat=True)[:delete_count])
                                if ids:
                                    AlarmEvent.objects.filter(id__in=ids).delete()
                                    print(f"Auto-cleaned {len(ids)} old alarm records")
                    
                except Exception as e:
                    print(f"Error saving event: {e}")
            
            # 清理过期的缓存防止内存泄漏
            # (简单实现：每100次清理一次)
            if len(self.last_seen_plates) > 1000:
                self.last_seen_plates.clear()
                # 顺便刷新一下告警规则
                self._load_alarm_rules()

    @staticmethod
    def _is_snapshot_vehicle_box(vehicle_box, plate_box, shape):
        if not vehicle_box or vehicle_box[0] is None:
            return False
        h, w = shape[:2]
        x1, y1, x2, y2 = vehicle_box
        px1, py1, px2, py2 = plate_box
        vw, vh = x2 - x1, y2 - y1
        pw, ph = px2 - px1, py2 - py1
        return (
            vw * vh >= w * h * 0.02
            and pw * ph <= vw * vh * 0.25
            and vw >= pw * 2.2 and vh >= ph * 1.4
            and 0.5 * vh <= vw <= 3.5 * vh
            and min(px1 - x1, x2 - px2) >= max(int(0.08 * vw), 8)
            and min(py1 - y1, y2 - py2) >= max(int(0.08 * vh), 8)
            and min(x1, w - x2) > max(int(0.02 * w), 4)
            and min(y1, h - y2) > max(int(0.02 * h), 4)
        )

    def _acquire_bucket_token(self):
        now = time.time()
        # refill tokens
        rate_per_sec = self.global_rate_per_min / 60.0
        add_tokens = (now - self._bucket_last_refill) * rate_per_sec
        if add_tokens > 0:
            self._bucket_tokens = min(self._bucket_capacity, self._bucket_tokens + add_tokens)
            self._bucket_last_refill = now
        if self._bucket_tokens >= 1.0:
            self._bucket_tokens -= 1.0
            return True
        return False

    def _check_alarm(self, rec_event, rule_plate=None):
        # Normalize recognition result
        normalized_rec_plate = rule_plate if rule_plate else rec_event.plate_number.replace(" ", "").upper()
        
        # 1. Check Suppression (屏蔽检测)
        # Direct DB query is safer for immediate effect
        # Or use cache if performance is concern. Let's use direct query for now as alarm rate is low.
        now = timezone.now()
        if AlarmSuppression.objects.filter(plate=normalized_rec_plate, end_time__gt=now).exists():
            # print(f"Alarm suppressed for {normalized_rec_plate}")
            return

        # 3. Check Important Plate Rule
        if normalized_rec_plate in self.alarm_plates:
            rule = self.alarm_plates[normalized_rec_plate]
            # Avoid duplicate alarms for same event (though VideoProcessor debounce handles event creation frequency)
            AlarmEvent.objects.create(
                rule=rule,
                recognition_event=rec_event,
                message=f"发现重点车牌: {rec_event.plate_number}",
                status='new'
            )
            return # 优先处理重点车牌
            
        # 4. Check Specific Static Timeout Rule (专属规则 -> 弹窗)
        if normalized_rec_plate in self.specific_static_rules:
            threshold, rule = self.specific_static_rules[normalized_rec_plate]
            if rec_event.static_duration > threshold:
                AlarmEvent.objects.create(
                    rule=rule,
                    recognition_event=rec_event,
                    message=f"车辆静止超时: {rec_event.plate_number} ({rec_event.static_duration}s)",
                    status='new'
                )
                return # 触发专属规则后返回
        
        # 5. Global Static Rule (全局规则 -> 不弹窗)
        # 即使满足全局规则，我们也不创建 AlarmEvent，这样前端就不会弹窗。
        # 但前端 Sidebar 依然会根据 RecognitionEvent 的 alarm_type='static' 显示黄色记录。
        # 所以这里不需要做任何事。
        pass

    def _is_valid_plate(self, plate):
        if not plate:
            return False
        provinces = "京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新学警港澳使领"
        if plate[0] not in provinces:
            return False
        p7 = re.compile(rf'^[{provinces}][A-HJ-NP-Z][A-HJ-NP-Z0-9]{{5}}$')
        p8 = re.compile(rf'^[{provinces}][A-HJ-NP-Z][A-HJ-NP-Z0-9]{{6}}$')
        return bool(p7.match(plate)) or bool(p8.match(plate))

    def _update_static_status(self, plate_no, center, box, current_time):
        track = self.vehicle_tracks.get(plate_no)
        
        # 0. 轨迹迁移 (Spatial Track Migration)
        # 如果当前车牌没有对应的轨迹，尝试通过 IoU 找回“丢失”的轨迹 (OCR 抖动)
        if not track:
            best_match_plate = None
            best_iou = 0.0
            
            # 遍历所有现有轨迹
            for p, t in list(self.vehicle_tracks.items()):
                # 只考虑最近更新过的轨迹 (例如 1秒内)
                # 且排除掉当前帧已经匹配过的轨迹 (通过时间戳判断? 这里的 current_time 是帧时间)
                # 简单判断：如果 last_update_time 明显早于 current_time (即上一帧或更早)
                if current_time - t['last_update_time'] < 1.0:
                    last_box = t.get('last_box')
                    if last_box:
                        iou = calculate_iou(last_box, box)
                        if iou > 0.6 and iou > best_iou: # 高 IoU 阈值确保是同一辆车
                            best_iou = iou
                            best_match_plate = p
            
            if best_match_plate:
                # 找到匹配，进行迁移
                # print(f"Migrating track: {best_match_plate} -> {plate_no} (IoU: {best_iou:.2f})")
                track = self.vehicle_tracks.pop(best_match_plate)
                self.vehicle_tracks[plate_no] = track
        
        static_duration = 0.0
        is_alarmed = False
        
        if track:
            is_static = False
            
            # 1. 计算移动距离和速度
            last_center = track['last_center']
            dist = ((center[0] - last_center[0])**2 + (center[1] - last_center[1])**2)**0.5
            delta_time = current_time - track['last_update_time']
            speed = 0.0
            if delta_time > 0.001:
                speed = dist / delta_time
            
            # 2. 计算 IoU
            last_box = track.get('last_box')
            iou = 0.0
            if last_box:
                iou = calculate_iou(last_box, box)
            
            # 3. 综合判定：只要满足 (速度很小 OR IoU 很大)，就认为是静止
            is_basically_static = (speed < self.static_speed_threshold or iou > self.static_iou_threshold)
            
            # 4. 告警状态保持 (Sticky Alarm) & 退出防抖 (Exit Debounce)
            was_alarmed = track.get('is_alarmed', False)
            moving_frames = track.get('moving_frames', 0)
            
            # 判断是否满足“移动/退出”条件 (宽松阈值：速度>30 或 IoU<0.5)
            # 只有显著移动才算退出
            is_moving_candidate = (speed > self.static_speed_threshold * 3.0 or iou < self.static_iou_threshold * 0.6)
            
            if is_moving_candidate:
                moving_frames += 1
            else:
                moving_frames = 0
            
            track['moving_frames'] = moving_frames
            
            if was_alarmed:
                # 如果之前已告警，要求连续 3 帧满足移动条件才真正退出
                if moving_frames > 3:
                    is_alarmed = False # 确认退出告警状态
                    track['alarm_sent'] = False # 重置发送标志
                    track['popup_sent'] = False # 重置弹窗标志 (关键！)
                    is_static = False
                else:
                    # 未达到退出帧数，强制保持静止状态 (忽略单帧抖动)
                    is_alarmed = True 
                    is_static = True 
            else:
                # 如果之前未告警，使用基本判定
                # 但如果 moving_frames > 0，说明有移动倾向，也视为非静止?
                # 不，进入静止应该严格。
                if is_basically_static:
                    is_static = True
                else:
                    is_static = False
            
            if is_static:
                # 移动很小，认为静止，更新时间
                if current_time < track['last_update_time']:
                     track['static_start_time'] = current_time
                     static_duration = 0.0
                else:
                    static_duration = current_time - track['static_start_time']
                
                track['last_center'] = center
                track['last_box'] = box
                track['last_update_time'] = current_time
                track['is_alarmed'] = is_alarmed 
            else:
                # 移动了，重置静止开始时间
                track['static_start_time'] = current_time
                track['last_center'] = center
                track['last_box'] = box
                track['last_update_time'] = current_time
                track['is_alarmed'] = False 
                track['alarm_sent'] = False # 重置发送标志
                track['popup_sent'] = False # 重置弹窗标志
                static_duration = 0.0
        else:
            # 新出现的车
            self.vehicle_tracks[plate_no] = {
                'last_center': center,
                'last_box': box,
                'static_start_time': current_time,
                'last_update_time': current_time,
                'is_alarmed': False,
                'alarm_sent': False, # 初始化发送标志
                'popup_sent': False  # 初始化弹窗标志
            }
            static_duration = 0.0
            
        # 清理过期轨迹 (优化版)
        # 避免直接 clear() 导致所有车辆状态丢失
        # 只有当数量过多时才触发清理，且优先清理长时间未更新的
        if len(self.vehicle_tracks) > 100:
            # 1. 首先清理超过 60 秒未更新的
            keys_to_remove = []
            for p, t in self.vehicle_tracks.items():
                if current_time - t['last_update_time'] > 60.0:
                    keys_to_remove.append(p)
            
            for k in keys_to_remove:
                del self.vehicle_tracks[k]
                
            # 2. 如果还是很拥挤 (> 200)，强制清理最旧的，保留最新的 100 个
            if len(self.vehicle_tracks) > 200:
                sorted_tracks = sorted(self.vehicle_tracks.items(), key=lambda item: item[1]['last_update_time'])
                # 删除最旧的 N 个
                num_to_delete = len(self.vehicle_tracks) - 100
                for i in range(num_to_delete):
                    del self.vehicle_tracks[sorted_tracks[i][0]]
                
        return static_duration

    def _big_side(self, line, point):
        """
        Determine which side of the line a point is on.
        line: [x1, y1, x2, y2]
        point: [x, y]
        Returns: True if on 'big' side, False if on 'small' side
        """
        x1, y1, x2, y2 = line[:4]
        x, y = point
        # Cross product (p - a) x (b - a)
        # (x - x1)(y2 - y1) - (y - y1)(x2 - x1)
        val = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        return val > 0

    @staticmethod
    def _increment_flow_stats(stats, class_id):
        if class_id == 0:
            stats['person'] += 1
        else:
            stats['vehicle'] += 1
            name = FLOW_VEHICLE_TYPES[class_id]
            stats['types'][name] = stats['types'].get(name, 0) + 1

    def _flow_objects(self, objects, shape):
        h, w = shape[:2]
        for obj in objects:
            class_id = obj['class_id']
            if class_id in FLOW_VEHICLE_TYPES:
                yield obj
            elif class_id == 0:
                x1, y1, x2, y2 = obj['box']
                width, height = x2 - x1, y2 - y1
                if (
                    obj['confidence'] >= self.person_conf_thres
                    and height >= h * self.person_min_h_ratio
                    and width * height >= h * w * self.person_min_area_ratio
                    and height >= width * self.person_min_aspect_ratio
                ):
                    yield obj

    def _draw_flow_counts(self, canvas):
        for index, (line, counts) in enumerate(zip(self.count_lines, self.line_counts), 1):
            x1, y1, x2, y2, color, thickness = line
            cv2.line(canvas, (x1, y1), (x2, y2), color, thickness)
            label = f"L{index} Up:{counts['up']} Down:{counts['down']}"
            cv2.putText(canvas, label, (10, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(
            canvas, f"Total: {len(self.processed_ids)}", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2,
        )

    def _record_flow_track(self, track_id, class_id, box):
        history = self.track_class_history.setdefault(track_id, [])
        history.append(class_id)
        del history[:-30]
        stable_class = max(set(history), key=history.count)
        stable_ratio = history.count(stable_class) / len(history)
        minimum_frames, minimum_ratio = (self.person_count_min_frames, 0.7) if stable_class == 0 else (6, 0.6)

        if track_id not in self.processed_ids and len(history) >= minimum_frames and stable_ratio >= minimum_ratio:
            self.processed_ids.add(track_id)
            self._increment_flow_stats(self.current_flow_stats, stable_class)
            self._increment_flow_stats(self.session_flow_stats, stable_class)

        x1, y1, x2, y2 = box
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        sides = self.track_side_status.setdefault(track_id, {})
        for index, line in enumerate(self.count_lines):
            side = self._big_side(line, center)
            if index in sides and sides[index] != side:
                self.line_counts[index]['up' if side else 'down'] += 1
            sides[index] = side
        return stable_class

    def _track_flow_objects(self, frame, objects):
        h, w = frame.shape[:2]
        if not self.count_lines or self.count_lines[0][2] != w or self.count_lines[0][1] != h // 2:
            self.count_lines = [
                [0, h // 2, w, h // 2, (0, 0, 255), 2],
                [0, int(h * 0.8), w, int(h * 0.8), (255, 0, 0), 2],
            ]
            self.line_counts = [{'up': 0, 'down': 0} for _ in self.count_lines]
            self.track_side_status.clear()

        boxes = []
        for obj in objects:
            x1, y1, x2, y2 = obj['box']
            boxes.append([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
        tracks = self.deepsort.update(
            torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            torch.tensor([obj['confidence'] for obj in objects], dtype=torch.float32),
            frame,
        )
        matched = {}
        remaining = set(range(len(objects)))
        for x1, y1, x2, y2, track_id in tracks:
            box = [int(x1), int(y1), int(x2), int(y2)]
            index = max(remaining, key=lambda i: calculate_iou(box, objects[i]['box']), default=None)
            if index is None or calculate_iou(box, objects[index]['box']) <= 0.5:
                continue
            remaining.remove(index)
            track_id = int(track_id)
            stable_class = self._record_flow_track(track_id, objects[index]['class_id'], box)
            matched[index] = (box, track_id, stable_class)
        return matched

    def _detect_flow(self, frame, canvas, objects, timestamp, still):
        flow_objects = list(self._flow_objects(objects, frame.shape))
        tracked = {}
        if not still and self.flow_ready:
            tracked = self._track_flow_objects(frame, flow_objects)
            if canvas is not None:
                self._draw_flow_counts(canvas)

        detections = []
        for index, obj in enumerate(flow_objects):
            box, track_id, class_id = tracked.get(index, (obj['box'], None, obj['class_id']))
            class_name = self._get_class_name(class_id)
            label = f"ID:{track_id} {class_name}" if track_id is not None else class_name
            confidence = obj['confidence'] if class_id == obj['class_id'] else None
            color = (0, 255, 255) if class_id == 0 else (255, 255, 0)
            detections.append({
                'kind': 'flow', 'label': label, 'confidence': confidence,
                'box': box, 'plate': class_name, 'score': confidence,
                'track_id': track_id, 'class_id': class_id, 'timestamp': timestamp,
                'color': 'Yellow' if class_id == 0 else 'Cyan',
            })
            if canvas is not None:
                x1, y1, x2, y2 = box
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
                cv2.putText(canvas, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return detections

    @staticmethod
    def _get_class_name(class_id):
        return 'Person' if class_id == 0 else FLOW_VEHICLE_TYPES[class_id].capitalize()

    def _save_snapshot(self, frame, plate_no, color="Unknown", location="Unknown", alarm_type="normal", crop_box=None, expand_to_car=False):
        """保存抓拍图片"""
        try:
            # 确保目录存在
            today = timezone.now().strftime('%Y%m%d')
            save_dir = os.path.join(settings.MEDIA_ROOT, 'snapshots', today)
            os.makedirs(save_dir, exist_ok=True)
            
            # 处理图像裁剪
            img_to_save = frame
            if crop_box and len(crop_box) == 4:
                try:
                    x1, y1, x2, y2 = map(int, crop_box)
                    h, w = frame.shape[:2]
                    # 如果传入的是车辆框，直接以极小安全边距裁剪；否则（如车牌框）做小比例扩展
                    if expand_to_car:
                        # 兼容旧调用：将车牌框扩展为车辆框（保留原逻辑）
                        bw = x2 - x1
                        bh = y2 - y1
                        pad_w = int(bw * 1.5)
                        x1 = max(0, x1 - pad_w)
                        y1 = max(0, y1 - int(bh * 3.0))
                        x2 = min(w, x2 + pad_w)
                        y2 = min(h, y2 + int(bh * 1.2))
                    else:
                        # 认为 crop_box 已是车辆框：仅加极小安全边距，避免切掉边缘
                        margin = 2
                        x1 = max(0, x1 - margin)
                        y1 = max(0, y1 - margin)
                        x2 = min(w, x2 + margin)
                        y2 = min(h, y2 + margin)
                    
                    if x2 > x1 and y2 > y1:
                        img_to_save = frame[y1:y2, x1:x2]
                except Exception as e:
                    print(f"Crop failed, saving full frame: {e}")
            
            # 生成文件名: 时间_车牌_颜色_位置_告警类型.jpg
            # 1. 清理非法字符
            def clean_str(s):
                # 仅保留中英文数字和下划线，移除空格和其他符号
                return re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', '', str(s))
                
            clean_plate = clean_str(plate_no)
            clean_color = clean_str(color)
            clean_loc = clean_str(location)
            
            # 告警类型映射
            alarm_map = {
                'plate': '重点车牌',
                'static': '静止超时',
                'helmet_violation': '未戴头盔',
                'normal': '正常记录',
                None: '正常记录'
            }
            clean_alarm = alarm_map.get(alarm_type, '正常记录')
            
            timestamp_str = timezone.now().strftime('%Y%m%d%H%M%S')
            
            # 加入短标识，避免同一秒内的不同记录覆盖抓拍。
            filename = f"{timestamp_str}_{clean_plate}_{clean_color}_{clean_loc}_{clean_alarm}_{uuid.uuid4().hex[:8]}.jpg"
            file_path = os.path.join(save_dir, filename)
            
            # 保存图片 (OpenCV BGR format)
            # 使用 cv2.imencode + tofile 以支持中文路径
            is_success, buffer = cv2.imencode(".jpg", img_to_save, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if is_success:
                buffer.tofile(file_path)
            else:
                print(f"Failed to encode snapshot for {plate_no}")
                return ""
            
            # 返回相对路径 (强制使用正斜杠，兼容 Windows)
            rel_path = os.path.join('snapshots', today, filename)
            return rel_path.replace('\\', '/')
        except Exception as e:
            print(f"Snapshot save failed: {e}")
            return ""

    def detect_unified(self, frame, timestamp=0.0, still=False):
        """统一分析一帧，返回绘制后的图像和结构化检测结果。"""
        return self._run_unified(frame, timestamp, still=still, draw=self.show_overlay)

    @torch.no_grad()
    def _run_unified(self, frame, timestamp, *, still, draw, frame_origin=(0, 0), snapshot_frame=None):
        if frame is None or not frame.size:
            return frame, []
        with self._inference_lock:
            if self.stopped:
                return frame, []
            if self.helmet_detector is None and self.helmet_init_error is None:
                try:
                    self._init_helmet_detector()
                except Exception as exc:
                    self.helmet_init_error = str(exc)
                    logger.exception("Could not initialize helmet detection")
            canvas = frame.copy() if draw else None
            detections = []
            objects = []

            if self.flow_model is not None:
                try:
                    # 通用目标只推理一次，同时服务骑行关联、车辆框和流量统计。
                    with self.model_loader.inference_lock:
                        objects = detect_coco_objects(
                            self.flow_model, self.device, frame,
                            self.helmet_detector.img_size if self.helmet_ready else 640,
                            self.conf_thres, self.iou_thres, [0, 1, 2, 3, 5, 7],
                        )
                except Exception:
                    logger.exception("Shared object detection failed")

            try:
                detections.extend(self._detect_flow(frame, canvas, objects, timestamp, still))
            except Exception:
                logger.exception("Traffic flow detection failed")

            if self.helmet_ready and objects:
                try:
                    with self.model_loader.inference_lock:
                        canvas, helmets = self._detect_helmets(frame, canvas, objects, timestamp)
                    detections.extend(helmets)
                except Exception:
                    logger.exception("Helmet detection failed")

            try:
                with self.model_loader.inference_lock:
                    canvas, plates = self._detect_plates(frame, canvas, timestamp, objects, still)
                detections.extend(plates)
            except Exception:
                logger.exception("Plate detection failed")

            self._save_detections(
                self._offset_detections(detections, frame_origin),
                frame if snapshot_frame is None else snapshot_frame, still=still,
            )
            return canvas if draw else frame, detections

    def _detect_plates(self, img0, orgimg, timestamp, objects, still):
        h, w = img0.shape[:2]
        img_size = 640
        vehicle_candidates = []
        if getattr(settings, 'LPR_USE_VEHICLE_DETECT', True):
            vehicle_candidates = [
                obj['box'] for obj in objects
                if obj['class_id'] in FLOW_VEHICLE_TYPES and obj['confidence'] >= 0.35
            ]

        # 预处理
        img = letterbox(img0, new_shape=img_size)[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, to 3x416x416
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img).to(self.device)
        img = img.float()
        img /= 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

            
        # 推理
        pred = self.detect_model(img)[0]
        pred = non_max_suppression_face(pred, self.conf_thres, self.iou_thres)
        
        detections = []
        parking_role = None
        parking_lot_id = None
        parking_boxes = None
        if self.camera_id and not still:
            try:
                role, lot_id = self._get_parking_role_and_lot()
                if role in ['entry', 'exit'] and lot_id:
                    parking_role = role
                    parking_lot_id = lot_id
                    parking_boxes = []
            except Exception:
                parking_role = None
                parking_lot_id = None
                parking_boxes = None
        
        for i, det in enumerate(pred):
            if len(det):
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img0.shape).round()
                for j in range(det.size()[0]):
                    try:
                        xyxy = det[j, :4].view(-1).tolist()
                        conf = float(det[j, 4].cpu().numpy()) # 置信度
                        plate_conf = int(conf * 100) # 车牌置信度百分比
                        
                        x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
                        
                        # 计算中心点
                        center_x = (x1 + x2) / 2
                        center_y = (y1 + y2) / 2
                        
                        # 边界检查
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)
                        
                        if x2 <= x1 or y2 <= y1:
                            continue

                        if parking_boxes is not None:
                            bw = x2 - x1
                            bh = y2 - y1
                            if bw > 0 and bh > 0:
                                vx1 = max(0, x1 - int(bw * 1.5))
                                vy1 = max(0, y1 - int(bh * 3.0))
                                vx2 = min(w, x2 + int(bw * 1.5))
                                vy2 = min(h, y2 + int(bh * 1.2))
                                if vx2 > vx1 and vy2 > vy1:
                                    parking_boxes.append([vx1, vy1, vx2, vy2])
                        
                        # 裁剪车牌区域
                        roi_img = img0[y1:y2, x1:x2]
                        
                        if roi_img.size == 0:
                            continue

                        # 车牌识别逻辑
                        try:
                            plate_no = get_plate_result(roi_img, self.device, self.plate_rec_model, is_color=True)
                        except Exception:
                            plate_no = "Unknown"
                        
                        if not self._is_valid_plate(plate_no):
                            continue
                        
                        try:
                            plate_color = plate_color_rec(roi_img, self.color_model, self.device)
                        except Exception:
                            plate_color = "Unknown"
                        
                        # 计算静止时长
                        static_duration = 0.0
                        if not still:
                            static_duration = self._update_static_status(
                                plate_no, (center_x, center_y), [x1, y1, x2, y2], timestamp,
                            )

                        # 车辆框：优先采用车辆检测结果，否则回退到扩展法
                        vx1, vy1, vx2, vy2 = None, None, None, None
                        if vehicle_candidates:
                            cx = int((x1 + x2) / 2)
                            cy = int((y1 + y2) / 2)
                            best_area = -1.0
                            best_box = None
                            ux1, uy1, ux2, uy2 = w, h, 0, 0
                            found = False
                            for vb in vehicle_candidates:
                                if cx >= vb[0] and cx <= vb[2] and cy >= vb[1] and cy <= vb[3]:
                                    found = True
                                    area = (vb[2] - vb[0]) * (vb[3] - vb[1])
                                    if area > best_area:
                                        best_area = area
                                        best_box = vb
                                    if vb[0] < ux1: ux1 = vb[0]
                                    if vb[1] < uy1: uy1 = vb[1]
                                    if vb[2] > ux2: ux2 = vb[2]
                                    if vb[3] > uy2: uy2 = vb[3]
                            if found:
                                union_area = max(0, ux2 - ux1) * max(0, uy2 - uy1)
                                if union_area >= best_area * 1.2:
                                    vx1, vy1, vx2, vy2 = ux1, uy1, ux2, uy2
                                else:
                                    vx1, vy1, vx2, vy2 = best_box
                            # 质量门槛
                            if vx1 is not None:
                                pw = max(1, x2 - x1)
                                ph = max(1, y2 - y1)
                                vw = max(1, vx2 - vx1)
                                vh = max(1, vy2 - vy1)
                                frame_area = max(1, w * h)
                                vehicle_area = vw * vh
                                plate_area = pw * ph
                                if (vehicle_area / frame_area) < 0.015:
                                    vx1, vy1, vx2, vy2 = None, None, None, None
                                elif (plate_area / vehicle_area) > 0.25:
                                    vx1, vy1, vx2, vy2 = None, None, None, None
                                elif vw < pw * 2.2 or vh < ph * 1.4:
                                    vx1, vy1, vx2, vy2 = None, None, None, None
                                else:
                                    ar = vw / float(vh)
                                    if ar < 0.5 or ar > 3.5:
                                        vx1, vy1, vx2, vy2 = None, None, None, None
                        
                        # 已移除回退策略：严格按照检测结果，无检测则无框
                        # if vx1 is None:
                        #     # 回退：比例扩展（保底策略，尽量覆盖整车）
                        #     bw = x2 - x1
                        #     bh = y2 - y1
                        #     vx1 = max(0, x1 - int(bw * 2.0))
                        #     vy1 = max(0, y1 - int(bh * 5.0))
                        #     vx2 = min(w, x2 + int(bw * 2.0))
                        #     vy2 = min(h, y2 + int(bh * 2.5))

                        # 车辆颜色识别 (使用车辆框裁剪)
                        try:
                            if vx1 is not None:
                                car_roi = img0[vy1:vy2, vx1:vx2]
                                if car_roi.size > 0:
                                    car_color, car_color_conf = get_color_and_score(self.car_color_model, car_roi, self.device)
                                    car_color_conf = int(car_color_conf * 100)
                                else:
                                    car_color = "Unknown"
                                    car_color_conf = 0
                            else:
                                car_color = "Unknown"
                                car_color_conf = 0
                        except Exception:
                            car_color = "Unknown"
                            car_color_conf = 0

                        # 检查是否是重点车牌，如果是则标红
                        # 检查是否是静止超时，如果是则标黄
                        color = (0, 255, 0)
                        warning_text = None
                        alarm_type = None # 新增：记录告警类型
                        
                        # 1. 检查重点车牌 (Red)
                        normalized_plate = plate_no.replace(" ", "").upper()
                        is_new_alarm = False
                        
                        # 先尝试从 confirmed_alarm_tracks 中寻找匹配 (IoU > 0.5)
                        # 优先使用“已确认”的身份，防止 OCR 抖动导致颜色闪烁
                        matched_alarm_track = None
                        
                        # 检查当前 OCR 结果是否在重点名单中
                        is_ocr_hit = not still and normalized_plate in self.alarm_plates
                        
                        if is_ocr_hit:
                             # 如果 OCR 直接命中，更新或创建 confirmed_alarm_tracks
                             existing_track = next((t for t in self.confirmed_alarm_tracks if t['plate'] == normalized_plate), None)
                             if existing_track:
                                 existing_track['box'] = [x1, y1, x2, y2]
                                 existing_track['timestamp'] = timestamp
                                 matched_alarm_track = existing_track
                             else:
                                 new_track = {
                                     'box': [x1, y1, x2, y2],
                                     'plate': normalized_plate,
                                     'timestamp': timestamp,
                                     'alarm_sent': False # 初始化为 False，稍后处理触发逻辑
                                 }
                                 self.confirmed_alarm_tracks.append(new_track)
                                 matched_alarm_track = new_track
                        elif not still:
                            # 如果 OCR 没命中，尝试空间匹配
                            for track in self.confirmed_alarm_tracks[:]:
                                # 清理过期轨迹 (10秒) - 增加持久化时间防止重复弹窗
                                if timestamp - track['timestamp'] > 10.0:
                                    self.confirmed_alarm_tracks.remove(track)
                                    continue
                                
                                iou = calculate_iou(track['box'], [x1, y1, x2, y2])
                                if iou > 0.5:
                                    # 匹配成功，继承身份
                                    track['box'] = [x1, y1, x2, y2]
                                    track['timestamp'] = timestamp
                                    matched_alarm_track = track
                                    break
                        
                        # 如果匹配到了重点车牌 (无论是 OCR 命中还是空间继承)
                        if matched_alarm_track:
                            color = (0, 0, 255) # Red
                            warning_text = "WARNING"
                            alarm_type = 'plate'
                            
                            # 触发逻辑：只有当 alarm_sent 为 False 时才触发
                            if not matched_alarm_track.get('alarm_sent'):
                                matched_alarm_track['alarm_sent'] = True
                                is_new_alarm = True
                        
                        
                        # 2. 检查静止超时 (Yellow) - 优先级低于重点车牌
                        # 如果已经是重点车牌，颜色保持红色，但如果静止超时了，是否需要触发静止告警？
                        # 用户说“别一下红一下黄”，说明如果不红，就黄。
                        # 如果已经是红了 (alarm_type='plate')，就不需要变黄。
                        
                        is_static_alarmed = False
                        track = None if still else self.vehicle_tracks.get(plate_no)
                        if track and track.get('is_alarmed'):
                            is_static_alarmed = True
                        
                        # 只有当不是重点车牌时，才考虑变黄
                        if alarm_type != 'plate':
                            if static_duration > 0 or is_static_alarmed:
                                should_popup = False
                                matched_rule = None
                                
                                # A. 检查特定车牌规则 (Specific)
                                if normalized_plate in self.specific_static_rules:
                                    threshold, rule = self.specific_static_rules[normalized_plate]
                                    # 严格时间检查，不依赖 is_static_alarmed，防止全局规则诱发
                                    if static_duration > threshold:
                                        should_popup = True # 特定规则触发弹窗
                                        matched_rule = rule
                                
                                # B. 检查全局规则 (Global)
                                elif not matched_rule: 
                                    for threshold, rule in self.static_rules:
                                        # 严格时间检查
                                        if static_duration > threshold:
                                            should_popup = False # 全局规则不弹窗
                                            matched_rule = rule
                                            break
                                
                                # 如果虽然没满足时间，但之前已经是 static 状态 (is_static_alarmed=True)，
                                # 且 track 存在，我们应该保持黄色框（但不弹窗，除非刚刚满足条件）。
                                # 这里的逻辑是为了决定是否进入“告警流程”。
                                # 如果 matched_rule 为空，但 is_static_alarmed 为 True，说明可能处于 OCR 抖动期，
                                # 或者处于“满足低级规则但不满足高级规则”的中间态？
                                # 不，如果满足低级规则，上面就会匹配到。
                                # 所以如果 matched_rule 为空 且 is_static_alarmed 为 True，说明当前 static_duration 
                                # 实际上小于所有阈值（可能因为重置了）。
                                # 在这种情况下，为了防闪烁，我们应该维持上一次的状态。
                                # 但上一次是什么规则？不知道。
                                # 简单起见，如果 is_static_alarmed，且没匹配到新规则，就维持黄色，但不触发新事件。
                                if not matched_rule and is_static_alarmed:
                                     # 维持黄色，但不触发事件
                                     color = (0, 255, 255) # Yellow
                                     alarm_type = 'static'
                                     # 仅更新 track 状态，不设 alarm_sent
                                     if track:
                                         track['is_alarmed'] = True
                                
                                elif matched_rule:
                                    color = (0, 255, 255) # Yellow
                                    warning_text = "STATIC"
                                    alarm_type = 'static'
                                    
                                    # 激活粘性告警状态
                                    if track:
                                        track['is_alarmed'] = True
                                        
                                        # 检查是否需要触发新告警 (Popup or Sidebar)
                                        if should_popup:
                                            # 如果需要弹窗，检查是否已弹过
                                            if not track.get('popup_sent'):
                                                track['popup_sent'] = True
                                                track['alarm_sent'] = True # 同时也标记为已发送
                                                is_new_alarm = True # 触发弹窗
                                        else:
                                            # 如果不需要弹窗，检查是否已记录过 (Sidebar)
                                            if not track.get('alarm_sent'):
                                                track['alarm_sent'] = True
                                                # is_new_alarm = False (不弹窗)
                        else:
                             # 如果是重点车牌，同时也静止了，我们可以选择更新 track 的状态，但不改变颜色
                             if track and (static_duration > 0):
                                 # 仅仅是为了保持逻辑一致性，不影响显示
                                 pass
                        
                        detections.append({
                            'kind': 'plate',
                            'label': plate_no,
                            'confidence': conf,
                            'plate': plate_no,
                            'color': car_color,
                            'plate_color': plate_color,
                            'box': [x1, y1, x2, y2],
                            'vehicle_box': [vx1, vy1, vx2, vy2],
                            'score': conf, 
                            'color_conf': car_color_conf, 
                            'static_duration': round(static_duration, 1), 
                            'timestamp': timestamp, 
                            'alarm_type': alarm_type, 
                            'is_new_alarm': is_new_alarm, # 标记是否为新触发的告警
                            'rule_plate': matched_alarm_track['plate'] if matched_alarm_track else None # 传递正确规则车牌
                        })

                        if orgimg is None:
                            continue
                        if warning_text:
                            cv2.putText(orgimg, warning_text, (x1, y1 - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
                            
                        # 绘制：以整车框为主，车牌框为辅
                        if vx1 is not None:
                            cv2.rectangle(orgimg, (vx1, vy1), (vx2, vy2), (255, 255, 0), 2)  # 整车框（蓝/青）
                        cv2.rectangle(orgimg, (x1, y1), (x2, y2), color, 2)  # 车牌小框（按状态着色）
                            
                        # 文本叠加（优先中文，Pillow 支持；否则英文）
                        lines_cn = [
                            f"车牌:{plate_no} ({plate_conf}%)",
                            f"颜色:{car_color} ({car_color_conf}%)",
                            f"静止:{static_duration:.1f}s",
                            f"时间:{timestamp:.1f}s"
                        ]
                        lines_en = [
                            f"Plate:{plate_no} {plate_conf}%",
                            f"Color:{car_color} {car_color_conf}%",
                            f"Static:{static_duration:.1f}s",
                            f"Time:{timestamp:.1f}s"
                        ]
                        orgimg = self._draw_text(orgimg, (x1, y1), lines_cn, lines_en, color)
                    except Exception as e:
                        print(f"Error processing detection {j}: {e}")
                        continue
                    
        if parking_boxes is not None and parking_role and parking_lot_id:
            try:
                line_y = self._get_parking_count_line_y(h)
                self._parking_update_from_boxes(parking_boxes, timestamp, parking_role, parking_lot_id, line_y)
            except Exception:
                pass
        return orgimg, detections

    def _choose_font(self, size):
        candidates = [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyh.ttf",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc",
        ]
        for p in candidates:
            if os.path.exists(p):
                try:
                    return ImageFont.truetype(p, size=size)
                except Exception:
                    continue
        return None

    def _draw_text(self, img_bgr, anchor, lines_cn, lines_en, color_bgr):
        x, y = anchor
        h, w = img_bgr.shape[:2]
        
        # 估算文本总高度 (行数 * 行间距)
        total_text_height = len(lines_cn) * self.overlay_line_spacing + 10
        
        # 智能避让：如果上方空间不足，画在下方
        draw_above = True
        if y - total_text_height < 0:
            draw_above = False
            # 如果是画在下方，y 应该是框的底部，但传入的 anchor 是 (x1, y1)
            # 所以这里我们需要假设调用方传入的是框的顶部。
            # 为了简单，如果画在下方，我们直接往下偏移一个固定距离，或者依赖调用方传入 box 高度
            # 这里我们简单处理：如果是下方，起始 y 设为 y + 30 (假设车牌框高度)
            # 更好的做法是 detect_and_draw 传入 box，但为了改动最小，我们估算
            y_start = y + 40 
        else:
            y_start = y - 10

        if _PIL_AVAILABLE:
            font = self._choose_font(int(20 * self.overlay_font_scale))
            if font:
                try:
                    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(img_rgb)
                    draw = ImageDraw.Draw(pil_img)
                    
                    for idx, txt in enumerate(lines_cn):
                        if draw_above:
                            # 向上堆叠
                            current_y = y - 5 - (len(lines_cn) - idx) * self.overlay_line_spacing
                        else:
                            # 向下绘制
                            current_y = y_start + idx * self.overlay_line_spacing
                            
                        # 绘制背景框 (PIL)
                        # 简单估算宽度: 汉字宽约 font.size，英文宽约 font.size/2
                        # 这里我们取 font.size 作为基准。
                        # PIL ImageFont 没有直接的 getsize (新版 deprecated)，用 getbbox 或者 length
                        # 为兼容性，我们简单画一个足够宽的矩形，或者直接利用 text 绘制两次（一次粗黑作为背景）
                        # 更好的背景框方案：
                        try:
                            left, top, right, bottom = font.getbbox(txt)
                            text_w = right - left
                            text_h = bottom - top
                        except AttributeError:
                            # 旧版 Pillow
                            text_w, text_h = font.getsize(txt)
                        
                        # 绘制半透明黑色背景
                        # PIL 直接画在 RGB 上不支持半透明（除非转 RGBA），所以我们画实心黑，或者不做半透明
                        # 为了清晰，画实心黑框
                        padding = 2
                        draw.rectangle(
                            (x - padding, current_y, x + text_w + padding, current_y + text_h + padding),
                            fill=(0, 0, 0)
                        )
                        
                        # 绘制描边以增强对比度
                        outline_color = (0,0,0)
                        text_color = (color_bgr[2], color_bgr[1], color_bgr[0])
                        
                        # 绘制半透明背景框，确保文字绝对可见
                        # 计算当前行文字的宽度（估算）
                        # 字体大小约 20px，每个中文字约 20px，英文字约 10px
                        # 简单起见，画一个固定宽度的背景
                        # 或者利用 draw.textbbox (需要较新 pillow)
                        # 这里简单画一个矩形
                        
                        # 简单的描边效果
                        for off in [(-1,-1), (-1,1), (1,-1), (1,1)]:
                            draw.text((x+off[0], current_y+off[1]), txt, font=font, fill=outline_color)
                        
                        draw.text((x, current_y), txt, font=font, fill=text_color)
                        
                    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                except Exception as e:
                    print(f"PIL draw error: {e}")
                    # Fallback to OpenCV
        
        # 回退英文 + OpenCV
        print("Fallback to OpenCV drawing")
        for idx, txt in enumerate(lines_en):
            if draw_above:
                current_y = y - 10 - (len(lines_en) - 1 - idx) * 25
            else:
                current_y = y_start + 25 + idx * 25
            
            # 绘制黑色背景框
            (text_w, text_h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, self.overlay_font_scale, 2)
            cv2.rectangle(img_bgr, (x, int(current_y) - text_h - 5), (x + text_w, int(current_y) + 5), (0,0,0), -1)
            
            cv2.putText(img_bgr, txt, (x, int(current_y)), cv2.FONT_HERSHEY_SIMPLEX, self.overlay_font_scale, color_bgr, 2)
        return img_bgr
