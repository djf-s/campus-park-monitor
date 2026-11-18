from datetime import datetime
import cv2
import torch
import numpy as np
from pathlib import Path
import sys
import os
import time
import re
import random
import threading
import queue
from django.utils import timezone
from django.db import transaction
from recognition.models import RecognitionEvent, MonitorCamera, AlarmRule, AlarmEvent, AlarmSuppression
from django.conf import settings
try:
    from PIL import Image, ImageDraw, ImageFont
    _PIL_AVAILABLE = True
except Exception:
    _PIL_AVAILABLE = False

# 将核心算法目录加入系统路径，以便导入模块
CORE_DIR = Path(__file__).resolve().parent
sys.path.append(str(CORE_DIR))

from .models.experimental import attempt_load
from .utils.general import check_img_size, non_max_suppression, non_max_suppression_face, scale_coords, scale_coords_landmarks
from .utils.datasets import letterbox
from .plate_recognition.plate_rec import get_plate_result, allFilePath, init_model, cv_imread
from .plate_recognition.double_plate_split_merge import get_split_merge
from .plate_recognition.color_rec import plate_color_rec, init_color_model
from .car_recognition.car_rec import init_car_rec_model, get_color_and_score
from .model_loader import ModelLoader
from .helmet_detector import HelmetDetector
from . import global_state

# DeepSort imports
from .deep_sort_pytorch.utils.parser import get_config
from .deep_sort_pytorch.deep_sort import DeepSort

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
        self.mode = 'lpr'           # 默认模式
        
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
        self.analysis_thread = threading.Thread(target=self._background_analysis_loop, daemon=True)
        self.analysis_thread.start()
        # -----------------------------------------------------

        self.source = source_address
        self.camera_id = camera_id
        print(f"DEBUG: VideoProcessor initialized. Source: {self.source}, Camera ID: {self.camera_id}")
        self.cap_backend = None
        
        # 使用单例加载模型
        loader = ModelLoader()
        models = loader.get_models()
        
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
        
        # Helmet Detector
        self.helmet_detector = None
        self.helmet_ready = False
        self.helmet_init_error = None
        self.helmet_empty_streak = 0
        self.recent_helmet_violations = [] # [{'box': [x1,y1,x2,y2], 'timestamp': t}, ...]
        
        # DeepSort Initialization
        # Load standard YOLOv5 for flow stats
        try:
            print("Initializing DeepSort...")
            self.flow_model = attempt_load(str(CORE_DIR / 'weights/yolov5s.pt'), map_location=self.device)
            print(f"Flow model loaded: {self.flow_model}")
            if hasattr(self.flow_model, 'names'):
                print(f"Model classes: {len(self.flow_model.names)} {self.flow_model.names}")
            else:
                print("Model has no 'names' attribute")
            
            cfg_path = str(CORE_DIR / 'deep_sort_pytorch/configs/deep_sort.yaml')
            if not os.path.exists(cfg_path):
                print(f"Error: DeepSort config not found at {cfg_path}")
                
            cfg = get_config()
            cfg.merge_from_file(cfg_path)
            
            # Check for checkpoint
            ckpt_path = cfg.DEEPSORT.REID_CKPT
            
            # Fix path resolution:
            # The config REID_CKPT is "deep_sort_pytorch/deep_sort/deep/checkpoint/ckpt.t7"
            # CORE_DIR is ".../recognition/core"
            # So we just need to join them.
            real_ckpt_path = str(CORE_DIR / ckpt_path)
            
            # If that doesn't exist, try removing the prefix if it was added redundantly in config
            if not os.path.exists(real_ckpt_path):
                 # Try alternative: maybe config is relative to deep_sort_pytorch folder?
                 alt_path = str(CORE_DIR / 'deep_sort_pytorch' / ckpt_path.replace('deep_sort_pytorch/', ''))
                 if os.path.exists(alt_path):
                     real_ckpt_path = alt_path
            
            if not os.path.exists(real_ckpt_path):
                 print(f"Error: Checkpoint NOT found at {real_ckpt_path}")
            else:
                 print(f"Checkpoint found at {real_ckpt_path}")
            
            self.deepsort = DeepSort(
                real_ckpt_path,
                max_dist=cfg.DEEPSORT.MAX_DIST,
                min_confidence=cfg.DEEPSORT.MIN_CONFIDENCE,
                nms_max_overlap=cfg.DEEPSORT.NMS_MAX_OVERLAP,
                max_iou_distance=cfg.DEEPSORT.MAX_IOU_DISTANCE,
                max_age=cfg.DEEPSORT.MAX_AGE,
                n_init=cfg.DEEPSORT.N_INIT,
                nn_budget=cfg.DEEPSORT.NN_BUDGET,
                use_cuda=(str(self.device) != 'cpu')
            )
            print("DeepSort initialized successfully")
            self.flow_ready = True
        except Exception as e:
            print(f"DeepSort init failed: {e}")
            import traceback
            self.flow_init_error = traceback.format_exc().strip()
            traceback.print_exc()
            self.flow_model = None
            self.deepsort = None
            self.flow_ready = False

        # Mode: 'lpr' or 'flow'
        # self.mode = 'lpr' (Moved to top)
        
        # Load mode from DB if camera_id is provided
        if self.camera_id:
            try:
                from recognition.models import MonitorCamera
                camera = MonitorCamera.objects.get(id=self.camera_id)
                if camera.mode:
                    self.mode = camera.mode
                    print(f"Loaded mode from DB for Camera {self.camera_id}: {self.mode}")
            except Exception as e:
                print(f"Failed to load mode from DB: {e}")

        # Initialize Helmet Detector if mode is 'helmet'
        # Or lazy load it when switching? Lazy load is better to save VRAM.
        if self.mode == 'helmet':
            self._init_helmet_detector()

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
        # self.last_detections = [] (Moved to top)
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
        self._load_alarm_rules()
        self.last_rule_check_time = time.time() # 记录上次检查规则的时间
        
        self.seek_request = None  # 存储 seek 目标（秒）
        self.stream_generation = 0 # 流生成器代数，用于版本控制
        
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

    def stop(self):
        """停止视频流处理"""
        self.stopped = True
        self._update_camera_status('offline')
        print(f"VideoProcessor stopped for {self.camera_id or self.source}")
        # Flush remaining flow stats
        if self.mode == 'flow':
            self.save_flow_stats()

    def save_flow_stats(self):
        """保存流量统计数据到数据库"""
        # 如果没有数据，不保存
        if self.current_flow_stats['person'] == 0 and self.current_flow_stats['vehicle'] == 0:
            return

        try:
            from recognition.models import TrafficFlowStat
            from django.conf import settings
            camera = None
            if self.camera_id:
                try:
                    camera = MonitorCamera.objects.get(id=self.camera_id)
                except Exception:
                    pass
            
            # 如果是 task (camera_id is None) 或者 camera 存在，都保存
            # 如果 camera_id 存在但找不到 camera，也保存为 null
            
            end_time = timezone.now()
            # 如果是 flush 调用，可能 last_flow_save_time 到现在不足 60s
            # start_time 应该是上次保存时间
            start_time = datetime.fromtimestamp(self.last_flow_save_time)
            if getattr(settings, 'USE_TZ', False):
                if timezone.is_naive(start_time):
                    start_time = timezone.make_aware(start_time)
                if timezone.is_naive(end_time):
                    end_time = timezone.make_aware(end_time)
            
            print(f"DEBUG: Saving TrafficFlowStat. Cam: {camera}, P: {self.current_flow_stats['person']}, V: {self.current_flow_stats['vehicle']}")
            
            TrafficFlowStat.objects.create(
                camera=camera,
                start_time=start_time,
                end_time=end_time,
                person_count=self.current_flow_stats['person'],
                vehicle_count=self.current_flow_stats['vehicle'],
                vehicle_types=self.current_flow_stats['types']
            )
            
            cam_name = camera.name if camera else "Uploaded Video"
            print(f"[{datetime.now()}] Saved flow stats for {cam_name}: Person={self.current_flow_stats['person']}, Vehicle={self.current_flow_stats['vehicle']}")

            # Reset stats
            self.processed_ids.clear()
            self.track_class_history.clear()
            self.current_flow_stats = {'person': 0, 'vehicle': 0, 'types': {}}
            self.last_flow_save_time = time.time()
        except Exception as e:
            try:
                self.last_flow_save_error = str(e)
            except Exception:
                pass
            logger.exception(f"Error saving flow stats: {e}")

    def _draw_detections(self, img, detections):
        """
        Helper to draw cached detections on the current frame.
        Used when skipping inference to maintain high FPS.
        """
        color_map = {
            'Green': (0, 255, 0),
            'Red': (0, 0, 255),
            'Yellow': (0, 255, 255),
            'Cyan': (255, 255, 0),
            'Blue': (255, 0, 0),
            'Unknown': (0, 255, 255)
        }
        
        # Prepare batched text drawing
        texts_to_draw = []
        
        for det in detections:
            try:
                x1, y1, x2, y2 = det.get('box', [0, 0, 0, 0])
                label = det.get('label', '')
                color_str = det.get('color', 'Green')
                color = color_map.get(color_str, (0, 255, 0))
                
                # Draw Box (OpenCV is fast)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                
                # Collect text for batch drawing
                texts_to_draw.append({
                    'pos': (x1, y1),
                    'text': label,
                    'color': color
                })
                    
            except Exception:
                continue
                
        # Batch Draw Text using PIL (Convert once, draw all, convert back)
        if texts_to_draw:
            try:
                # 1. BGR -> RGB
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(img_rgb)
                draw = ImageDraw.Draw(pil_img)
                
                # Font selection
                font_size = int(20 * 0.75) # default scale
                font = self._choose_font(font_size)
                
                if font:
                    for item in texts_to_draw:
                        x, y = item['pos']
                        txt = item['text']
                        # BGR to RGB color for PIL
                        text_color = (item['color'][2], item['color'][1], item['color'][0])
                        
                        # Simple background box logic
                        # (Simplified from _draw_text to save CPU)
                        try:
                            left, top, right, bottom = font.getbbox(txt)
                            text_w = right - left
                            text_h = bottom - top
                        except:
                            text_w, text_h = font.getsize(txt)
                            
                        # Draw background
                        draw.rectangle((x, y - text_h - 5, x + text_w + 4, y + 5), fill=(0,0,0))
                        # Draw text
                        draw.text((x + 2, y - text_h - 5), txt, font=font, fill=text_color)
                        
                    # 2. RGB -> BGR
                    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                else:
                    # Fallback to OpenCV loop
                    for item in texts_to_draw:
                        cv2.putText(img, item['text'], (item['pos'][0], item['pos'][1] - 5), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, item['color'], 2)
            except Exception as e:
                # Fallback on error
                print(f"Batch draw error: {e}")
                for item in texts_to_draw:
                    cv2.putText(img, item['text'], (item['pos'][0], item['pos'][1] - 5), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, item['color'], 2)

        return img

    def seek(self, seconds):
        """设置跳转目标，下一次 process_stream 循环时生效"""
        self.seek_request = float(seconds)
        # 跳转时清除轨迹缓存，避免误判静止
        self.vehicle_tracks.clear()
    
    def set_overlay(self, enabled):
        self.show_overlay = bool(enabled)
        
    def set_mode(self, mode):
        """Set processing mode: 'lpr' or 'flow'"""
        if mode in ['lpr', 'flow', 'helmet', 'parking']:
            self.mode = mode
            print(f"Switched to mode: {mode}")
            
            if mode == 'helmet' and not self.helmet_ready:
                self._init_helmet_detector()

    def _init_helmet_detector(self):
        try:
            print("Initializing Helmet Detector...")
            self.helmet_detector = HelmetDetector()
            if self.helmet_detector.initialized:
                self.helmet_ready = True
                print("Helmet Detector initialized successfully")
            else:
                self.helmet_init_error = self.helmet_detector.init_error
                print(f"Helmet Detector init failed: {self.helmet_init_error}")
        except Exception as e:
            self.helmet_init_error = str(e)
            print(f"Helmet Detector init exception: {e}")

    def update_params(self, brightness=0, contrast=0, saturation=0, sharpness=0, roi=None, target_fps=0, frame_skip=0, mode=None, run_mode=None):
        """实时更新图像处理参数"""
        self.brightness = int(brightness)
        self.contrast = int(contrast)
        self.saturation = int(saturation)
        self.sharpness = int(sharpness)
        self.roi = roi
        self.target_fps = int(target_fps)
        self.frame_skip = int(frame_skip)
        if mode:
            self.set_mode(mode)
        if run_mode:
            self.run_mode = run_mode
            print(f"Switched run mode to: {run_mode}")

    def _background_analysis_loop(self):
        """后台分析线程循环"""
        while True:
            try:
                # 阻塞获取，超时防止死锁
                try:
                    frame_info = self.analysis_queue.get(timeout=1.0)
                except queue.Empty:
                    if self.stopped:
                        break
                    continue
                
                if self.stopped:
                    break
                    
                frame = frame_info['frame']
                timestamp = frame_info['timestamp']
                
                # 执行完整的分析流程 (但通常我们不需要画图，或者画了也不用)
                # 为了保持状态一致性，我们复用 detect_and_draw，但需要注意副作用
                # detect_and_draw 会更新 internal state (tracks, alarms, etc.)
                # 我们传入一个副本，防止绘图干扰主线程 (虽然主线程可能已经把原图发出去了)
                # 但我们需要 detections 结果来更新 self.last_detections
                
                # 注意：detect_and_draw 内部可能会有耗时操作
                # 我们暂时临时关闭 overlay 以加速 (只获取检测结果)，除非需要调试图
                # 但 detect_and_draw 的逻辑是耦合的...
                
                # 优化：如果是 play_first 模式，detect_and_draw 内部的画图其实是浪费 CPU
                # 但为了不重写整个逻辑，我们先照旧调用
                
                # 根据模式分发
                detections = []
                if self.mode == 'flow':
                    if getattr(self, 'flow_ready', False) and self.flow_model and self.deepsort:
                        # detect_flow 返回 (img, detections)
                        _, detections = self.detect_flow(frame, timestamp)
                    else:
                        # 还没准备好，返回空
                        detections = []
                elif self.mode == 'helmet':
                    # detect_helmet 返回 (img, detections)
                    _, detections = self.detect_helmet(frame)
                else:
                    # LPR 模式 (默认)
                    _, detections = self.detect_and_draw(frame, timestamp)
                
                # 更新最新的检测结果供主线程使用
                self.latest_analysis_result = detections
                self.last_detections = detections # 同时更新这个，保持兼容性
                
                # 调用 _save_detections 保存检测结果，确保流量统计数据被保存
                self._save_detections(detections)
                
            except Exception as e:
                print(f"Background analysis error: {e}")
                time.sleep(0.1)

    def _draw_simple_overlay(self, img, detections):
        """轻量级绘制 (仅用于 Play First 模式)"""
        if not detections or not self.show_overlay:
            return img
            
        try:
            # 简单的 OpenCV 绘图，不使用 PIL 以追求极致速度
            for det in detections:
                box = det.get('box')
                # 兼容 flow 模式的 'bbox' 字段 (如果有)
                # 但 detect_flow 返回的 detections 格式是 standardized: 'box', 'label', 'color' 等
                # 我们先检查 'box'
                if not box:
                    continue
                    
                x1, y1, x2, y2 = map(int, box)
                
                # 根据告警类型决定颜色
                color = (0, 255, 0) # Green
                
                # 尝试解析颜色字符串
                det_color = det.get('color')
                if isinstance(det_color, str):
                    if det_color.lower() == 'red': color = (0, 0, 255)
                    elif det_color.lower() == 'yellow': color = (0, 255, 255)
                    elif det_color.lower() == 'blue': color = (255, 0, 0)
                    elif det_color.lower() == 'cyan': color = (255, 255, 0)
                
                if det.get('alarm_type') == 'plate':
                    color = (0, 0, 255) # Red
                elif det.get('alarm_type') == 'static':
                    color = (0, 255, 255) # Yellow
                elif det.get('alarm_type') == 'helmet_detection':
                    # Helmet colors are already handled by det['color'] string above or pre-set in detections
                    pass
                
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                
                # 简单标签
                label = det.get('plate') or det.get('label') or ''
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
        # 增加代数，标记新的流开始
        self.stream_generation += 1
        my_generation = self.stream_generation
        print(f"Stream generation {my_generation} started")

        try:
            source = int(self.source)
        except ValueError:
            source = self.source
        print(f"stream start: {source}")
            
        cap = self._open_capture(source)
        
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
        playback_base_wall = None
        playback_base_video = None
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
                    cap = self._open_capture(source)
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

                        if total_frames and pos_frames >= max(0, total_frames - 1):
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            playback_base_wall = None
                            playback_base_video = None
                            read_fail_streak = 0
                            time.sleep(0.01)
                            continue

                        read_fail_streak += 1
                        if read_fail_streak >= max_read_fail_streak:
                            try:
                                cap.release()
                            except Exception:
                                pass
                            cap = self._open_capture(source)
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
                        #     cap = self._open_capture(source)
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

                if self.mode == 'helmet' and not self.show_overlay:
                    if isinstance(source, str):
                        if playback_base_wall is None:
                            playback_base_wall = time.time()
                            playback_base_video = timestamp
                        else:
                            desired_wall = playback_base_wall + max(0.0, timestamp - (playback_base_video or 0.0))
                            now_wall = time.time()
                            if now_wall < desired_wall:
                                time.sleep(desired_wall - now_wall)

                    self.last_detections = []
                    ret, buffer = cv2.imencode('.jpg', processed_frame)
                    if ret:
                        frame_bytes = buffer.tobytes()
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                    continue
                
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

                # 进行检测 (传入预处理后的图像)
                # 注意：如果和 ROI 裁剪，检测出来的坐标是相对于裁剪图的，需要还原到原图
                
                # Inference Interval Control to prevent lag (Frame Skipping for Inference)
                # Default: 1 (Every frame)
                # Helmet Mode: 5 (Every 5th frame) - Further reduced from 3 to improve smoothness
                inference_interval = 5 if self.mode == 'helmet' else 1
                
                # Force inference on first frame or if interval matches
                should_run_inference = (frame_count % inference_interval == 0)
                
                draw_img = processed_frame_for_detect
                detections = []
                
                # --- NEW: Parallel Mode Logic ---
                if self.run_mode == 'play_first':
                    # 1. Push current frame to background analysis queue (Non-blocking, drop if full)
                    try:
                        self.analysis_queue.put_nowait({
                            'frame': processed_frame_for_detect.copy(),
                            'timestamp': timestamp
                        })
                    except queue.Full:
                        pass # Drop frame if analysis is slow
                    
                    # 2. Get latest results from background thread
                    detections = self.latest_analysis_result or []
                    self.last_detections = detections
                    
                    # 3. Fast Draw (OpenCV only)
                    draw_img = self._draw_simple_overlay(processed_frame_for_detect, detections)

                # --- Legacy: Serial Mode Logic ---
                elif should_run_inference:
                    if self.mode == 'flow':
                        if getattr(self, 'flow_ready', False) and self.flow_model and self.deepsort:
                            draw_img, detections = self.detect_flow(processed_frame_for_detect, timestamp)
                        else:
                            draw_img, detections = self._draw_flow_unavailable(processed_frame_for_detect)
                    elif self.mode == 'helmet':
                        draw_img, detections = self.detect_helmet(processed_frame_for_detect)
                    else:
                        draw_img, detections = self.detect_and_draw(processed_frame_for_detect, timestamp)
                    
                    # Update cache
                    self.last_detections = detections
                else:
                    # Skip inference, draw last detections
                    # Reuse processed_frame_for_detect as base
                    draw_img = self._draw_detections(processed_frame_for_detect.copy(), self.last_detections)
                    detections = self.last_detections

                # 如果有 ROI，需要把绘制好的 ROI 区域贴回原图 (或者直接显示裁剪后的图？)
                # 通常用户想看到全景+框，或者只看ROI。这里我们把结果贴回原图，或者直接返回处理后的图。
                # 为了直观，如果设置了 ROI，我们返回裁剪后的图作为最终流画面。
                # 如果只是亮度调整，直接返回调整后的图。
                processed_frame = draw_img
                
                # 如果做了 ROI 裁剪，坐标需要修正以便 API 返回正确的全图坐标吗？
                # 现在的 detect_and_draw 返回的 detections 里的 box 是基于传入图像的。
                # 如果我们直接返回裁剪图，那么 box 是对的。
                # 如果用户想在前端全图上画框，那需要加 offset。
                # 鉴于“实时画面取流”的需求，通常看的就是 ROI 区域，所以直接返回处理后的图是合理的。
                # 但为了逻辑严谨，我们把 detections 里的坐标加上 offset
                if roi_offset_x > 0 or roi_offset_y > 0:
                    for det in detections:
                        det['box'][0] += roi_offset_x
                        det['box'][1] += roi_offset_y
                        det['box'][2] += roi_offset_x
                        det['box'][3] += roi_offset_y
                        
                        # 重要：同时修正车辆框坐标，否则会导致抓拍位置错误 (Black Snapshot Issue)
                        vb = det.get('vehicle_box')
                        if vb and len(vb) == 4 and vb[0] is not None:
                             vb[0] += roi_offset_x
                             vb[1] += roi_offset_y
                             vb[2] += roi_offset_x
                             vb[3] += roi_offset_y

                self.last_detections = detections
                self._save_detections(detections)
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
                   
        if cap is not None:
            cap.release()
        
        self._update_camera_status('offline')
        
        # Flush flow stats on stream end
        if self.mode == 'flow':
            self.save_flow_stats()
            
        print("stream end")
    
    def detect_helmet(self, img0):
        """
        电动车头盔检测逻辑
        """
        detections = []
        
        # 检查模型是否就绪
        if not self.helmet_ready:
            # 绘制错误信息
            err_msg = self.helmet_init_error or "Initializing..."
            cv2.putText(img0, f"Helmet Model: {err_msg}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return img0, []
            
        try:
            results = self.helmet_detector.detect(img0) or []

            for res in results:
                x1, y1, x2, y2 = res.get('box', [0, 0, 0, 0])
                raw_label = res.get('status', 'unknown')
                score = float(res.get('score', 0.0))
                
                # Standardize Label and Color
                display_text = raw_label
                color = (0, 255, 0) # Green default
                plate_key = raw_label # standardized key for frontend
                
                if raw_label == 'no_helmet':
                    color = (0, 0, 255) # Red
                    display_text = "未戴头盔"
                    plate_key = 'no_helmet'
                elif raw_label == 'wearing_helmet':
                    color = (0, 255, 0) # Green
                    display_text = "已戴头盔"
                    plate_key = 'wearing_helmet'
                elif raw_label == 'unknown':
                    color = (0, 255, 255) # Yellow
                    display_text = "检测中"
                    plate_key = 'unknown'
                    
                # Draw Box
                cv2.rectangle(img0, (x1, y1), (x2, y2), color, 2)
                
                # Draw Text (Using _draw_text for Chinese support if available)
                label_full = f"{display_text} {score:.2f}"
                try:
                    # Attempt to use PIL for Chinese
                    img0 = self._draw_text(img0, (x1, y1), [label_full], [f"{raw_label} {score:.2f}"], color)
                except Exception:
                    # Fallback to OpenCV
                    cv2.putText(img0, label_full, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Construct Detection Object
                # Map color to string for frontend CSS if needed (though frontend uses plate_key mostly)
                color_str = 'Green'
                if plate_key == 'no_helmet': color_str = 'Red'
                elif plate_key == 'unknown': color_str = 'Yellow'
                
                detections.append({
                    'box': [x1, y1, x2, y2],
                    'label': label_full,
                    'plate': plate_key, # Use standardized key
                    'color': color_str,
                    'score': score,
                    # Always set as helmet_detection so frontend knows it's not a car plate
                    'alarm_type': 'helmet_detection', 
                    'crop': None
                })
                
        except Exception as e:
            print(f"Helmet detection error: {e}")
            import traceback
            traceback.print_exc()
            
        return img0, detections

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

    def _save_detections(self, detections):
        # 如果是 LPR 模式且没有 camera_id，不保存
        if not self.camera_id and self.mode != 'flow':
            return

        current_time = time.time()
        
        # Flow stats saving logic
        # For Camera: Every 60 seconds
        # For Task (Upload): Every 5 seconds (to provide near real-time feedback)
        save_interval = 60 if self.camera_id else 5
        
        if self.mode == 'flow':
            if current_time - self.last_flow_save_time >= save_interval:
                self.save_flow_stats()
            return # Don't process LPR logic in flow mode
            
        if self.mode == 'helmet':
            # Helmet mode saving logic
            for det in detections:
                label = det['plate'] # 'no_helmet' or 'helmet'
                confidence = det.get('score', 0.0)
                box = det.get('box', [])
                
                # 只保存 'no_helmet' 违规记录
                if label == 'no_helmet':
                    # 防抖逻辑: 5秒内不重复保存同一位置的违规
                    # 清理过期记录 (保留最近5秒)
                    current_time = time.time()
                    self.recent_helmet_violations = [
                        v for v in self.recent_helmet_violations 
                        if current_time - v['timestamp'] < 5.0
                    ]
                    
                    is_duplicate = False
                    for v in self.recent_helmet_violations:
                        # 计算 IoU
                        iou = calculate_iou(box, v['box'])
                        if iou > 0.5: # 如果位置重叠超过 50%，视为同一事件
                            is_duplicate = True
                            break
                    
                    if is_duplicate:
                        continue

                    # 保存快照
                    snapshot_path = self._save_snapshot(
                        self.current_frame, 
                        f"no_helmet_{confidence:.2f}",
                        color='Red',
                        location=self.camera_id or "Upload",
                        alarm_type='helmet_violation',
                        crop_box=box # Pass the bounding box [x1, y1, x2, y2]
                    )
                    
                    try:
                        from recognition.models import HelmetViolation
                        camera = None
                        if self.camera_id:
                            camera = MonitorCamera.objects.get(id=self.camera_id)
                            
                        HelmetViolation.objects.create(
                            camera=camera,
                            confidence=confidence,
                            snapshot_path=snapshot_path
                        )
                        print(f"Saved Helmet Violation: {confidence:.2f}")
                        
                        # 记录这次保存
                        self.recent_helmet_violations.append({
                            'box': box,
                            'timestamp': current_time
                        })
                        
                    except Exception as e:
                        print(f"Failed to save helmet violation: {e}")
            return # Don't process LPR logic

        if not self.camera_id:
            return

        for det in detections:
            plate_no = det.get('plate')
            if not plate_no:
                continue
            plate_key = plate_no.replace(" ", "").upper()
            car_color = det['color']
            confidence = det.get('score', 0.0)
            alarm_type = det.get('alarm_type')
            is_new_alarm = det.get('is_new_alarm', False)
            box = det.get('box', []) # [x1, y1, x2, y2]
            vehicle_box = det.get('vehicle_box')
            has_vehicle_box = bool(vehicle_box and len(vehicle_box) == 4 and vehicle_box[0] is not None)

            if (not has_vehicle_box) and (not is_new_alarm):
                continue
            if (not box or len(box) < 4 or box[0] is None) and (not has_vehicle_box):
                continue

            # 额外质量门槛（保存时兜底校验）
            try:
                if has_vehicle_box:
                    h_frame, w_frame = self.current_frame.shape[:2]
                    x1p, y1p, x2p, y2p = map(int, box[:4])
                    x1v, y1v, x2v, y2v = map(int, vehicle_box[:4])
                    pw = max(1, x2p - x1p); ph = max(1, y2p - y1p)
                    vw = max(1, x2v - x1v); vh = max(1, y2v - y1v)
                    frame_area = max(1, w_frame * h_frame)
                    vehicle_area = vw * vh
                    plate_area = pw * ph
                    ar = vw / float(vh)
                    # 基础尺寸/比例要求
                    if (vehicle_area / frame_area) < 0.02:
                        if not is_new_alarm:
                            continue
                    if (plate_area / vehicle_area) > 0.25:
                        if not is_new_alarm:
                            continue
                    if vw < pw * 2.2 or vh < ph * 1.4:
                        if not is_new_alarm:
                            continue
                    if ar < 0.5 or ar > 3.5:
                        if not is_new_alarm:
                            continue
                    lm = max(int(0.08 * vw), 8)
                    tm = max(int(0.08 * vh), 8)
                    if (x1p - x1v) < lm or (x2v - x2p) < lm or (y1p - y1v) < tm or (y2v - y2p) < tm:
                        if not is_new_alarm:
                            continue
                    edge_x = max(int(0.02 * w_frame), 4)
                    edge_y = max(int(0.02 * h_frame), 4)
                    if x1v <= edge_x or y1v <= edge_y or (w_frame - x2v) <= edge_x or (h_frame - y2v) <= edge_y:
                        if not is_new_alarm:
                            continue
            except Exception:
                # 如果取不到帧信息则不做额外门槛
                pass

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
            
            # --- 独立的车位计数会话逻辑 (Disabled: Moved to Object-Based Tracking) ---
            # 原有的基于车牌的计数逻辑已弃用，转而使用 DeepSort 目标追踪逻辑。
            # 请参阅 detect_and_draw 中的 update_parking_tracking 方法。
            # -----------------------------------------------

            # --- Block A: Parking Counting Logic (Decoupled) ---
            # 独立于 RecognitionEvent 的记录逻辑，确保即使 should_save=False 也能正确触发
            # [DEPRECATED] 逻辑已迁移至 update_parking_tracking
            pass
            # -----------------------------------------------
            
            if alarm_type and is_new_alarm:
                 should_save = True
            
            # 全局令牌桶（新告警绕过，但仍记录 last_seen 以避免连发）
            if should_save and not is_new_alarm:
                if not self._acquire_bucket_token():
                    should_save = False
            
            # --- Block B: General Recognition Logging ---
            if should_save:
                try:
                    camera = MonitorCamera.objects.get(id=self.camera_id)
                    
                    snapshot_path = ""
                    if is_new_alarm or time_since_last > 60.0 or last_rec_time == 0:
                        # 确定裁剪框：
                        # 优先使用车辆框 [vx1, vy1, vx2, vy2] 如果能获取到的话？
                        # 目前 detections 里只有 'box' [x1, y1, x2, y2] 是车牌框。
                        # 等等，detect_and_draw 里计算了车辆框 vx1...vy2，但是没有传出来放到 detection 里。
                        # detection['box'] 是车牌框。
                        # 我们希望裁剪的是车辆，不仅仅是车牌。
                        # 让我们看看 detect_and_draw 的返回值。
                        # 哎呀，detect_and_draw 返回的 detections 里的 box 是车牌框。
                        # 如果只传这个 box，_save_snapshot 会只裁剪车牌（加10% padding）。
                        # 用户说“只抓拍那辆车”，应该是想要车身。
                        
                        # 我们需要修改 detect_and_draw 让它把车辆框也传出来，或者在这里重新估算车辆框。
                        # 在 _save_snapshot 里重新估算比较安全（利用车牌框扩展）。
                        
                        # 让我们修改一下 _save_snapshot 的 crop_box 逻辑，或者传入一个 flag 告诉它这是车牌，需要扩展成车身。
                        # 或者，更简单的：直接传入车牌框，让 _save_snapshot 的 padding 变得巨大？不行。
                        
                        # 最好的办法：这里我们只能拿到 detections，里面的 box 是车牌框。
                        # 我们可以传入 crop_box=box，然后在 _save_snapshot 里判断：
                        # 如果是 'normal' 或 'plate' 类型的告警，我们对 box 进行大幅度扩展以包含车身。
                        
                        # 让我们传入 box，并在 _save_snapshot 里做文章。
                        # 或者，更直接的：我们在 detect_and_draw 里把 vehicle_box 也存进去。
                        pass

                        # 优先使用 vehicle_box 作为抓拍框；没有则回退到车牌框（并不开启扩展）
                        vehicle_box = det.get('vehicle_box')
                        use_box = vehicle_box if has_vehicle_box else box
                        snapshot_path = self._save_snapshot(
                            self.current_frame, 
                            plate_no, 
                            color=car_color, 
                            location=camera.name, 
                            alarm_type=alarm_type,
                            crop_box=use_box,
                            expand_to_car=False
                        )

                    car_color_conf = det.get('color_conf', 0) / 100.0
                    
                    # 格式化坐标（优先保存整车框坐标）
                    save_coords = vehicle_box if has_vehicle_box else box
                    coords_str = ",".join(map(str, save_coords)) if len(save_coords) == 4 else ""
                    
                    rec_event = RecognitionEvent.objects.create(
                        camera=camera,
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

    def _draw_flow_unavailable(self, orgimg):
        img0 = orgimg.copy()
        h, w = img0.shape[:2]
        if not self.count_lines:
            line1 = [0, int(h * 0.5), w, int(h * 0.5), (0, 0, 255), 2]
            line2 = [0, int(h * 0.8), w, int(h * 0.8), (255, 0, 0), 2]
            self.count_lines = [line1, line2]
            self.line_counts = [{'up': 0, 'down': 0} for _ in range(len(self.count_lines))]

        for i, line in enumerate(self.count_lines):
            cv2.line(img0, (line[0], line[1]), (line[2], line[3]), line[4], line[5])
            y = max(20, line[1] - 10)
            count_text = f"L{i+1} Up:{self.line_counts[i]['up']} Down:{self.line_counts[i]['down']}"
            cv2.putText(img0, count_text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, line[4], 2)

        err = (self.flow_init_error or "").strip()
        err_line = err.splitlines()[-1] if err else "Flow 初始化未就绪"
        if len(err_line) > 140:
            err_line = err_line[:140] + "..."
        cv2.putText(img0, "FLOW 不可用", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        cv2.putText(img0, err_line, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return img0, []

    def detect_flow(self, orgimg, timestamp=0.0):
        """
        Flow Statistics Mode: Person & Vehicle Counting using YOLOv5 + DeepSort + Line Crossing
        """
        img0 = orgimg.copy()
        h, w, _ = orgimg.shape
        img_size = 640
        
        # Initialize Counting Lines (Demo: 2 Lines)
        # Ensure synchronization between lines and counts
        if not self.count_lines or len(self.line_counts) != len(self.count_lines):
            # Line 1: Red Horizontal at 50%
            line1 = [0, int(h * 0.5), w, int(h * 0.5), (0, 0, 255), 2]
            # Line 2: Blue Horizontal at 80%
            line2 = [0, int(h * 0.8), w, int(h * 0.8), (255, 0, 0), 2]
            
            self.count_lines = [line1, line2]
            
            # Initialize counters for each line
            self.line_counts = [{'up': 0, 'down': 0} for _ in range(len(self.count_lines))]
            print(f"Initialized {len(self.count_lines)} counting lines")
            
        # Draw Lines and Counts
        for i, line in enumerate(self.count_lines):
             cv2.line(img0, (line[0], line[1]), (line[2], line[3]), line[4], line[5])
             # Draw counts for this line
             count_text = f"L{i+1} Up:{self.line_counts[i]['up']} Down:{self.line_counts[i]['down']}"
             cv2.putText(img0, count_text, (10, line[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, line[4], 2)
        
        # Debug: Show Mode
        cv2.putText(img0, "MODE: FLOW", (w - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        
        # Preprocessing
        img = letterbox(img0, new_shape=img_size)[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img).to(self.device).float()
        img /= 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)
            
        # Inference
        try:
            pred = self.flow_model(img)[0]
            # Debug: Check prediction shape
            print(f"DEBUG: Pred shape: {pred.shape}")
            
            # Filter for person(0), car(2), bus(5), truck(7)
            # Use multi_label=False to avoid IndexError (index 85 out of bounds) and ensure single class per box
            pred = non_max_suppression(pred, self.conf_thres, self.iou_thres, classes=[0, 2, 5, 7], multi_label=False)
        except Exception as e:
            print(f"Error during flow inference/NMS: {e}")
            import traceback
            traceback.print_exc()
            # Return original image with error
            
            # Draw explicit traceback on screen
            tb_lines = traceback.format_exc().splitlines()
            y_err = 200
            cv2.putText(img0, f"Error: {str(e)}", (10, y_err), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            y_err += 30
            for line in tb_lines[-5:]: # Show last 5 lines for better context
                if len(line) > 90: line = line[:90] + "..."
                cv2.putText(img0, line, (10, y_err), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                y_err += 20
                
            return img0, []
        
        detections = []
        
        for i, det in enumerate(pred):
            if len(det):
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img0.shape).round()
                
                # Format for DeepSort: [x1, y1, x2, y2, conf, class_id]
                bbox_xywh = []
                confs = []
                raw_detections = []
                
                for *xyxy, conf, cls in det:
                    x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
                    w_box = x2 - x1
                    h_box = y2 - y1
                    class_id = int(cls)
                    conf_val = float(conf)
                    if class_id == 0:
                        ih, iw = img0.shape[:2]
                        if conf_val < self.person_conf_thres:
                            continue
                        if ih > 0 and iw > 0:
                            if h_box < ih * self.person_min_h_ratio:
                                continue
                            if (w_box * h_box) < (ih * iw) * self.person_min_area_ratio:
                                continue
                        if w_box <= 0 or h_box <= 0:
                            continue
                        if (h_box / max(w_box, 1)) < self.person_min_aspect_ratio:
                            continue
                    x_c = x1 + w_box / 2
                    y_c = y1 + h_box / 2
                    
                    bbox_xywh.append([x_c, y_c, w_box, h_box])
                    confs.append(conf_val)
                    
                    raw_detections.append({
                        'bbox': [x1, y1, x2, y2],
                        'class_id': class_id,
                        'conf': conf_val
                    })
                
                # Update Tracker
                if len(bbox_xywh) > 0:
                    outputs = self.deepsort.update(
                        torch.Tensor(bbox_xywh), 
                        torch.Tensor(confs), 
                        img0
                    )
                    
                    # Process Tracks
                    if len(outputs) > 0:
                        for j, output in enumerate(outputs):
                            x1, y1, x2, y2 = int(output[0]), int(output[1]), int(output[2]), int(output[3])
                            track_id = int(output[4])
                            
                            class_id = 0 # Default
                            if len(output) > 5:
                                class_id = int(output[5])
                            else:
                                # Recover class ID
                                best_iou = 0
                                best_match = None
                                track_box = [x1, y1, x2, y2]
                                for raw in raw_detections:
                                    iou = calculate_iou(track_box, raw['bbox'])
                                    if iou > 0.5 and iou > best_iou:
                                        best_iou = iou
                                        best_match = raw
                                if best_match:
                                    class_id = best_match['class_id']
                            
                            # Center point
                            center_x = int((x1 + x2) / 2)
                            center_y = int((y1 + y2) / 2)
                            center_point = (center_x, center_y)
                            
                            # --- Class Stability Voting ---
                            # Update history
                            if track_id not in self.track_class_history:
                                self.track_class_history[track_id] = []
                            self.track_class_history[track_id].append(class_id)
                            
                            # Keep last 30 frames
                            if len(self.track_class_history[track_id]) > 30:
                                self.track_class_history[track_id].pop(0)
                            
                            # Majority Vote
                            hist = self.track_class_history[track_id]
                            stable_class_id = max(set(hist), key=hist.count)
                            stable_ratio = hist.count(stable_class_id) / max(len(hist), 1)
                            
                            cv2.circle(img0, center_point, 5, (0, 0, 255), -1)
                            
                            # --- Multi-Line Crossing Logic ---
                            # Ensure track has a status dict: { line_idx: status }
                            if track_id not in self.track_side_status:
                                self.track_side_status[track_id] = {}
                            
                            # Iterate over all lines
                            for line_idx, line in enumerate(self.count_lines):
                                is_big = self._big_side(line, center_point)
                                current_status = 'big' if is_big else 'small'
                                
                                # Get previous status for this specific line
                                last_status = self.track_side_status[track_id].get(line_idx)
                                
                                if last_status and last_status != current_status:
                                    # Crossing Detected on Line #{line_idx}
                                    if last_status == 'small' and current_status == 'big':
                                        self.line_counts[line_idx]['up'] += 1
                                    elif last_status == 'big' and current_status == 'small':
                                        self.line_counts[line_idx]['down'] += 1
                                    
                                    # Update global counters (only once per vehicle per frame? No, count every crossing)
                                    # To avoid double counting global stats if lines are close, we might want to be careful.
                                    # But for now, we just increment total stats on ANY crossing or just track unique IDs.
                                    # Let's keep unique ID counting for "Person/Vehicle" totals.
                                    
                                    # Flash the line
                                    cv2.line(img0, (line[0], line[1]), (line[2], line[3]), (0, 255, 0), 4)
                                
                                # Update status for this line
                                self.track_side_status[track_id][line_idx] = current_status

                            # Counting Unique IDs for global stats
                            # Only count if tracked for > 5 frames to avoid transient false positives
                            should_count = False
                            if stable_class_id == 0:
                                should_count = len(hist) >= self.person_count_min_frames and stable_ratio >= 0.7
                            else:
                                should_count = len(hist) > 5 and stable_ratio >= 0.6

                            if track_id not in self.processed_ids and should_count:
                                self.processed_ids.add(track_id)
                                # Use stable_class_id for counting
                                if stable_class_id == 0:
                                    self.current_flow_stats['person'] += 1
                                    self.session_flow_stats['person'] += 1
                                elif stable_class_id in [2, 5, 7]:
                                    self.current_flow_stats['vehicle'] += 1
                                    self.session_flow_stats['vehicle'] += 1
                                    type_map = {2: 'car', 5: 'bus', 7: 'truck'}
                                    type_name = type_map.get(stable_class_id, 'unknown')
                                    self.current_flow_stats['types'][type_name] = self.current_flow_stats['types'].get(type_name, 0) + 1
                                    self.session_flow_stats['types'][type_name] = self.session_flow_stats['types'].get(type_name, 0) + 1
                            
                            # Visualization
                            # Use stable_class_id for visualization to prevent flickering
                            label = f"ID:{track_id} {self._get_class_name(stable_class_id)}"
                            color = (0, 255, 255) if stable_class_id == 0 else (255, 255, 0)
                            
                            cv2.rectangle(img0, (x1, y1), (x2, y2), color, 2)
                            cv2.putText(img0, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                            
                            detections.append({
                                'box': [x1, y1, x2, y2],
                                'label': label,
                                'plate': self._get_class_name(stable_class_id),
                                'color': 'Tracking',
                                'track_id': track_id,
                                'class_id': stable_class_id,
                                'score': 0.95
                            })
                            
                # Keep detections for API
                self.last_detections = detections
        
        # Draw Global Stats
        stats_text = f"Total: {len(self.processed_ids)}"
        cv2.putText(img0, stats_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        
        return img0, detections

    def _get_class_name(self, class_id):
        names = {0: 'Person', 2: 'Car', 5: 'Bus', 7: 'Truck'}
        return names.get(class_id, str(class_id))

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
            
            # 最终格式: 20260101180000_京A12345_白色_停车场入口_静止超时.jpg
            filename = f"{timestamp_str}_{clean_plate}_{clean_color}_{clean_loc}_{clean_alarm}.jpg"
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

    def detect_and_draw(self, orgimg, timestamp=0.0):
        img0 = orgimg.copy()
        h, w, _ = orgimg.shape
        img_size = 640
        
        # 是否在 LPR 中启用车辆检测以获取整车框（可通过 settings 开关）
        lpr_use_vehicle_detect = getattr(settings, 'LPR_USE_VEHICLE_DETECT', True)
        vehicle_candidates = []
        if lpr_use_vehicle_detect and self.flow_model is not None:
            try:
                vimg = letterbox(img0, new_shape=img_size)[0]
                vimg = vimg[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB
                vimg = np.ascontiguousarray(vimg)
                vimg_t = torch.from_numpy(vimg).to(self.device).float() / 255.0
                if vimg_t.ndimension() == 3:
                    vimg_t = vimg_t.unsqueeze(0)
                vpred = self.flow_model(vimg_t)[0]
                # 置信度阈值稍高，减少误检
                vpred = non_max_suppression(vpred, conf_thres=0.35, iou_thres=0.45, classes=[2, 5, 7])  # car(2), bus(5), truck(7)
                for det in vpred:
                    if len(det):
                        det[:, :4] = scale_coords(vimg_t.shape[2:], det[:, :4], img0.shape).round()
                        for j in range(det.size()[0]):
                            xyxy = det[j, :4].view(-1).tolist()
                            x1v, y1v, x2v, y2v = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
                            # 边界检查
                            x1v, y1v = max(0, x1v), max(0, y1v)
                            x2v, y2v = min(w, x2v), min(h, y2v)
                            if x2v > x1v and y2v > y1v:
                                vehicle_candidates.append([x1v, y1v, x2v, y2v])
            except Exception as _:
                # 车辆检测失败时退化为原行为
                vehicle_candidates = []
        
        # 预处理
        img = letterbox(img0, new_shape=img_size)[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, to 3x416x416
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img).to(self.device)
        img = img.float()
        img /= 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        # Debug: Show Mode
        cv2.putText(img0, "MODE: LPR", (w - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            
        # 推理
        pred = self.detect_model(img)[0]
        pred = non_max_suppression_face(pred, self.conf_thres, self.iou_thres)
        
        detections = []
        try:
            car_color, car_color_conf = get_color_and_score(self.car_color_model, img0, self.device)
            # 转换为百分比整数
            car_color_conf = int(car_color_conf * 100)
        except Exception:
            car_color = "Unknown"
            car_color_conf = 0

        parking_role = None
        parking_lot_id = None
        parking_boxes = None
        if self.camera_id:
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
                lm_start = 5
                lm_end = det.size(1) - 1
                det[:, lm_start:lm_end] = scale_coords_landmarks(img.shape[2:], det[:, lm_start:lm_end], img0.shape).round()
                
                for j in range(det.size()[0]):
                    try:
                        xyxy = det[j, :4].view(-1).tolist()
                        conf = float(det[j, 4].cpu().numpy()) # 置信度
                        plate_conf = int(conf * 100) # 车牌置信度百分比
                        landmarks = det[j, lm_start:lm_end].view(-1).tolist()
                        class_num = det[j, lm_end].cpu().numpy()
                        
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
                        static_duration = self._update_static_status(plate_no, (center_x, center_y), [x1, y1, x2, y2], timestamp)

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

                        # 如果不显示叠加层，跳过绘制
                        if not self.show_overlay:
                            # 即使不绘制，也要记录检测结果
                            detections.append({
                                'plate': plate_no,
                                'color': car_color,
                                'plate_color': plate_color,
                                'box': [x1, y1, x2, y2],
                                'vehicle_box': [vx1, vy1, vx2, vy2],
                                'score': conf,
                                'color_conf': car_color_conf,
                                'static_duration': static_duration,
                                'timestamp': timestamp,
                                'alarm_type': None # 默认无告警
                            })
                            continue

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
                        is_ocr_hit = normalized_plate in self.alarm_plates
                        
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
                        else:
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
                        track = self.vehicle_tracks.get(plate_no)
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
