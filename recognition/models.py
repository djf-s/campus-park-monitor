from django.db import models
from django.conf import settings

class MonitorCamera(models.Model):
    SOURCE_TYPE_CHOICES = (
        ('file', '本地视频文件'),
        ('webcam', 'USB监控设备'),
        ('rtsp', 'RTSP网络流'),
    )
    
    name = models.CharField(max_length=100, verbose_name="监控设备名称")
    source_type = models.CharField(max_length=10, choices=SOURCE_TYPE_CHOICES, default='file', verbose_name="取流类型")
    source_address = models.CharField(max_length=500, verbose_name="流地址/文件路径", help_text="如果是本地文件请填写绝对路径，USB设备填写0或1，网络流填写URL")
    
    # 画面参数
    brightness = models.IntegerField(default=0, verbose_name="亮度调节", help_text="范围 -100 到 100")
    contrast = models.IntegerField(default=0, verbose_name="对比度调节", help_text="范围 -100 到 100")
    saturation = models.IntegerField(default=0, verbose_name="饱和度调节", help_text="范围 -100 到 100")
    sharpness = models.IntegerField(default=0, verbose_name="锐化调节", help_text="范围 -100 到 100")
    target_fps = models.IntegerField(default=0, verbose_name="限制帧率", help_text="0表示不限制，1-30表示目标帧率")
    
    # ROI 区域 (格式: x,y,w,h，以逗号分隔，空表示全屏)
    roi_area = models.CharField(max_length=50, blank=True, null=True, verbose_name="ROI区域", help_text="格式: x,y,w,h (例如: 100,100,640,480)")
    
    RUN_MODE_CHOICES = (
        ('analysis_first', '分析优先 (Analysis First)'),
        ('play_first', '播放优先 (Playback First)'),
    )
    run_mode = models.CharField(max_length=20, choices=RUN_MODE_CHOICES, default='analysis_first', verbose_name="运行模式")
    
    # Temporary flag for uploaded test videos
    is_temporary = models.BooleanField(default=False, verbose_name="临时设备")
    
    # 停车场关联
    parking_lot = models.ForeignKey('ParkingLot', on_delete=models.SET_NULL, null=True, blank=True, verbose_name="所属停车场")
    ROLE_CHOICES = (
        ('monitor', '普通监控'),
        ('entry', '入口相机'),
        ('exit', '出口相机'),
    )
    role = models.CharField(max_length=10, choices=ROLE_CHOICES, default='monitor', verbose_name="相机角色")

    # 设备状态管理
    STATUS_CHOICES = (
        ('online', '在线'),
        ('offline', '离线'),
        ('error', '异常'),
    )
    status = models.CharField(max_length=10, choices=STATUS_CHOICES, default='offline', verbose_name="运行状态")
    last_heartbeat = models.DateTimeField(null=True, blank=True, verbose_name="最后心跳时间")
    online_since = models.DateTimeField(null=True, blank=True, verbose_name="上线时间")
    error_message = models.TextField(blank=True, null=True, verbose_name="异常日志")

    is_active = models.BooleanField(default=True, verbose_name="启用状态")
    # Soft Delete Fields
    is_deleted = models.BooleanField(default=False, verbose_name="已删除")
    deleted_at = models.DateTimeField(null=True, blank=True, verbose_name="删除时间")
    
    created_at = models.DateTimeField(auto_now_add=True, verbose_name="创建时间")
    
    class Meta:
        verbose_name = "监控设备"
        verbose_name_plural = verbose_name
        
    def __str__(self):
        return self.name

    def get_runtime_display(self):
        if self.status == 'online' and self.online_since:
            from django.utils import timezone
            delta = timezone.now() - self.online_since
            seconds = int(delta.total_seconds())
            hours, remainder = divmod(seconds, 3600)
            minutes, seconds = divmod(remainder, 60)
            return f"{hours:02}:{minutes:02}:{seconds:02}"
        return "-"

class RecognitionEvent(models.Model):
    camera = models.ForeignKey(MonitorCamera, on_delete=models.SET_NULL, null=True, blank=True, verbose_name="来源设备")
    plate_number = models.CharField(max_length=20, verbose_name="车牌号")
    car_color = models.CharField(max_length=20, verbose_name="车辆颜色", blank=True, null=True)
    car_color_confidence = models.FloatField(default=0.0, verbose_name="颜色置信度")
    plate_color = models.CharField(max_length=20, verbose_name="车牌颜色", blank=True, null=True)
    confidence = models.FloatField(verbose_name="置信度")
    static_duration = models.FloatField(default=0.0, verbose_name="静止时长")
    coordinates = models.CharField(max_length=50, blank=True, null=True, verbose_name="坐标", help_text="x,y,w,h")
    snapshot_path = models.CharField(max_length=500, verbose_name="抓拍图片路径", blank=True, null=True)
    timestamp = models.DateTimeField(auto_now_add=True, verbose_name="识别时间")
    is_correct = models.BooleanField(null=True, blank=True, verbose_name="是否正确") # True:正确, False:误报
    
    class Meta:
        verbose_name = "识别记录"
        verbose_name_plural = verbose_name
        ordering = ['-timestamp']
        
    def __str__(self):
        return f"{self.plate_number} - {self.timestamp}"

class EventType(models.TextChoices):
    HELMET = 'helmet', '疑似未戴头盔'
    WATCHLIST = 'watchlist', '重点车牌命中'
    DWELL = 'dwell', '车辆停留超时'
    DEVICE = 'device', '设备异常'
    UNCLASSIFIED = 'unclassified', '历史未分类'


class EventStatus(models.TextChoices):
    NEW = 'new', '待复核'
    CONFIRMED = 'confirmed', '待结案'
    FALSE_POSITIVE = 'false_positive', '误报'
    CLOSED = 'closed', '已结案'
    LEGACY_PROCESSED = 'processed', '历史已处理'


class HelmetViolation(models.Model):
    status = models.CharField(max_length=20, choices=EventStatus.choices, default=EventStatus.NEW)
    dedupe_key = models.CharField(max_length=160, unique=True, null=True, blank=True)
    reviewed_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True, related_name='+')
    reviewed_at = models.DateTimeField(null=True, blank=True)
    closed_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True, related_name='+')
    closed_at = models.DateTimeField(null=True, blank=True)
    camera = models.ForeignKey(MonitorCamera, on_delete=models.SET_NULL, null=True, blank=True, verbose_name="来源设备")
    confidence = models.FloatField(verbose_name="置信度")
    snapshot_path = models.CharField(max_length=500, verbose_name="抓拍图片路径", blank=True, null=True)
    timestamp = models.DateTimeField(auto_now_add=True, verbose_name="识别时间")
    is_correct = models.BooleanField(null=True, blank=True, verbose_name="是否正确") # True:正确, False:误报
    
    class Meta:
        verbose_name = "未戴头盔记录"
        verbose_name_plural = verbose_name
        ordering = ['-timestamp']
        
    def __str__(self):
        return f"未戴头盔 - {self.timestamp}"

class AlarmRule(models.Model):
    RULE_TYPE_CHOICES = (
        ('plate', '重点车牌'),
        ('static', '静止超时'),
    )
    
    name = models.CharField(max_length=100, verbose_name="规则名称")
    rule_type = models.CharField(max_length=20, choices=RULE_TYPE_CHOICES, default='plate', verbose_name="规则类型")
    content = models.CharField(max_length=500, verbose_name="规则内容", help_text="如果是重点车牌，填写车牌号；如果是静止超时，填写秒数（例如 60）或 车牌:秒数（例如 京A88888:120）")
    is_active = models.BooleanField(default=True, verbose_name="启用状态")
    created_at = models.DateTimeField(auto_now_add=True, verbose_name="创建时间")
    
    class Meta:
        verbose_name = "告警规则"
        verbose_name_plural = verbose_name
        
    def __str__(self):
        return f"{self.name} ({self.get_rule_type_display()})"

class AlarmEvent(models.Model):
    STATUS_CHOICES = EventStatus.choices
    event_type = models.CharField(max_length=20, choices=EventType.choices, default=EventType.UNCLASSIFIED)
    reason = models.TextField(blank=True)
    snapshot_path = models.CharField(max_length=500, blank=True)
    plate_number = models.CharField(max_length=32, blank=True)
    dedupe_key = models.CharField(max_length=160, unique=True, null=True, blank=True)
    reviewed_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True, related_name='+')
    reviewed_at = models.DateTimeField(null=True, blank=True)
    closed_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True, related_name='+')
    
    rule = models.ForeignKey(AlarmRule, on_delete=models.SET_NULL, null=True, blank=True, verbose_name="触发规则")
    recognition_event = models.ForeignKey(RecognitionEvent, on_delete=models.SET_NULL, null=True, blank=True, verbose_name="关联识别记录")
    camera = models.ForeignKey(MonitorCamera, on_delete=models.SET_NULL, null=True, blank=True, verbose_name="关联设备")
    message = models.CharField(max_length=255, verbose_name="告警消息")
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='new', verbose_name="处理状态")
    created_at = models.DateTimeField(auto_now_add=True, verbose_name="告警时间")
    processed_at = models.DateTimeField(null=True, blank=True, verbose_name="处理时间")
    remark = models.TextField(blank=True, null=True, verbose_name="处理备注")
    
    class Meta:
        verbose_name = "告警记录"
        verbose_name_plural = verbose_name
        ordering = ['-created_at']
        
    def __str__(self):
        return f"告警: {self.message}"

class AlarmSuppression(models.Model):
    plate = models.CharField(max_length=20, verbose_name="屏蔽车牌")
    end_time = models.DateTimeField(verbose_name="屏蔽截止时间")
    reason = models.CharField(max_length=200, blank=True, verbose_name="屏蔽原因")
    created_at = models.DateTimeField(auto_now_add=True, verbose_name="创建时间")

    class Meta:
        verbose_name = "告警屏蔽"
        verbose_name_plural = verbose_name
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.plate} (至 {self.end_time})"

class AlarmSound(models.Model):
    name = models.CharField(max_length=100, verbose_name="音频名称")
    file = models.FileField(upload_to='sounds/', verbose_name="音频文件")
    is_default = models.BooleanField(default=False, verbose_name="是否默认")
    created_at = models.DateTimeField(auto_now_add=True, verbose_name="上传时间")

    class Meta:
        verbose_name = "告警音频"
        verbose_name_plural = verbose_name
        ordering = ['-created_at']

    def __str__(self):
        return self.name

class TrafficFlowStat(models.Model):
    camera = models.ForeignKey(MonitorCamera, on_delete=models.CASCADE, verbose_name="关联设备", null=True, blank=True)
    start_time = models.DateTimeField(verbose_name="开始时间")
    end_time = models.DateTimeField(verbose_name="结束时间")
    
    # 统计数据
    person_count = models.IntegerField(default=0, verbose_name="人流量")
    vehicle_count = models.IntegerField(default=0, verbose_name="车流量")
    
    # 详细分类 (JSON)
    # 格式: {"car": 10, "bus": 2, "truck": 5}
    vehicle_types = models.JSONField(default=dict, verbose_name="车型分布")
    
    created_at = models.DateTimeField(auto_now_add=True, verbose_name="记录时间")
    
    class Meta:
        verbose_name = "流量统计"
        verbose_name_plural = verbose_name
        ordering = ['-start_time']
        indexes = [
            models.Index(fields=['start_time']),
            models.Index(fields=['camera']),
        ]
        
    def __str__(self):
        cam_name = self.camera.name if self.camera else "Task/Upload"
        return f"{cam_name} ({self.start_time.strftime('%H:%M')}): P={self.person_count}, V={self.vehicle_count}"

class ParkingLot(models.Model):
    name = models.CharField(max_length=100, verbose_name="停车场名称")
    total_capacity = models.IntegerField(default=100, verbose_name="总车位容量")
    current_count = models.IntegerField(default=0, verbose_name="当前车辆数")
    created_at = models.DateTimeField(auto_now_add=True, verbose_name="创建时间")
    updated_at = models.DateTimeField(auto_now=True, verbose_name="更新时间")

    class Meta:
        verbose_name = "停车场区域"
        verbose_name_plural = verbose_name

    def __str__(self):
        return self.name

class ParkingHistory(models.Model):
    parking_lot = models.ForeignKey(ParkingLot, on_delete=models.CASCADE, verbose_name="停车场")
    occupied_count = models.IntegerField(verbose_name="已用此车位")
    available_count = models.IntegerField(verbose_name="剩余车位")
    timestamp = models.DateTimeField(auto_now_add=True, verbose_name="记录时间")

    class Meta:
        verbose_name = "车位历史记录"
        verbose_name_plural = verbose_name
        ordering = ['-timestamp']

class SystemConfig(models.Model):
    """
    System configuration model (Singleton pattern recommended)
    """
    key = models.CharField(max_length=50, unique=True, verbose_name="配置键")
    value = models.CharField(max_length=255, verbose_name="配置值")
    description = models.CharField(max_length=255, blank=True, verbose_name="描述")
    
    class Meta:
        verbose_name = "系统配置"
        verbose_name_plural = verbose_name
        
    def __str__(self):
        return f"{self.key}: {self.value}"

    @classmethod
    def get(cls, key, default=None):
        try:
            return cls.objects.get(key=key).value
        except cls.DoesNotExist:
            return default

    @classmethod
    def set(cls, key, value, description=""):
        obj, created = cls.objects.get_or_create(key=key)
        obj.value = str(value)
        if description:
            obj.description = description
        obj.save()
        return obj
