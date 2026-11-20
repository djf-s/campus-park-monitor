from django.urls import path
from . import event_history, views

urlpatterns = [
    path('monitor/', views.monitor_view, name='monitor'),
    path('monitor/flow/', views.monitor_legacy_redirect, name='monitor_flow'),
    path('monitor/helmet/', views.monitor_legacy_redirect, name='monitor_helmet'),
    path('api/connect_source/', views.connect_manual_source, name='connect_manual_source'),
    path('video_feed/<int:camera_id>/', views.video_feed, name='video_feed'),
    path('api/monitor/live/', views.monitor_live_api, name='monitor_live_api'),
    path('api/control_camera/', views.control_camera_api, name='control_camera_api'),
    path('api/stop_camera/', views.stop_camera_api, name='stop_camera_api'),
    path('api/set_overlay/', views.set_overlay_api, name='set_overlay_api'),
    path('api/available_sources/', views.available_sources_api, name='available_sources_api'),
    path('api/quick_add_source/', views.quick_add_source_api, name='quick_add_source_api'),
    
    # 设备管理
    path('devices/', views.device_list, name='device_list'),
    path('devices/add/', views.device_create, name='device_create'),
    path('devices/<int:pk>/edit/', views.device_edit, name='device_edit'),
    path('devices/<int:pk>/delete/', views.device_delete, name='device_delete'),

    # 告警规则管理
    path('rules/', views.rule_list, name='rule_list'),
    path('rules/add/', views.rule_create, name='rule_create'),
    path('rules/<int:pk>/edit/', views.rule_edit, name='rule_edit'),
    path('rules/<int:pk>/delete/', views.rule_delete, name='rule_delete'),
    path('api/rules/import/', views.rule_import, name='rule_import'),
    path('api/rules/template/', views.download_rule_template, name='download_rule_template'),
    path('api/rules/delete_batch/', views.rule_delete_batch, name='rule_delete_batch'),
    path('api/alarm/suppress/', views.suppress_alarm_api, name='suppress_alarm_api'),
    path('api/alarm/sounds/', views.get_alarm_sounds, name='get_alarm_sounds'),
    path('api/alarm/sounds/upload/', views.upload_alarm_sound, name='upload_alarm_sound'),
    path('api/alarm/sounds/<int:pk>/delete/', views.delete_alarm_sound, name='delete_alarm_sound'),
    
    # 系统维护
    path('system/maintenance/', views.system_maintenance, name='system_maintenance'),
    path('system/cleanup/', views.run_cleanup_now, name='run_cleanup_now'),
    path('system/backup/', views.download_system_backup, name='download_system_backup'),
    path('system/restore/', views.restore_system_backup, name='restore_system_backup'),
    path('system/clean_video_cache/', views.clean_video_cache, name='clean_video_cache'),

    # 综合事件记录
    path('history/', event_history.history_view, name='history'),
    path('history/export/', event_history.export_history_csv, name='export_history_csv'),
    path('history/<str:kind>/<int:pk>/status/', event_history.update_event, name='update_event'),
    
    # 数据统计
    path('statistics/', views.statistics_view, name='statistics'),
    path('statistics/export/', views.export_statistics_data, name='export_statistics_data'),
    
    # 停车场管理
    path('api/parking_lots/', views.manage_parking_lots, name='manage_parking_lots'),
    path('api/parking_lots/<int:pk>/', views.manage_parking_lot_detail, name='manage_parking_lot_detail'),
    
    # 上传检测
    path('upload/', views.upload_center, name='upload_center'),
    path('upload/image/', views.upload_image, name='upload_image'),
    path('upload/video/', views.upload_video, name='upload_video'),
    path('video_feed_task/<str:task_id>/', views.video_feed_task, name='video_feed_task'),
    path('api/task_detections/<str:task_id>/', views.task_detections_api, name='task_detections_api'),
    path('api/task_status/<str:task_id>/', views.task_status_api, name='task_status_api'),
    path('api/camera_settings/<int:camera_id>/', views.get_camera_settings, name='get_camera_settings'),
    path('api/update_camera_settings/', views.update_camera_settings, name='update_camera_settings'),
    path('api/update_task_settings/', views.update_task_settings, name='update_task_settings'),
    path('api/camera_snapshot/<str:target_id>/', views.get_camera_snapshot, name='get_camera_snapshot'),
    path('api/upload_test_video/', views.upload_test_video_api, name='upload_test_video_api'),
    path('api/batch_operate_devices/', views.batch_operate_devices, name='batch_operate_devices'),
    path('devices/recycle_bin/', views.device_recycle_bin, name='device_recycle_bin'),
]
