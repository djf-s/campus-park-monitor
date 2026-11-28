from . import material_analysis
from django.urls import path
from . import event_history, operations_statistics, views

urlpatterns = [
    path('monitor/', views.monitor_view, name='monitor'),
    path('monitor/flow/', views.monitor_legacy_redirect, {'panel': 'flow'}, name='monitor_flow'),
    path('monitor/helmet/', views.monitor_legacy_redirect, {'panel': 'helmet'}, name='monitor_helmet'),
    path('api/connect_source/', views.connect_manual_source, name='connect_manual_source'),
    path('video_feed/<int:camera_id>/', views.video_feed, name='video_feed'),
    path('api/monitor/live/', views.monitor_live_api, name='monitor_live_api'),
    path('devices/<int:pk>/active/', views.device_active, name='device_active'),
    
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
    path('api/alarm/sounds/', views.get_alarm_sounds, name='get_alarm_sounds'),
    path('system/sounds/', views.alarm_sound_settings, name='alarm_sound_settings'),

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
    path('statistics/', operations_statistics.statistics_view, name='statistics'),
    path('statistics/export/', operations_statistics.export_statistics_data, name='export_statistics_data'),
    
    # 停车场管理
    path('system/parking/', views.parking_settings, name='parking_settings'),
    path('system/parking/<int:pk>/', views.parking_settings, name='parking_edit'),
    
    # 上传检测
    path('upload/', material_analysis.upload_center, name='upload_center'),
    path('upload/report/<str:job_id>/', material_analysis.material_report, name='material_report'),
    path('upload/report/<str:job_id>/status/', material_analysis.material_status, name='material_status'),
    path('upload/report/<str:job_id>/asset/<str:asset>/', material_analysis.material_asset, name='material_asset'),
    path('history/<str:kind>/<int:pk>/', event_history.history_detail, name='history_detail'),
    path('history/<str:kind>/<int:pk>/evidence/', event_history.history_evidence, name='history_evidence'),
    path('api/batch_operate_devices/', views.batch_operate_devices, name='batch_operate_devices'),
    path('devices/recycle_bin/', views.device_recycle_bin, name='device_recycle_bin'),
]
