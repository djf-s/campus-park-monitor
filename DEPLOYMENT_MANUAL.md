# 园区监控系统：运行与验收

保留 Django、模板和数据库，使用统一检测入口。图片显示车牌、头盔和画面内目标数；视频、接入设备使用跨帧跟踪，人数与车辆数表示当前分析会话的去重轨迹数，不是全园区去重、也不是双向进出计数。停车场占用由绑定了停车场的入口/出口设备更新，管理员可以人工校准；俯视视频检测到的车辆不会自动变成车位占用。

## 本机启动（PowerShell）

使用 Python 3.12，对已有 MySQL 库先备份。快速本机验收可以使用独立 SQLite，避免修改现有数据。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

$env:LPR_DB_ENGINE = 'sqlite'
$env:LPR_DB_PATH = Join-Path (Get-Location) 'db.sqlite3'
.\.venv\Scripts\python.exe manage.py migrate
.\.venv\Scripts\python.exe manage.py createsuperuser
.\.venv\Scripts\python.exe manage.py runserver 127.0.0.1:8000
```

MySQL 仍是默认部署选项，配置 `LPR_DB_NAME`、`LPR_DB_USER`、`LPR_DB_PASSWORD`、`LPR_DB_HOST`、`LPR_DB_PORT`。本版本的迁移会移除冗余的设备识别模式字段，不移除识别历史。调试模式的临时签名密钥在进程重启后会变更；用 `LPR_SECRET_KEY` 设置固定密钥。默认关闭网页管理员自助注册，可用 `createsuperuser` 初始化管理员。

部署请设置 `LPR_DEBUG=0`、`LPR_SECRET_KEY` 和 `LPR_ALLOWED_HOSTS`，由代理接管 TLS、静态文件和受保护的媒体访问，不用 Django 开发服务器对外提供服务。取流注册表在进程内：使用单个多线程 Web 进程，或另行改成专门的分析服务后再横向扩展。当前取流由观看请求启动，不是无人值守的连续录像服务。可用 `LPR_VIDEO_SPOOL_DIR` 指定可写的视频暂存目录。

## 验收路线

1. 在「上传检测」导入图片和视频；确认不选识别模式、检测框和结果对应，切换叠加不影响检测。
2. 在「实时监控」接入设备或导入测试视频，分别核对识别事件、人车计数、设备配置和停止状态。
3. 设置车牌告警规则；在统一记录里筛选、复核、处理及导出。停止设备后，历史仍须保留原设备归属。
4. 设置停车场容量、占用和入口/出口设备，核对进出记录和剩余车位；人工校准不等同于识别了每个物理车位。
5. 运行 `python manage.py check`、`python manage.py makemigrations --check --dry-run`、`python manage.py test recognition`；真实素材只在本地使用，不上传到外部模型服务。

分析优先随最新已分析帧绘制检测结果；播放优先使用后台分析，机器负载高时可跳过部分待分析帧。两者只改变调度，不改变开启的检测能力。

## 模型选择实测

通用检测对比使用同一批本地视频的 8 张抽帧（车牌 3 张、头盔 2 张、俯视停车场 3 张），输入尺寸 640、置信阈值 0.25、IoU 阈值 0.45、CPU 两线程；每帧预热后计时三次取中位，再取 8 帧中位。现用 YOLOv5s 通用检测约 **152.2 ms/帧**，官方 [YOLO11n](https://huggingface.co/Ultralytics/YOLO11) 约 **72.1 ms/帧**。YOLO11n 在两张骑行图上检出的人体框分别为 0、1，现用模型为 2、3；两者在 640 下均未检出三张俯视帧的车辆。样本未逐目标标注，结果只说明候选更快、框更少，不等同于准确率；当前保留已接通的权重。上述耗时不包含车牌 OCR、头盔分类、跟踪、编码和网页刷新。

界面参考 [Frigate Review](https://docs.frigate.video/usage/review/) 的单入口和按设备、事件类型、时段筛选。当前模型为原有本地资产；如对外分发或部署，先核验各权重的来源与许可，特别是 [Ultralytics 许可](https://www.ultralytics.com/license)。私有仓库不改变许可证义务。

## 本轮验收边界

- SQLite 与独立 MySQL 8.0.41 均通过迁移与 22 项回归；没有迁移原有运行数据库。
- 本机 HTTP MJPEG 回放骑行/车辆混合素材，已同一会话返回车牌、头盔、人车目标；模拟缺少 DeepSORT 权重后，IoU 降级仍在同一轮报告 1 人、2 辆车，停用后流量仍保留。这不是样本标注总数。
- 车牌原片验证了上传、抓拍、重点车牌告警及事件入库；`未带头盔3.mp4` 产生未戴头盔抓拍和监控告警，`未戴头盔28.mp4` 抽测片段未确认违例。远距离、遮挡或模型证据不足时，不应把「未判定」当作「已戴」或「未戴」。
- 露天停车场高空视频可播放，部分帧仅稀疏检出车辆。入口/出口计数及人工校准另行通过；俯视停车场逐车位识别未通过验收，不用于占用真值。
- 实体 USB 摄像头和现场 RTSP 未连机验证。现有 `test_resources/驾驶人监测` 是素材目录，不代表已接入驾驶人疲劳识别。
