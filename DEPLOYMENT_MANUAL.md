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

部署请设置 `LPR_DEBUG=0`、`LPR_SECRET_KEY` 和 `LPR_ALLOWED_HOSTS`，由代理接管 TLS、静态文件和受保护的媒体访问，不用 Django 开发服务器对外提供服务。Web、实时识别与素材队列使用三个进程。另开终端，沿用相同数据库、媒体和以下目录设置，分别执行：

```powershell
.\.venv\Scripts\python.exe manage.py run_live_worker
.\.venv\Scripts\python.exe manage.py run_material_worker
```

`LPR_LIVE_RUNTIME_DIR` 指定同一主机上由实时 worker 与 Web 共享的私有目录，默认 `logs/live_runtime`。每个部署只启动一个实时 worker，不要在多台机器分别分析同一批设备。运行时文件含最新画面，不可公开映射。心跳或画面超过 10 秒即不再显示为实时。本地文件仅用于接入调试，不循环当作新现场。系统当前保留抓拍，不提供现场连续录像。每天的保留期清理只由实时 worker 调度；隔离验收可设置 `LPR_SCHEDULE_CLEANUP=0` 禁用。

`MATERIAL_ANALYSIS_ROOT` 指定素材队列、上传文件和报告的独立私有目录，默认项目上级的 `.lpr_material_analysis`。Web 与素材 worker 同时使用此目录；它不得纳入站点、媒体目录或 Git。请为每套部署/验收库分别配置该目录，数据库用户 ID 不能在不同实例间共用队列。保留期清理和系统 ZIP 备份不包含私有素材目录；需要单独制定保留与备份策略。

## 验收路线

1. 登录直接进入实时监控，不经过欢迎首页。导航保留上传检测、实时监控、数据报表与系统管理。车辆、人车流、头盔快捷入口只定位到同一监控页的不同结果区，不改变识别；已启用设备始终由一个实时 worker 做统一分析。
2. 车牌、头盔和告警在同一综合识别记录入口查看。可按类型筛选待复核的事件，或在车牌标签查找普通通行记录。当前实时画面不是历史回放。
3. 在「数据统计」查看车牌、人车流或停车报表。无分析记录是缺测；停车容量由出入口计数和人工校准管理，不从俯视检测框推断车位。
4. 「上传检测」保留图片和视频入口，两种素材均自动识别；报告仍只对上传者开放，不写入现场运营数据。
5. 提交前在隔离库运行 `manage.py check`、`manage.py makemigrations --check --dry-run`、`manage.py test recognition`，并使用实际文件验证。正式数据库升级前先备份。

## 识别边界

本轮保留原有本地模型。既有抽帧对比中，候选 YOLO11n 通用检测更快，但两张骑行样本的人体检出框少于现有模型，且停车俯视仍漏检；缺少逐目标标注，不能据此宣称准确率提升。另需用安装现场的机位、照明和进出流复核。当前不承诺逐车位识别、无误 OCR 或全园区跨设备轨迹去重。
