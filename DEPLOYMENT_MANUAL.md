# 并行模式上线与运维手册 (Deployment Manual)

## 1. 功能简介
并行模式 (Parallel Mode) 将视频播放与 AI 分析解耦，解决高负载下的视频卡顿问题。
*   **分析优先 (Analysis First)**: 传统模式，画质与结果严格同步，延迟较高。
*   **播放优先 (Playback First)**: 新模式，画质流畅，AI 后台运行，延迟极低。

## 2. 部署步骤

### 2.1 数据库变更
本功能引入了新的字段 `run_mode`，需要执行数据库迁移。

```bash
cd web_system
python manage.py makemigrations recognition
python manage.py migrate
```

### 2.2 服务重启
迁移完成后，重启 Django 服务以应用代码变更。

```bash
# Windows
python manage.py runserver 0.0.0.0:8000

# Linux (Gunicorn/Uvicorn)
sudo systemctl restart gunicorn
```

## 3. 灰度与验证

### 3.1 验证清单
1.  **功能检查**:
    *   进入“实时监控”页面。
    *   点击“告警设置” (A键)。
    *   在“运行模式”中切换为“播放优先”。
    *   观察画面是否流畅（帧率应接近摄像头原生帧率）。
    *   观察右侧识别记录是否依然更新（可能会有 1-2 秒延迟，属正常）。
2.  **性能检查**:
    *   打开任务管理器/htop。
    *   观察 CPU 占用率。在“播放优先”模式下，CPU 应比“分析优先”下降 30% 以上（尤其在高分辨率下）。

### 3.2 常见问题 (FAQ)

**Q: 切换到播放优先后，画框会有延迟？**
A: 是的。因为 AI 分析在后台运行，检测结果会比画面晚 200-500ms 到达。为了流畅度，画面会先行显示，框会随后跟上（类似于网络游戏的预测）。

**Q: 录像回放应该用什么模式？**
A: 建议使用 **分析优先**。回放时不需要实时性，更看重每一帧的分析准确度。

**Q: 某些车牌漏检了？**
A: 在播放优先模式下，如果后台分析处理不过来（队列满），会主动丢弃部分帧。这保证了实时性，但可能牺牲少量检出率。如果需要高检出率，请切回分析优先。

## 4. 回滚方案

如果发现新模式导致系统不稳定（如内存泄漏），可按以下步骤回滚：

1.  **快速止血**: 在前端设置中将所有摄像头切回“分析优先”。
2.  **代码回滚**:
    ```bash
    git revert <commit-hash>
    ```
3.  **数据库回滚** (可选，字段存在不影响旧逻辑):
    ```bash
    python manage.py migrate recognition 0030 # 回退到上一版本
    ```

## 5. 监控指标
建议接入 Prometheus/Grafana 监控以下指标：
*   `camera_fps_input`: 摄像头输入帧率
*   `camera_fps_output`: 推流输出帧率
*   `ai_inference_fps`: AI 分析帧率
*   `queue_drop_count`: 丢帧数量 (反映 AI 负载)
