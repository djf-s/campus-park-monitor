# 系统架构升级设计文档：并行流处理模式 (Parallel Stream Mode)

## 1. 架构设计 (Architecture Design)

### 1.1 背景与目标
当前系统采用“串行处理”架构 (`Read -> Analyze -> Encode -> Stream`)，导致视频流的帧率和延迟严重依赖于 AI 分析的性能。当分析任务繁重（如高分辨率、多模型并发）时，监控画面会出现卡顿。
本设计旨在引入“并行模式”，将视频流的**播放（转发）**与**分析（推理）**解耦，确保在任何负载下，实时监控画面都能保持流畅与低延迟。

### 1.2 核心架构变更
在 `VideoProcessor` 内部引入 **生产者-消费者** 模型：
- **主线程 (Stream Loop)**：负责视频采集、基础图像处理（Resize/OSD）、MJPEG 编码与推流。优先级最高，确保 `cap.read()` 到 `yield` 的路径最短。
- **后台线程 (Analysis Loop)**：负责从共享队列中获取最新帧，执行 AI 推理（LPR/Flow/Helmet），并将结果写入共享状态（数据库/内存缓存）。

### 1.3 架构图 (Mermaid)

```mermaid
graph TD
    subgraph "VideoProcessor (Singleton per Session)"
        Cam[Camera Source] -->|Raw Frame| Buffer[Dynamic Frame Buffer]
        
        subgraph "Mode Switcher"
            Buffer -->|Mode: Analysis First| PathA[Synchronous Path]
            Buffer -->|Mode: Playback First| PathB[Parallel Path]
        end
        
        subgraph "Path A: Synchronous (Legacy)"
            PathA --> AI_Sync[AI Inference]
            AI_Sync --> Draw_Sync[Draw Overlay]
            Draw_Sync --> Encode_A[MJPEG Encode]
        end
        
        subgraph "Path B: Parallel (New)"
            PathB -->|Clone Frame| Q[Analysis Queue]
            PathB --> Draw_Simple[Basic OSD]
            Draw_Simple --> Encode_B[MJPEG Encode]
            
            Q -.->|Async| AI_Async[Background Analysis Thread]
            AI_Async -->|Update| DB[(Database/State)]
        end
        
        Encode_A --> StreamOut[HTTP Stream Response]
        Encode_B --> StreamOut
    end
    
    User[Web Client] <-- MJPEG Stream --> StreamOut
```

## 2. 详细设计 (Detailed Design)

### 2.1 模式定义
| 模式名称 | 标识符 | 行为描述 | 适用场景 | 延迟指标 |
| :--- | :--- | :--- | :--- | :--- |
| **分析优先** | `analysis_first` | 每一帧都进行 AI 分析，分析完成后才输出画面。画面帧率 = AI 处理帧率。 | 录像回放、精准识别调试、无需高流畅度场景。 | > 500ms (取决于 AI) |
| **播放优先** | `play_first` | 视频帧立即输出。AI 分析在后台线程以最大能力运行（如 5-10fps），结果异步更新到 DB。 | 实时安防监控、人流/车流大屏展示、低延迟需求。 | < 200ms |

### 2.2 接口定义
保持现有 API 兼容性，新增模式切换参数。

#### 2.2.1 切换运行模式 API
*   **URL**: `/recognition/api/update_camera_settings/` (POST)
*   **Payload**:
    ```json
    {
        "camera_id": 1,
        "run_mode": "play_first" // 或 "analysis_first"
    }
    ```
*   **Response**: `{"status": "success", "mode": "play_first"}`

### 2.3 缓冲策略 (Dynamic Buffering)
在 `play_first` 模式下，为了应对网络抖动或解码波动，引入自适应缓冲队列：
*   **队列类型**: `collections.deque(maxlen=N)`
*   **策略**:
    *   当读取速度 > 发送速度：丢弃旧帧（保证实时性）。
    *   当读取速度 < 发送速度：复用上一帧（防止花屏，补帧）。
    *   **AI 队列**: 仅保留最新 1 帧 (`maxlen=1`)，确保 AI 永远处理最新画面，积压帧直接丢弃。

## 3. 核心代码逻辑 (Pseudo-code)

```python
class VideoProcessor:
    def __init__(self):
        self.run_mode = 'analysis_first' # Default
        self.analysis_queue = Queue(maxsize=1)
        self.latest_analysis_result = None
        self._start_background_analysis()

    def _background_analysis_loop(self):
        while True:
            frame = self.analysis_queue.get()
            results = self.detect_model(frame) # Heavy AI
            self._save_results(results)
            self.latest_analysis_result = results

    def process_stream(self):
        while True:
            frame = cap.read()
            
            if self.run_mode == 'play_first':
                # 1. Push to AI (Non-blocking)
                if not self.analysis_queue.full():
                    self.analysis_queue.put(frame.copy())
                
                # 2. Draw Cached Results (Optional)
                if self.latest_analysis_result:
                    self.draw_overlay(frame, self.latest_analysis_result)
                
                # 3. Fast Return
                yield self.encode(frame)
                
            else:
                # Legacy Blocking Mode
                results = self.detect_model(frame)
                self.draw_overlay(frame, results)
                yield self.encode(frame)
```

## 4. 上线与回滚 (Deployment)

### 4.1 灰度策略
1.  **阶段一**：部署代码，默认保持 `analysis_first` 模式。用户无感知。
2.  **阶段二**：在“实验室/高级设置”中开放开关，允许管理员对单路摄像头开启“播放优先”。
3.  **阶段三**：全量推送到所有摄像头（如验证稳定）。

### 4.2 回滚方案
*   若发现内存泄漏或线程死锁，直接通过前端设置将模式切回 `analysis_first` 即可恢复旧逻辑，无需重启服务。
*   代码层面保留了完整的旧逻辑分支。

### 4.3 监控指标
*   **FPS (Stream)**: 推流帧率 (目标 25-30)。
*   **FPS (AI)**: 分析帧率 (目标 > 5)。
*   **Lag**: 采集时间戳 vs 当前时间戳的差值。

