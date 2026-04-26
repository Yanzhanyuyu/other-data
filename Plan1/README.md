# 基于传统方法的人物检测与跟踪定位系统（HOG + SVM + Kalman Filter）

本项目实现了一个完整的传统视觉方案：

- 行人检测：OpenCV HOGDescriptor + 默认 SVM
- 目标跟踪：Kalman Filter + 欧式距离数据关联
- 结果导出：结果视频、论文截图、性能统计表、趋势图和论文分析文本

项目默认输入视频：`input/test_video.mp4`  
默认输出目录：`output/hog_svm_kalman/`  
默认结果视频：`result.avi`（优先使用更通用编码器）

## 1. 项目目录

```text
Plan1/
├─ input/
│  └─ test_video.mp4              # 用户放置输入视频
├─ output/
│  └─ hog_svm_kalman/
│     ├─ result.avi               # 输出结果视频（默认）
│     ├─ frame_metrics.csv        # 帧级统计
│     ├─ summary_metrics.csv      # 汇总统计表
│     ├─ summary_metrics.txt      # 汇总统计文本
│     ├─ output_manifest.json     # 输出清单
│     ├─ paper_analysis_zh.md     # 论文风格结果分析
│     ├─ charts/
│     │  ├─ detections_per_frame.png
│     │  ├─ fps_over_time.png
│     │  └─ detection_tracking_time.png
│     └─ screenshots/
│        ├─ single_person_scene.png
│        ├─ multi_person_scene.png
│        └─ occlusion_or_fast_scene.png
├─ detector.py
├─ tracker.py
├─ visualize.py
├─ metrics.py
├─ utils.py
├─ main.py
└─ requirements.txt
```

## 2. 依赖安装

```bash
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 3. 运行方法

### 默认运行

```bash
.\.venv\Scripts\python.exe main.py
```

### 指定输入输出与参数

```bash
.\.venv\Scripts\python.exe main.py \
  --input input/test_video.mp4 \
  --output-dir output/hog_svm_kalman \
  --result-name result.avi \
  --video-format avi \
  --score-threshold 0.0 \
  --nms-threshold 0.35 \
  --min-box-area 2500 \
  --match-distance 90 \
  --max-missed 18 \
  --trace-length 60
```

### 视频兼容性建议

```bash
# 通常最稳妥：AVI 容器
.\.venv\Scripts\python.exe main.py --video-format avi --result-name result.avi

# 若需要 MP4：允许自动回退
.\.venv\Scripts\python.exe main.py --video-format mp4 --result-name result.mp4
```

## 4. 输出内容说明

- `result.avi` / `result.mp4`：叠加检测框、ID、中心点、轨迹、帧号、人数、FPS、耗时信息。
- `screenshots/*.png`：自动截取论文示例图，覆盖单人/多人/遮挡或快速运动场景。
- `frame_metrics.csv`：每帧检测人数、FPS、检测耗时、跟踪耗时。
- `summary_metrics.csv` / `summary_metrics.txt`：总帧数、平均FPS、平均耗时、轨迹总数、丢失与ID变更估计、总运行时长。
- `charts/*.png`：
  - 每帧检测人数变化曲线
  - FPS随时间变化曲线
  - 检测耗时与跟踪耗时曲线
- `paper_analysis_zh.md`：可直接用于论文“实验结果与分析”章节的中文文本。

## 5. 方法边界与说明

- 检测方法固定为 HOG + SVM（不使用 YOLO/Faster R-CNN 等深度模型）。
- 跟踪方法固定为 Kalman Filter（不引入 DeepSORT/ByteTrack/BoT-SORT）。
- 数据关联为轻量欧式距离匹配，便于复现与课程/论文展示。

## 6. 复现实验建议

- 建议输入含以下片段：
  - 单人稳定行走
  - 多人交汇或并行
  - 遮挡/快速运动
- 若误检较多，可增大 `--min-box-area` 与 `--score-threshold`。
- 若轨迹断裂明显，可适度增大 `--max-missed` 与 `--match-distance`。
- 若视频无法打开，优先尝试 `--video-format avi`。
