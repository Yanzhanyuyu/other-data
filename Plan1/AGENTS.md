# OpenCode Agent Instructions - 传统视觉人物检测与跟踪系统

## Project Essence
传统计算机视觉项目：HOG+SVM 行人检测 + Kalman Filter 多目标跟踪。无深度学习依赖，纯 OpenCV 实现。适合课程作业/论文演示。

## Core Architecture
```
main.py          # 主流程编排：视频 I/O → 检测 → 跟踪 → 可视化 → 统计导出
detector.py      # HOGPersonDetector: OpenCV HOGDescriptor + 默认 SVM
tracker.py       # MultiObjectTracker: Kalman Filter + 欧式距离数据关联
visualize.py     # 绘制叠加层 + ScreenshotManager 自动截取论文场景
metrics.py       # MetricsRecorder: 帧级统计 + 图表生成
utils.py         # 通用工具：IoU、中心点转换、距离计算
```

## Critical Commands
```bash
# 环境设置
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 默认运行（输入：input/test_video.mp4，输出：output/hog_svm_kalman/）
.\.venv\Scripts\python.exe main.py

# 自定义参数（典型调优路径）
.\.venv\Scripts\python.exe main.py \
  --input input/test_video.mp4 \
  --output-dir output/hog_svm_kalman \
  --video-format avi \              # 优先 AVI 容器（兼容性最佳）
  --score-threshold 0.0 \           # 误检多 → 增大
  --min-box-area 2500 \             # 误检多 → 增大
  --match-distance 90 \             # 轨迹断裂 → 增大
  --max-missed 18 \                 # 轨迹断裂 → 增大
  --trace-length 60
```

## Video Codec Handling (已知坑)
- **AVI + XVID/MJPG** 最稳妥
- MP4 会按顺序尝试：`mp4v → avc1 → H264`，失败后回退到 AVI
- 若输出视频体积 < 1024 bytes，说明编码失败，改用 `--video-format avi`
- 编码器选择逻辑在 `main.py:build_video_writer()`

## Parameter Tuning Guide
| 参数 | 默认值 | 问题场景 | 调整方向 |
|------|--------|----------|----------|
| `--score-threshold` | 0.0 | 误检多 | 增大至 0.5-2.0 |
| `--min-box-area` | 2500 | 误检多/噪声 | 增大至 3000-5000 |
| `--match-distance` | 90.0 | 轨迹断裂 | 增大至 100-150 |
| `--max-missed` | 18 | 轨迹断裂/遮挡 | 增大至 20-30 |
| `--trace-length` | 60 | 轨迹历史过长 | 减小至 30-45 |

## Output Manifesto
输出目录结构（默认 `output/hog_svm_kalman/`）：
- `result.avi` / `result.mp4` - 带标注的结果视频
- `frame_metrics.csv` - 每帧统计（帧号、检测数、FPS、检测耗时、跟踪耗时）
- `summary_metrics.csv` / `.txt` - 汇总统计（总帧数、平均 FPS、轨迹数、丢失数、ID 变更）
- `charts/` - 三张趋势图（检测人数、FPS、耗时）
- `screenshots/` - 自动截取的论文示例图（单人/多人/遮挡或快速运动）
- `paper_analysis_zh.md` - 可直接用于论文"实验结果与分析"章节的中文文本
- `output_manifest.json` - 输出清单 JSON

## Method Boundaries (勿越界)
- **检测**: 仅 HOG+SVM，**不使用** YOLO/Faster R-CNN 等深度模型
- **跟踪**: 仅 Kalman Filter，**不引入** DeepSORT/ByteTrack/BoT-SORT
- **数据关联**: 轻量欧式距离匹配（非匈牙利算法/匈牙利 + 重识别）
- 若用户要求添加深度学习方法，需明确告知这是设计边界

## Performance Characteristics
- 无 GPU 依赖，CPU 即可运行
- HOG 滑窗检测计算量大，实时性有限（通常 5-15 FPS，取决于分辨率）
- 高密度场景下欧式距离匹配易出现 ID 交换
- 适合教学演示/论文基础对比，不适合生产环境

## Common Failure Modes
1. **输入视频无法打开** → 检查路径、改用 `--video-format avi`
2. **输出视频空白/损坏** → 编码器不兼容，尝试显式指定 `--video-format avi`
3. **误检过多** → 提高 `--score-threshold` 和 `--min-box-area`
4. **轨迹频繁断裂** → 增大 `--match-distance` 和 `--max-missed`
5. **ID 频繁切换** → 场景复杂度高，传统方法固有局限，可增大 `--match-distance`

## Testing & Verification
- 无单元测试（传统课程项目风格）
- 验证方式：运行完整 pipeline，检查输出视频和统计文件
- 预期行为：处理中途可 Ctrl+C 中断，已导出部分结果仍可用

## File Reading Priority (当需要理解系统时)
1. `main.py` - 主流程入口，理解整体架构
2. `detector.py` + `tracker.py` - 核心算法实现
3. `visualize.py` - 截图逻辑和可视化细节
4. `metrics.py` - 统计指标定义和图表生成
5. `README.md` - 项目概览和使用说明

## Agent Pitfalls to Avoid
- ❌ 不要建议添加 YOLO/DeepSORT 等深度方法（除非用户明确要求突破边界）
- ❌ 不要假设使用匈牙利算法（实际是贪心贪婪匹配）
- ❌ 不要忽略视频编码器回退逻辑（这是关键兼容性设计）
- ❌ 不要删除或修改 `paper_analysis_zh.md` 生成逻辑（论文交付关键）
- ✅ 调优参数时优先调整阈值类参数，而非核心算法
