# YOLOv11 + BoT-SORT 人物检测跟踪定位系统

基于 YOLOv11 目标检测器和 BoT-SORT 多目标跟踪算法的人物识别与跟踪系统。

## 项目结构

```
plan3/
├── main.py                  # 主程序入口
├── detector_yolov11.py      # YOLOv11 检测模块
├── tracker_botsort.py       # BoT-SORT 跟踪模块
├── visualize.py             # 可视化模块
├── metrics.py               # 统计指标模块
├── config.py                # 配置文件
├── input/                   # 输入视频目录
│   └── test_video.mp4       # 测试视频
├── output/                  # 输出目录
│   ├── yolov11_botsort/
│   │   ├── result.mp4       # 结果视频
│   │   ├── statistics.csv   # 统计数据
│   │   ├── paper_analysis.txt # 论文分析文字
│   │   ├── charts/          # 图表目录
│   │   │   ├── fps_curve.png
│   │   │   ├── person_count.png
│   │   │   ├── time_curves.png
│   │   │   └── track_count.png
│   │   ├── multi_person_*.jpg
│   │   ├── occlusion_scene_*.jpg
│   │   └── motion_scene_*.jpg
│   └── ...
└── README.md                # 本文件
```

## 环境配置

### 方式一：使用 conda main 环境（推荐）

```bash
# 安装基础依赖
conda install -y python=3.9
pip install ultralytics>=8.0.0
pip install opencv-python>=4.8.0
pip install numpy>=1.24.0
pip install matplotlib>=3.7.0
pip install pandas>=2.0.0
pip install scipy>=1.10.0
```

### 方式二：requirements.txt 安装

创建 `requirements.txt`：

```
ultralytics>=8.0.0
opencv-python>=4.8.0
numpy>=1.24.0
matplotlib>=3.7.0
pandas>=2.0.0
scipy>=1.10.0
```

安装命令：
```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 准备输入视频

将测试视频文件放置到 `input/test_video.mp4`

### 2. 运行检测跟踪

```bash
# 方式一：使用默认配置
python main.py

# 方式二：指定视频路径
python main.py input/your_video.mp4
```

### 3. 配置参数

编辑 `config.py` 修改以下配置：

```python
# 模型配置
YOLO_MODEL_NAME = "yolo11n.pt"  # 可选: yolo11s.pt (更高精度)
YOLO_CONF_THRESHOLD = 0.25      # 置信度阈值
YOLO_DEVICE = "0"               # GPU设备，"cpu"使用CPU

# BoT-SORT配置
BOTSORT_CONFIG = {
    "track_thresh": 0.5,         # 跟踪启动阈值
    "track_buffer": 30,          # 轨迹缓存帧数
    "match_thresh": 0.8,         # 匹配阈值
}
```

## 输出说明

### 视频输出
- `output/yolov11_botsort/result.mp4` - 带检测框和跟踪ID的结果视频

### 统计数据
- `output/yolov11_botsort/statistics.csv` - 包含总帧数、FPS、检测/跟踪耗时等

### 图表
- `fps_curve.png` - FPS变化曲线
- `person_count.png` - 每帧人数统计
- `time_curves.png` - 检测与跟踪耗时曲线
- `track_count.png` - 活跃轨迹数量变化

### 论文截图
- 自动保存多人场景、遮挡场景、运动场景的示例图

### 论文分析
- `output/yolov11_botsort/paper_analysis.txt` - 完整的论文分析文字

## BoT-SORT 特性说明

BoT-SORT 相比 ByteTrack 的增强点：

1. **多度量关联** - 结合 IoU 距离和外观特征相似度
2. **相机运动补偿(GMC)** - 估计并补偿相机运动影响
3. **卡尔曼滤波** - 预测目标运动，处理短期丢失
4. **分层匹配** - 高置信度优先匹配，低置信度补漏

## 技术栈

- **检测器**: YOLOv11 (ultralytics)
- **跟踪器**: BoT-SORT (Python实现)
- **视频处理**: OpenCV
- **绑定语言**: Python 3.9+

## 注意事项

1. 首次运行会自动下载 YOLOv11 模型权重
2. GPU 模式下性能更优，建议使用 NVIDIA GPU
3. 可在 config.py 中调整检测阈值和跟踪参数
4. 截图功能默认开启，可按需关闭