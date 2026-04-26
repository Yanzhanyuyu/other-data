"""
配置文件 - YOLOv11 + BoT-SORT 人物检测跟踪定位系统
"""

import os

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 输入输出路径配置
INPUT_VIDEO = os.path.join(PROJECT_ROOT, "input", "test_video.mp4")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "yolov11_botsort")
OUTPUT_VIDEO = os.path.join(OUTPUT_DIR, "result.mp4")
CHARTS_DIR = os.path.join(OUTPUT_DIR, "charts")
STATS_CSV = os.path.join(OUTPUT_DIR, "statistics.csv")
PAPER_ANALYSIS = os.path.join(OUTPUT_DIR, "paper_analysis.txt")

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHARTS_DIR, exist_ok=True)

# YOLOv11 模型配置
YOLO_MODEL_NAME = "yolo11n.pt"  # 轻量版本: yolo11n.pt, 高精度版本: yolo11s.pt
YOLO_IMGSZ = 640               # 输入图像尺寸
YOLO_CONF_THRESHOLD = 0.25     # 置信度阈值
YOLO_IOU_THRESHOLD = 0.45      # NMS IOU阈值
YOLO_DEVICE = "0"              # GPU设备，"cpu"表示使用CPU

# BoT-SORT 跟踪器配置
# BoT-SORT 相比 ByteTrack 的增强点:
# 1. 使用更复杂的关联策略，结合卡尔曼滤波和外观特征
# 2. 引入相机运动补偿（GMC）机制
# 3. 使用IoU和马氏距离相结合的多度量匹配
BOTSORT_CONFIG = {
    "track_thresh": 0.5,        # 跟踪启动阈值
    "track_buffer": 30,         # 轨迹缓存帧数（丢失后保留时间）
    "match_thresh": 0.8,        # 匹配阈值
    "aspect_ratio_thresh": 1.6, # 长宽比阈值
    "min_box_area": 150,        # 最小边界框面积
    "max_time_lost": 30,        # 最大丢失帧数
    "camera_motion_threshold": 10.0,  # 相机运动补偿阈值
}

# 目标类别配置
CLASS_NAMES = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat']
TARGET_CLASS = 'person'  # 只检测人物

# 可视化配置
VISUALIZATION_CONFIG = {
    "box_thickness": 2,
    "font_scale": 0.6,
    "font_thickness": 1,
    "trail_length": 30,         # 轨迹线历史长度
    "colors": [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
        (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128)
    ],
    "info_panel_bg": (50, 50, 50, 180),  # 信息面板背景
    "text_color": (255, 255, 255),
}

# 截图保存配置
SCREENSHOT_CONFIG = {
    "enable": True,
    "save_interval": 30,        # 每隔多少帧保存一张截图
    "capture_scenes": ["multi_person", "occlusion", "camera_motion"],  # 捕获场景类型
}

# 视频配置
VIDEO_CONFIG = {
    "fps": 30,
    "width": 1920,
    "height": 1080,
}

# 统计指标配置
METRICS_CONFIG = {
    "collect_per_frame": True,
    "save_intermediate": True,
}