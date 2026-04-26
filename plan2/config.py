"""
配置文件
========
集中管理 YOLOv8 + DeepSORT 系统的所有配置参数。

配置项包括：
- YOLOv8 检测器配置
- DeepSORT 跟踪器配置
- 输入输出路径配置
- 可视化配置
- 性能统计配置
"""

import os

# =============================================================================
# 项目路径配置
# =============================================================================
# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 输入视频路径
INPUT_VIDEO = os.path.join(PROJECT_ROOT, "input", "test_video.mp4")

# 输出目录
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "yolov8_deepsort")

# 图表输出目录
CHARTS_DIR = os.path.join(OUTPUT_DIR, "charts")

# 结果视频路径
OUTPUT_VIDEO = os.path.join(OUTPUT_DIR, "result.mp4")

# 统计报告路径
METRICS_CSV = os.path.join(OUTPUT_DIR, "performance_metrics.csv")
REPORT_TXT = os.path.join(OUTPUT_DIR, "performance_report.txt")

# 论文图片保存目录
PAPER_FRAMES_DIR = os.path.join(OUTPUT_DIR, "paper_frames")


# =============================================================================
# YOLOv8 检测器配置
# =============================================================================
YOLOV8_CONFIG = {
    # 模型名称：yolov8n (nano, 最快), yolov8s (small), yolov8m (medium), yolov8l (large)
    "model_name": "yolov8n.pt",

    # 置信度阈值：低于此值的检测结果将被丢弃
    "conf_threshold": 0.5,

    # 输入图像尺寸：越大精度越高，速度越慢
    "imgsz": 640,

    # 推理设备：cpu, 0, cuda:0 等
    "device": "cpu",
}


# =============================================================================
# DeepSORT 跟踪器配置
# =============================================================================
DEEPSORT_CONFIG = {
    # 轨迹最大存活帧数：超过此帧数未关联到检测则标记为丢失
    "max_age": 60,

    # 轨迹确认所需的最少关联帧数
    "n_init": 3,

    # IOU 匹配的最大距离阈值
    "max_iou_distance": 0.7,

    # 外观特征匹配的最大余弦距离阈值
    # 值越小要求特征越相似，但能更好处理外观相似的不同目标
    "max_cosine_distance": 0.4,

    # 特征存储缓冲区大小
    "nn_budget": 100,
}


# =============================================================================
# 可视化配置
# =============================================================================
VISUALIZE_CONFIG = {
    # 边界框线宽
    "box_thickness": 2,

    # 文字缩放
    "font_scale": 0.6,

    # 定位点半径
    "point_size": 5,

    # 轨迹最大点数
    "max_trajectory_points": 30,

    # 颜色调色板（预定义的高对比度颜色）
    "colors": [
        (255, 0, 0),      # 红色
        (0, 255, 0),      # 绿色
        (0, 0, 255),      # 蓝色
        (255, 255, 0),    # 青色
        (255, 0, 255),    # 洋红色
        (0, 255, 255),    # 黄色
        (128, 0, 0),      # 深红色
        (0, 128, 0),      # 深绿色
        (0, 0, 128),      # 深蓝色
        (128, 128, 0),    # 深黄色
    ],
}


# =============================================================================
# 性能统计配置
# =============================================================================
METRICS_CONFIG = {
    # 统计保存选项
    "save_csv": True,
    "save_charts": True,
    "save_report": True,
}


# =============================================================================
# 系统信息配置
# =============================================================================
SYSTEM_INFO = {
    "detector_name": "YOLOv8",
    "tracker_name": "DeepSORT",
    "task": "Person Detection & Tracking",
}


# =============================================================================
# 辅助函数
# =============================================================================
def get_config() -> dict:
    """获取完整配置字典"""
    return {
        "project_root": PROJECT_ROOT,
        "input_video": INPUT_VIDEO,
        "output_dir": OUTPUT_DIR,
        "yolov8": YOLOV8_CONFIG,
        "deepsort": DEEPSORT_CONFIG,
        "visualize": VISUALIZE_CONFIG,
        "metrics": METRICS_CONFIG,
        "system": SYSTEM_INFO,
    }


def create_directories():
    """创建所有必要的目录"""
    dirs = [
        os.path.join(PROJECT_ROOT, "input"),
        os.path.join(PROJECT_ROOT, "output", "yolov8_deepsort", "charts"),
        os.path.join(PROJECT_ROOT, "output", "yolov8_deepsort", "paper_frames"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)