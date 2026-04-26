"""
detector 包
===========
视频帧行人检测模块集合。

当前可用检测器：
  - YOLOv8Detector : 基于 ultralytics YOLOv8 的行人检测器

使用示例
--------
>>> from detector import YOLOv8Detector
>>> detector = YOLOv8Detector(model_name="yolov8n.pt", conf=0.5, device="cpu")
>>> results = detector.detect(frame)   # frame 为 OpenCV BGR 图像
>>> perf = detector.get_performance()
"""

from detector.detector_yolov8 import YOLOv8Detector

__all__ = ["YOLOv8Detector"]
