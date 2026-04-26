"""
YOLOv11 检测模块
负责使用 YOLOv11 模型进行人物检测，仅保留 person 类别
"""

import time
import numpy as np
from typing import List, Dict, Tuple, Optional
from ultralytics import YOLO
import config


class YOLOv11Detector:
    """
    YOLOv11 目标检测器
    基于 ultralytics 框架的 YOLOv11 模型实现高效目标检测
    """

    def __init__(
        self,
        model_name: str = config.YOLO_MODEL_NAME,
        conf_threshold: float = config.YOLO_CONF_THRESHOLD,
        iou_threshold: float = config.YOLO_IOU_THRESHOLD,
        imgsz: int = config.YOLO_IMGSZ,
        device: str = config.YOLO_DEVICE
    ):
        """
        初始化 YOLOv11 检测器

        Args:
            model_name: 模型名称或路径
            conf_threshold: 置信度阈值
            iou_threshold: NMS IOU阈值
            imgsz: 输入图像尺寸
            device: 推理设备 ('cpu' 或 '0' 等GPU编号)
        """
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.device = device

        # 加载模型
        print(f"[YOLOv11] 正在加载模型: {model_name}")
        self.model = YOLO(model_name)

        # 获取person类别索引
        self.person_class_id = self._get_person_class_id()

        # 统计变量
        self.total_inference_time = 0.0
        self.frame_count = 0

        print(f"[YOLOv11] 模型加载完成，设备: {device}")
        print(f"[YOLOv11] 目标类别: person (class_id={self.person_class_id})")

    def _get_person_class_id(self) -> int:
        """获取 person 类别在模型中的索引"""
        if hasattr(self.model, 'names'):
            names = self.model.names
            for idx, name in names.items():
                if name == 'person':
                    return idx
        return 0  # 默认为0（COCO数据集中person通常是0）

    def detect(self, frame: np.ndarray) -> Tuple[List[Dict], float]:
        """
        对单帧图像进行目标检测

        Args:
            frame: 输入图像 (H, W, C) BGR格式

        Returns:
            detections: 检测结果列表，每项包含:
                - bbox: [x1, y1, x2, y2] 边界框
                - confidence: 置信度
                - class_id: 类别ID
                - class_name: 类别名称
            inference_time: 本次推理耗时(秒)
        """
        start_time = time.time()

        # 执行推理
        results = self.model(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False
        )

        inference_time = time.time() - start_time

        # 解析结果
        detections = self._parse_results(results)

        # 过滤只保留person类别
        person_detections = [d for d in detections if d['class_name'] == 'person']

        # 更新统计
        self.total_inference_time += inference_time
        self.frame_count += 1

        return person_detections, inference_time

    def _parse_results(self, results) -> List[Dict]:
        """解析模型输出结果"""
        detections = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                # 获取边界框坐标
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())

                # 获取类别名称
                if hasattr(self.model, 'names'):
                    cls_name = self.model.names[cls_id]
                else:
                    cls_name = config.CLASS_NAMES[cls_id] if cls_id < len(config.CLASS_NAMES) else 'unknown'

                detections.append({
                    'bbox': [float(x1), float(y1), float(x2), float(y2)],
                    'confidence': conf,
                    'class_id': cls_id,
                    'class_name': cls_name
                })

        return detections

    def get_avg_inference_time(self) -> float:
        """获取平均推理耗时"""
        if self.frame_count == 0:
            return 0.0
        return self.total_inference_time / self.frame_count

    def get_stats(self) -> Dict:
        """获取检测统计信息"""
        return {
            'total_frames': self.frame_count,
            'total_inference_time': self.total_inference_time,
            'avg_inference_time': self.get_avg_inference_time(),
            'avg_fps': 1.0 / self.get_avg_inference_time() if self.get_avg_inference_time() > 0 else 0
        }

    def reset_stats(self):
        """重置统计信息"""
        self.total_inference_time = 0.0
        self.frame_count = 0


def convert_to_bbsort_format(detections: List[Dict]) -> np.ndarray:
    """
    将检测结果转换为 BoT-SORT 所需的格式

    BoT-SORT 期望的输入格式: [x1, y1, x2, y2, score, class_id]

    Args:
        detections: 检测结果列表

    Returns:
        格式化的检测数组
    """
    if len(detections) == 0:
        return np.empty((0, 6))

    bbsort_dets = []
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        score = det['confidence']
        class_id = det['class_id']
        bbsort_dets.append([x1, y1, x2, y2, score, class_id])

    return np.array(bbsort_dets)