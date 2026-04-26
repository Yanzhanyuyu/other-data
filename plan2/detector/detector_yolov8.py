"""
YOLOv8 行人检测模块
===================
基于 ultralytics 库封装的 YOLOv8 检测器，专用于视频帧中的行人检测。

功能：
  - 加载 YOLOv8 预训练模型（yolov8n / yolov8s 等）
  - 对单帧图像执行推理，仅保留 person 类别（class_id=0）
  - 返回边界框、置信度、类别信息
  - 统计每帧推理耗时，支持性能查询

依赖：
  pip install ultralytics
"""

import time
from typing import Dict, List, Optional

import cv2
import numpy as np

# ultralytics 的 YOLO 类会在导入时自动下载缺失的权重文件
from ultralytics import YOLO


class YOLOv8Detector:
    """
    YOLOv8 行人检测器

    仅检测 person 类别（COCO class_id=0），过滤其余所有类别。
    每次调用 detect() 会记录推理耗时，可通过 get_performance() 查询统计。

    Parameters
    ----------
    model_name : str
        模型权重文件名或路径，如 "yolov8n.pt"、"yolov8s.pt"。
        首次使用时 ultralytics 会自动从远程下载对应权重。
    conf : float
        置信度阈值，低于此值的目标将被丢弃。默认 0.5。
    imgsz : int
        推理时输入图像的短边尺寸（像素），越大精度越高但速度越慢。默认 640。
    device : str
        推理设备，"cpu" 或 "0"/"cuda:0" 等 GPU 编号。默认 "cpu"。
    """

    # COCO 数据集中 person 的类别 ID
    PERSON_CLASS_ID = 0
    PERSON_CLASS_NAME = "person"

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        conf: float = 0.5,
        imgsz: int = 640,
        device: str = "cpu",
    ) -> None:
        # ---------- 保存配置 ----------
        self.model_name: str = model_name
        self.conf: float = conf
        self.imgsz: int = imgsz
        self.device: str = device

        # ---------- 加载模型 ----------
        # YOLO() 内部会检查权重文件是否存在，不存在则自动下载到 ~/.ultralytics/weights/
        self.model: YOLO = YOLO(model_name)

        # ---------- 性能统计 ----------
        # 记录最近一次推理耗时（毫秒）
        self._last_inference_ms: float = 0.0
        # 累计推理总帧数
        self._total_frames: int = 0
        # 累计推理总耗时（毫秒），用于计算平均值
        self._total_inference_ms: float = 0.0

    # ------------------------------------------------------------------
    #  核心检测方法
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        对单帧图像执行行人检测

        流程：
          1. 记录开始时间
          2. 调用 model.predict() 进行推理
          3. 遍历结果，仅保留 class_id == 0（person）的目标
          4. 统计推理耗时

        Parameters
        ----------
        frame : np.ndarray
            BGR 格式的图像帧（OpenCV 默认格式），形状 (H, W, 3)。

        Returns
        -------
        List[Dict]
            检测结果列表，每个元素为字典：
            {
                "bbox":        [x1, y1, x2, y2],  # 左上角 + 右下角坐标（像素）
                "confidence":  float,              # 置信度 [0, 1]
                "class_id":    int,                # 类别 ID（固定为 0）
                "class_name":  str,                # 类别名称（固定为 "person"）
            }
            若未检测到行人则返回空列表。
        """
        if frame is None or frame.size == 0:
            return []

        # ---- 推理计时开始 ----
        t_start = time.perf_counter()

        # 调用 YOLOv8 推理接口
        #   - conf:  置信度过滤阈值
        #   - imgsz: 推理输入尺寸
        #   - device: 推理设备
        #   - verbose=False: 关闭 ultralytics 自身的打印输出
        results = self.model.predict(
            source=frame,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        # ---- 推理计时结束 ----
        t_end = time.perf_counter()
        inference_ms = (t_end - t_start) * 1000.0

        # ---- 更新性能统计 ----
        self._last_inference_ms = inference_ms
        self._total_frames += 1
        self._total_inference_ms += inference_ms

        # ---- 解析检测结果 ----
        detections: List[Dict] = []

        # results 是一个列表，单帧输入时长度为 1
        for result in results:
            # result.boxes 包含该帧所有检测框
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue

            # 获取所有检测框的类别 ID、置信度和边界框坐标
            cls_ids = boxes.cls.cpu().numpy()       # shape: (N,)
            confs = boxes.conf.cpu().numpy()         # shape: (N,)
            xyxy = boxes.xyxy.cpu().numpy()          # shape: (N, 4)  [x1, y1, x2, y2]

            for i in range(len(cls_ids)):
                # 仅保留 person 类别（class_id == 0）
                if int(cls_ids[i]) != self.PERSON_CLASS_ID:
                    continue

                # 将坐标取整为整数像素值
                x1, y1, x2, y2 = xyxy[i]
                bbox = [int(x1), int(y1), int(x2), int(y2)]

                detections.append(
                    {
                        "bbox": bbox,
                        "confidence": float(confs[i]),
                        "class_id": self.PERSON_CLASS_ID,
                        "class_name": self.PERSON_CLASS_NAME,
                    }
                )

        return detections

    # ------------------------------------------------------------------
    #  性能统计方法
    # ------------------------------------------------------------------

    def get_performance(self) -> Dict:
        """
        返回性能统计信息

        Returns
        -------
        Dict
            {
                "last_inference_ms":  float,  # 最近一帧的推理耗时（毫秒）
                "total_frames":       int,    # 已处理的累计帧数
                "total_inference_ms": float,  # 累计推理总耗时（毫秒）
                "avg_inference_ms":   float,  # 平均每帧推理耗时（毫秒）
            }
        """
        avg_ms = (
            self._total_inference_ms / self._total_frames
            if self._total_frames > 0
            else 0.0
        )

        return {
            "last_inference_ms": round(self._last_inference_ms, 2),
            "total_frames": self._total_frames,
            "total_inference_ms": round(self._total_inference_ms, 2),
            "avg_inference_ms": round(avg_ms, 2),
        }

    # ------------------------------------------------------------------
    #  辅助方法
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        """返回检测器的可读描述，便于调试和日志输出"""
        return (
            f"YOLOv8Detector("
            f"model={self.model_name}, "
            f"conf={self.conf}, "
            f"imgsz={self.imgsz}, "
            f"device={self.device}, "
            f"frames={self._total_frames})"
        )
