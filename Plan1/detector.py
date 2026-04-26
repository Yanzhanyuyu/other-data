"""HOG + SVM 行人检测模块。"""

from __future__ import annotations

import time
from typing import List, Tuple

import cv2
import numpy as np


class HOGPersonDetector:
    """基于 OpenCV HOGDescriptor 默认 SVM 的行人检测器。"""

    def __init__(
        self,
        win_stride: Tuple[int, int] = (4, 4),
        padding: Tuple[int, int] = (8, 8),
        scale: float = 1.05,
        hit_threshold: float = 0.0,
        score_threshold: float = 0.0,
        nms_threshold: float = 0.35,
        min_box_area: int = 2500,
        min_width: int = 24,
        min_height: int = 48,
    ) -> None:
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

        self.win_stride = win_stride
        self.padding = padding
        self.scale = scale
        self.hit_threshold = hit_threshold
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.min_box_area = min_box_area
        self.min_width = min_width
        self.min_height = min_height

    def detect(self, frame: np.ndarray) -> Tuple[List[Tuple[int, int, int, int]], List[float], float]:
        """对单帧进行人物检测，返回边界框、得分、耗时(ms)。"""
        start_t = time.perf_counter()

        rects, weights = self.hog.detectMultiScale(
            frame,
            winStride=self.win_stride,
            padding=self.padding,
            scale=self.scale,
            hitThreshold=self.hit_threshold,
        )

        boxes: List[List[int]] = []
        scores: List[float] = []

        for rect, weight in zip(rects, weights):
            x, y, w, h = [int(v) for v in rect]
            score = float(weight[0] if isinstance(weight, (tuple, list, np.ndarray)) else weight)

            if score < self.score_threshold:
                continue
            if w < self.min_width or h < self.min_height:
                continue
            if w * h < self.min_box_area:
                continue

            boxes.append([x, y, w, h])
            scores.append(score)

        final_boxes: List[Tuple[int, int, int, int]] = []
        final_scores: List[float] = []

        if boxes:
            indices = cv2.dnn.NMSBoxes(boxes, scores, self.score_threshold, self.nms_threshold)
            if len(indices) > 0:
                for idx in np.array(indices).flatten().tolist():
                    final_boxes.append(tuple(int(v) for v in boxes[idx]))
                    final_scores.append(float(scores[idx]))

        elapsed_ms = (time.perf_counter() - start_t) * 1000.0
        return final_boxes, final_scores, elapsed_ms
