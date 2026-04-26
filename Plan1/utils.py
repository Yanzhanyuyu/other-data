"""通用工具函数。"""

from __future__ import annotations

import math
import os
from typing import Tuple


BBox = Tuple[int, int, int, int]
Point = Tuple[int, int]


def ensure_dir(path: str) -> None:
    """若目录不存在则创建。"""
    os.makedirs(path, exist_ok=True)


def bbox_to_center(box: BBox) -> Point:
    """将边界框转换为中心点坐标。"""
    x, y, w, h = box
    return int(x + w / 2), int(y + h / 2)


def center_to_bbox(cx: int, cy: int, w: int, h: int) -> BBox:
    """由中心点和宽高生成边界框。"""
    x = int(cx - w / 2)
    y = int(cy - h / 2)
    return x, y, int(w), int(h)


def clip_bbox(box: BBox, frame_width: int, frame_height: int) -> BBox:
    """将边界框限制在图像范围内。"""
    x, y, w, h = box
    x = max(0, min(x, frame_width - 1))
    y = max(0, min(y, frame_height - 1))
    w = max(1, min(w, frame_width - x))
    h = max(1, min(h, frame_height - y))
    return int(x), int(y), int(w), int(h)


def euclidean_distance(p1: Point, p2: Point) -> float:
    """计算两点欧式距离。"""
    return math.hypot(float(p1[0] - p2[0]), float(p1[1] - p2[1]))


def compute_iou(box_a: BBox, box_b: BBox) -> float:
    """计算两个边界框的 IoU。"""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b

    ax2 = ax1 + aw
    ay2 = ay1 + ah
    bx2 = bx1 + bw
    by2 = by1 + bh

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    union_area = aw * ah + bw * bh - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area
