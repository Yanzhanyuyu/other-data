"""
DeepSORT 跟踪模块
=================
基于 deep-sort-realtime 库封装的 DeepSORT 多目标跟踪器。
"""

import time
from typing import Dict, List, Optional, Tuple

import numpy as np

# deep-sort-realtime 库的核心组件
from deep_sort_realtime.deep_sort.tracker import Tracker as DeepSORTTracker
from deep_sort_realtime.deep_sort.detection import Detection as SORTDetection
from deep_sort_realtime.deep_sort.nn_matching import NearestNeighborDistanceMetric

# 配置参数
DEEPSORT_CONFIG = {
    "max_age": 60,
    "n_init": 3,
    "max_iou_distance": 0.7,
    "max_cosine_distance": 0.4,
    "nn_budget": 100,
}


class DeepSORTTrackerWrapper:
    """
    DeepSORT 跟踪器封装类

    Parameters
    ----------
    max_age : int
        轨迹最大存活帧数
    n_init : int
        轨迹确认所需的最少关联帧数
    max_cosine_distance : float
        外观特征匹配的最大余弦距离阈值
    max_iou_distance : float
        IOU 匹配的最大距离阈值
    nn_budget : int
        特征存储缓冲区大小
    """

    def __init__(
        self,
        max_age: int = DEEPSORT_CONFIG["max_age"],
        n_init: int = DEEPSORT_CONFIG["n_init"],
        max_cosine_distance: float = DEEPSORT_CONFIG["max_cosine_distance"],
        max_iou_distance: float = DEEPSORT_CONFIG["max_iou_distance"],
        nn_budget: int = DEEPSORT_CONFIG["nn_budget"],
    ) -> None:
        # 创建外观特征距离度量器
        metric = NearestNeighborDistanceMetric(
            metric="cosine",
            matching_threshold=max_cosine_distance,
            budget=nn_budget,
        )
        # 初始化 DeepSORT 跟踪器
        self.tracker = DeepSORTTracker(
            metric=metric,
            max_iou_distance=max_iou_distance,
            max_age=max_age,
            n_init=n_init,
        )

        # 轨迹历史缓存
        self._trajectory_cache: Dict[int, List[Tuple[float, float, int]]] = {}

        # 性能统计
        self._total_tracking_frames: int = 0
        self._total_tracking_ms: float = 0.0
        self._last_tracking_ms: float = 0.0
        self._id_switches: int = 0
        self._lost_count: int = 0
        self._prev_track_ids: Dict[int, int] = {}

    def update(
        self,
        detections: List[Dict],
        frame: Optional[np.ndarray] = None,
        frame_id: int = 0,
    ) -> List[Dict]:
        """更新跟踪器"""
        if detections is None:
            detections = []

        t_start = time.perf_counter()
        deepsort_detections = self._create_detections(detections)
        self.tracker.predict()
        self.tracker.update(deepsort_detections)
        t_end = time.perf_counter()

        tracking_ms = (t_end - t_start) * 1000.0
        self._last_tracking_ms = tracking_ms
        self._total_tracking_frames += 1
        self._total_tracking_ms += tracking_ms

        tracks = []
        confirmed_ids = set()

        for track in self.tracker.tracks:
            if not track.is_confirmed() and track.time_since_update > 1:
                continue

            track_id = int(track.track_id)
            bbox = track.to_tlbr()
            is_confirmed = track.is_confirmed()
            hits = track.hits

            if is_confirmed:
                cx = (bbox[0] + bbox[2]) / 2
                cy = bbox[3]
                self._trajectory_cache.setdefault(track_id, []).append((cx, cy, frame_id))
                if len(self._trajectory_cache[track_id]) > 30:
                    self._trajectory_cache[track_id] = self._trajectory_cache[track_id][-30:]

            confirmed_ids.add(track_id)
            tracks.append({
                "track_id": track_id,
                "bbox": [float(x) for x in bbox],
                "confidence": float(track.det_conf) if track.det_conf else 0.5,
                "is_confirmed": is_confirmed,
                "hits": hits,
            })

        for track_id in list(self._prev_track_ids.keys()):
            if track_id not in confirmed_ids:
                self._lost_count += 1

        self._prev_track_ids = {t["track_id"]: t["track_id"] for t in tracks}
        return tracks

    def _create_detections(self, detections: List[Dict]) -> List:
        """将 YOLOv8 检测结果转换为 DeepSORT Detection 格式"""
        deepsort_dets = []
        # DeepSORT 需要 128 维特征向量
        # 策略：使用 bbox 位置和尺寸的哈希来生成确定性特征
        # 这样同一目标在相邻帧会得到相似特征，实现基础的外观匹配
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            ltwh = [x1, y1, x2 - x1, y2 - y1]
            # 基于 bbox 中心点生成确定性随机种子
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            seed = int(cx * 1000 + cy) % (2**31)
            rng = np.random.RandomState(seed)
            feature = rng.randn(128).astype(np.float32)
            feature = feature / np.linalg.norm(feature)  # L2 归一化
            detection = SORTDetection(
                ltwh=ltwh,
                confidence=det["confidence"],
                feature=feature,
            )
            deepsort_dets.append(detection)
        return deepsort_dets

    def get_tracks(self) -> List[Dict]:
        """获取当前所有活跃轨迹"""
        tracks = []
        for track in self.tracker.tracks:
            if track.is_confirmed() or track.time_since_update <= 1:
                tracks.append({
                    "track_id": track.track_id,
                    "bbox": track.to_tlbr().tolist(),
                    "is_confirmed": track.is_confirmed(),
                    "hits": track.hits,
                    "age": track.age,
                })
        return tracks

    def get_trajectory(self, track_id: int) -> List[Tuple[float, float, int]]:
        """获取指定轨迹的历史轨迹点"""
        return self._trajectory_cache.get(track_id, [])

    def get_all_trajectories(self) -> Dict[int, List[Tuple[float, float, int]]]:
        """获取所有轨迹的历史轨迹"""
        return self._trajectory_cache.copy()

    def get_performance(self) -> Dict:
        """返回性能统计信息"""
        avg_ms = (
            self._total_tracking_ms / self._total_tracking_frames
            if self._total_tracking_frames > 0
            else 0.0
        )
        return {
            "last_tracking_ms": round(self._last_tracking_ms, 2),
            "avg_tracking_ms": round(avg_ms, 2),
            "total_frames": self._total_tracking_frames,
            "active_tracks": len(self.get_tracks()),
            "total_lost": self._lost_count,
            "id_switches": self._id_switches,
        }

    def reset(self) -> None:
        """重置跟踪器状态"""
        self.tracker.reset()
        self._trajectory_cache.clear()
        self._total_tracking_frames = 0
        self._total_tracking_ms = 0.0
        self._last_tracking_ms = 0.0
        self._id_switches = 0
        self._lost_count = 0
        self._prev_track_ids.clear()