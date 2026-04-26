"""Kalman Filter 多目标跟踪模块。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from utils import bbox_to_center, center_to_bbox, euclidean_distance


BBox = Tuple[int, int, int, int]
Point = Tuple[int, int]


@dataclass
class Track:
    """单个目标轨迹对象。"""

    track_id: int
    bbox: BBox
    max_trace_length: int = 60
    kalman: cv2.KalmanFilter = field(init=False)
    center: Point = field(init=False)
    trace: List[Point] = field(default_factory=list)
    age: int = 0
    hits: int = 1
    missed: int = 0

    def __post_init__(self) -> None:
        cx, cy = bbox_to_center(self.bbox)
        self.center = (cx, cy)
        self.kalman = self._create_kalman(cx, cy)
        self.trace.append(self.center)

    @staticmethod
    def _create_kalman(cx: int, cy: int) -> cv2.KalmanFilter:
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float32,
        )
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.3
        kf.errorCovPost = np.eye(4, dtype=np.float32)
        kf.statePost = np.array([[cx], [cy], [0], [0]], dtype=np.float32)
        return kf

    def predict(self) -> Point:
        """先验预测。"""
        prediction = self.kalman.predict()
        px = int(prediction[0, 0])
        py = int(prediction[1, 0])

        x, y, w, h = self.bbox
        self.center = (px, py)
        self.bbox = center_to_bbox(px, py, w, h)
        self.age += 1

        self.trace.append(self.center)
        if len(self.trace) > self.max_trace_length:
            self.trace = self.trace[-self.max_trace_length :]

        return self.center

    def update(self, bbox: BBox) -> None:
        """用检测结果修正状态。"""
        cx, cy = bbox_to_center(bbox)
        measurement = np.array([[np.float32(cx)], [np.float32(cy)]])
        self.kalman.correct(measurement)

        self.center = (cx, cy)
        self.bbox = bbox
        self.hits += 1
        self.missed = 0

        if self.trace:
            self.trace[-1] = self.center
        else:
            self.trace.append(self.center)

    def mark_missed(self) -> None:
        self.missed += 1

    def speed(self) -> float:
        if len(self.trace) < 2:
            return 0.0
        return euclidean_distance(self.trace[-1], self.trace[-2])


class MultiObjectTracker:
    """使用 Kalman Filter + 欧式距离匹配 的多目标跟踪器。"""

    def __init__(
        self,
        max_missed: int = 18,
        match_distance_threshold: float = 90.0,
        max_trace_length: int = 60,
        reid_distance_threshold: float = 50.0,
        reid_ttl: int = 30,
    ) -> None:
        self.max_missed = max_missed
        self.match_distance_threshold = match_distance_threshold
        self.max_trace_length = max_trace_length
        self.reid_distance_threshold = reid_distance_threshold
        self.reid_ttl = reid_ttl

        self.tracks: List[Track] = []
        self.next_track_id = 1

        self.total_tracks_created = 0
        self.lost_track_count = 0
        self.id_switch_estimate = 0

        self.recently_lost: List[Dict[str, float]] = []

    def _associate(self, predicted: Sequence[Point], detections: Sequence[Point]) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not predicted:
            return [], [], list(range(len(detections)))
        if not detections:
            return [], list(range(len(predicted))), []

        dist_matrix = np.full((len(predicted), len(detections)), np.inf, dtype=np.float32)
        for t_idx, t_pt in enumerate(predicted):
            for d_idx, d_pt in enumerate(detections):
                dist_matrix[t_idx, d_idx] = euclidean_distance(t_pt, d_pt)

        matches: List[Tuple[int, int]] = []
        used_tracks = set()
        used_dets = set()

        flat_indices = np.argsort(dist_matrix, axis=None)
        for flat_idx in flat_indices:
            t_idx, d_idx = np.unravel_index(int(flat_idx), dist_matrix.shape)
            if t_idx in used_tracks or d_idx in used_dets:
                continue

            distance = float(dist_matrix[t_idx, d_idx])
            if distance > self.match_distance_threshold:
                continue

            used_tracks.add(t_idx)
            used_dets.add(d_idx)
            matches.append((t_idx, d_idx))

        unmatched_tracks = [idx for idx in range(len(predicted)) if idx not in used_tracks]
        unmatched_dets = [idx for idx in range(len(detections)) if idx not in used_dets]
        return matches, unmatched_tracks, unmatched_dets

    def _is_close_to_recently_lost(self, point: Point) -> bool:
        for idx, item in enumerate(self.recently_lost):
            lost_center = (int(item["cx"]), int(item["cy"]))
            if euclidean_distance(point, lost_center) <= self.reid_distance_threshold:
                self.recently_lost.pop(idx)
                return True
        return False

    def _spawn_track(self, bbox: BBox) -> None:
        track = Track(self.next_track_id, bbox, max_trace_length=self.max_trace_length)
        self.tracks.append(track)
        self.next_track_id += 1
        self.total_tracks_created += 1

    def _update_recently_lost(self) -> None:
        refreshed = []
        for item in self.recently_lost:
            item["ttl"] -= 1
            if item["ttl"] > 0:
                refreshed.append(item)
        self.recently_lost = refreshed

    def update(self, detections: Sequence[BBox]) -> List[Dict[str, object]]:
        """输入当前帧检测框，输出当前有效轨迹。"""
        self._update_recently_lost()

        predicted_centers = [track.predict() for track in self.tracks]
        detection_centers = [bbox_to_center(box) for box in detections]

        matches, unmatched_tracks, unmatched_dets = self._associate(predicted_centers, detection_centers)

        for track_idx, det_idx in matches:
            self.tracks[track_idx].update(tuple(int(v) for v in detections[det_idx]))

        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed()

        for det_idx in unmatched_dets:
            det_bbox = tuple(int(v) for v in detections[det_idx])
            det_center = detection_centers[det_idx]
            if self._is_close_to_recently_lost(det_center):
                self.id_switch_estimate += 1
            self._spawn_track(det_bbox)

        alive_tracks: List[Track] = []
        for track in self.tracks:
            if track.missed > self.max_missed:
                self.lost_track_count += 1
                self.recently_lost.append(
                    {
                        "cx": float(track.center[0]),
                        "cy": float(track.center[1]),
                        "ttl": float(self.reid_ttl),
                    }
                )
            else:
                alive_tracks.append(track)
        self.tracks = alive_tracks

        return [
            {
                "id": track.track_id,
                "bbox": track.bbox,
                "center": track.center,
                "trace": list(track.trace),
                "hits": track.hits,
                "missed": track.missed,
                "speed": track.speed(),
            }
            for track in self.tracks
        ]
