"""可视化与截图导出模块。"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from utils import compute_iou, ensure_dir


TrackInfo = Dict[str, object]


def color_for_id(track_id: int) -> Tuple[int, int, int]:
    """根据 ID 生成稳定颜色。"""
    rng = np.random.default_rng(seed=track_id * 9973)
    bgr = rng.integers(60, 245, size=3)
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _draw_info_panel(
    frame: np.ndarray,
    frame_idx: int,
    detect_count: int,
    track_count: int,
    fps: float,
    detect_ms: float,
    track_ms: float,
) -> None:
    overlay = frame.copy()
    panel_w = 460
    panel_h = 150
    cv2.rectangle(overlay, (12, 12), (12 + panel_w, 12 + panel_h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

    lines = [
        f"Frame: {frame_idx}",
        f"Detections: {detect_count}",
        f"Active Tracks: {track_count}",
        f"FPS: {fps:.2f}",
        f"Detect Time: {detect_ms:.2f} ms",
        f"Track Time: {track_ms:.2f} ms",
    ]

    y = 40
    for line in lines:
        cv2.putText(frame, line, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 230, 230), 2)
        y += 22


def draw_tracking_overlay(
    frame: np.ndarray,
    tracks: List[TrackInfo],
    frame_idx: int,
    detect_count: int,
    fps: float,
    detect_ms: float,
    track_ms: float,
) -> np.ndarray:
    """绘制检测和跟踪结果。"""
    vis = frame.copy()

    for item in tracks:
        track_id = int(item["id"])
        x, y, w, h = [int(v) for v in item["bbox"]]
        cx, cy = [int(v) for v in item["center"]]
        trace = [(int(p[0]), int(p[1])) for p in item["trace"]]

        color = color_for_id(track_id)
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
        cv2.circle(vis, (cx, cy), 4, color, -1)

        label = f"ID:{track_id} ({cx},{cy})"
        cv2.putText(vis, label, (x, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)

        if len(trace) >= 2:
            for i in range(1, len(trace)):
                cv2.line(vis, trace[i - 1], trace[i], color, 2)

    _draw_info_panel(vis, frame_idx, detect_count, len(tracks), fps, detect_ms, track_ms)
    return vis


class ScreenshotManager:
    """自动选取论文截图。"""

    def __init__(self, output_dir: str) -> None:
        ensure_dir(output_dir)
        self.output_dir = output_dir
        self.saved_paths: Dict[str, str] = {}
        self.targets = {
            "single_person": "single_person_scene.png",
            "multi_person": "multi_person_scene.png",
            "occlusion_or_fast": "occlusion_or_fast_scene.png",
        }

    @staticmethod
    def _track_count_for_scene(tracks: List[TrackInfo]) -> int:
        # 过滤掉刚生成且不稳定的轨迹，避免截图噪声。
        return sum(1 for t in tracks if int(t.get("hits", 0)) >= 2)

    @staticmethod
    def _has_occlusion(tracks: List[TrackInfo], iou_threshold: float = 0.15) -> bool:
        boxes = [tuple(int(v) for v in t["bbox"]) for t in tracks]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if compute_iou(boxes[i], boxes[j]) > iou_threshold:
                    return True
        return False

    @staticmethod
    def _has_fast_motion(tracks: List[TrackInfo], speed_threshold: float = 22.0) -> bool:
        for t in tracks:
            if float(t.get("speed", 0.0)) >= speed_threshold:
                return True
        return False

    def _save(self, scene_key: str, frame: np.ndarray, frame_idx: int) -> None:
        if scene_key in self.saved_paths:
            return
        filename = self.targets[scene_key]
        path = os.path.join(self.output_dir, filename)
        cv2.imwrite(path, frame)
        self.saved_paths[scene_key] = f"{path} (frame={frame_idx})"

    def try_save(self, frame: np.ndarray, tracks: List[TrackInfo], frame_idx: int) -> None:
        count = self._track_count_for_scene(tracks)

        if "single_person" not in self.saved_paths and count == 1:
            self._save("single_person", frame, frame_idx)

        if "multi_person" not in self.saved_paths and count >= 2:
            self._save("multi_person", frame, frame_idx)

        has_complex = self._has_occlusion(tracks) or self._has_fast_motion(tracks)
        if "occlusion_or_fast" not in self.saved_paths and has_complex:
            self._save("occlusion_or_fast", frame, frame_idx)

    def finalize(self, fallback_frame: Optional[np.ndarray], frame_idx: int) -> Dict[str, str]:
        if fallback_frame is not None:
            for key in self.targets:
                if key not in self.saved_paths:
                    fallback_name = f"fallback_{self.targets[key]}"
                    fallback_path = os.path.join(self.output_dir, fallback_name)
                    cv2.imwrite(fallback_path, fallback_frame)
                    self.saved_paths[key] = f"{fallback_path} (fallback, frame={frame_idx})"
        return self.saved_paths
