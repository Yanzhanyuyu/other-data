"""
可视化模块
==========
提供检测、跟踪结果的可视化渲染功能，包括：
- 绘制检测框、跟踪 ID、置信度
- 绘制定位点（框底边中心点）
- 绘制运动轨迹线
- 绘制系统信息（FPS、人数、帧号等）
- 保存论文展示图片

依赖：
pip install opencv-python
"""

import os
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np


# 预定义的 ID 颜色调色板（ BGR 格式）
# 使用高对比度颜色确保不同 ID 易于区分
ID_COLORS = [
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
    (128, 0, 128),    # 紫色
    (0, 128, 128),    # 青色深
    (255, 128, 0),    # 橙红色
    (255, 0, 128),    # 粉红色
    (128, 255, 0),    # 黄绿色
    (0, 255, 128),    # 青绿色
    (128, 0, 255),    # 紫蓝色
    (0, 128, 255),    # 天蓝色
]


def get_color(track_id: int) -> Tuple[int, int, int]:
    """根据 track_id 获取对应颜色"""
    return ID_COLORS[track_id % len(ID_COLORS)]


class Visualizer:
    """
    跟踪结果可视化器

    功能：
    - 绘制检测框（带 ID、置信度）
    - 绘制定位点和运动轨迹
    - 绘制系统状态信息
    - 保存关键帧用于论文展示

    Parameters
    ----------
    font_scale : float
        文字缩放比例
    thickness : int
        绘制线条粗细
    """

    def __init__(
        self,
        font_scale: float = 0.6,
        thickness: int = 2,
        info_thickness: int = 1,
    ) -> None:
        self.font_scale = font_scale
        self.thickness = thickness
        self.info_thickness = info_thickness
        self._saved_frames: List[int] = []  # 已保存的帧编号

    def draw_detection(
        self,
        frame: np.ndarray,
        track: Dict,
        show_conf: bool = True,
    ) -> np.ndarray:
        """
        在帧上绘制单个目标的检测框、ID 和置信度

        Parameters
        ----------
        frame : np.ndarray
            BGR 格式图像
        track : Dict
            跟踪结果，包含：
            - track_id: int
            - bbox: [x1, y1, x2, y2]
            - confidence: float
            - is_confirmed: bool
        show_conf : bool
            是否显示置信度

        Returns
        -------
        np.ndarray
            绘制后的图像
        """
        bbox = track["bbox"]
        track_id = track["track_id"]
        confidence = track.get("confidence", 1.0)
        color = get_color(track_id)

        x1, y1, x2, y2 = map(int, bbox)

        # 绘制边界框
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.thickness)

        # 绘制 ID 标签背景
        label = f"ID:{track_id}"
        if show_conf:
            label += f" {confidence:.2f}"

        # 计算标签尺寸
        (label_w, label_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, self.info_thickness
        )

        # 标签背景
        cv2.rectangle(
            frame,
            (x1, y1 - label_h - baseline - 5),
            (x1 + label_w, y1),
            color,
            -1,  # 填充
        )

        # 绘制标签文字
        cv2.putText(
            frame,
            label,
            (x1, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.font_scale,
            (255, 255, 255),  # 白色文字
            self.info_thickness,
            cv2.LINE_AA,
        )

        return frame

    def draw_location_point(
        self,
        frame: np.ndarray,
        track: Dict,
        point_size: int = 5,
    ) -> np.ndarray:
        """
        绘制定位点（框底边中心点）

        Parameters
        ----------
        frame : np.ndarray
            BGR 格式图像
        track : Dict
            跟踪结果
        point_size : int
            圆点半径

        Returns
        -------
        np.ndarray
            绘制后的图像
        """
        bbox = track["bbox"]
        track_id = track["track_id"]
        color = get_color(track_id)

        x1, y1, x2, y2 = map(int, bbox)
        cx = (x1 + x2) // 2  # 中心 x
        cy = y2               # 底部 y（定位点）

        # 绘制定位点
        cv2.circle(frame, (cx, cy), point_size, color, -1)  # 实心圆

        return frame

    def draw_trajectory(
        self,
        frame: np.ndarray,
        track_id: int,
        trajectory: List[Tuple[float, float, int]],
        frame_id: int,
        max_points: int = 30,
    ) -> np.ndarray:
        """
        绘制单个目标的运动轨迹

        Parameters
        ----------
        frame : np.ndarray
            BGR 格式图像
        track_id : int
            轨迹 ID
        trajectory : List[Tuple[float, float, int]]
            轨迹点列表 [(x, y, frame_id), ...]
        frame_id : int
            当前帧编号
        max_points : int
            最大绘制点数（防止轨迹过长）

        Returns
        -------
        np.ndarray
            绘制后的图像
        """
        if len(trajectory) < 2:
            return frame

        color = get_color(track_id)

        # 只绘制最近的 max_points 个点
        trajectory = trajectory[-max_points:]

        # 绘制轨迹线
        for i in range(1, len(trajectory)):
            pt1 = (int(trajectory[i - 1][0]), int(trajectory[i - 1][1]))
            pt2 = (int(trajectory[i][0]), int(trajectory[i][1]))

            # 轨迹线渐变透明度（早期点较淡）
            alpha = i / len(trajectory)
            thickness = max(1, int(self.thickness * alpha))

            cv2.line(frame, pt1, pt2, color, thickness)

        return frame

    def draw_all_trajectories(
        self,
        frame: np.ndarray,
        trajectories: Dict[int, List[Tuple[float, float, int]]],
        frame_id: int,
        active_track_ids: List[int],
    ) -> np.ndarray:
        """
        绘制所有活跃目标的运动轨迹

        Parameters
        ----------
        frame : np.ndarray
            BGR 格式图像
        trajectories : Dict[int, List[Tuple[float, float, int]]]
            所有轨迹历史 {track_id: [(x, y, frame_id), ...]}
        frame_id : int
            当前帧编号
        active_track_ids : List[int]
            当前活跃的轨迹 ID 列表

        Returns
        -------
        np.ndarray
            绘制后的图像
        """
        for track_id in active_track_ids:
            if track_id in trajectories:
                self.draw_trajectory(
                    frame, track_id, trajectories[track_id], frame_id
                )

        return frame

    def draw_info(
        self,
        frame: np.ndarray,
        info: Dict,
    ) -> np.ndarray:
        """
        绘制系统状态信息

        Parameters
        ----------
        frame : np.ndarray
            BGR 格式图像
        info : Dict
            信息字典，包含：
            - frame_id: int - 当前帧编号
            - total_frames: int - 总帧数
            - fps: float - 实时 FPS
            - person_count: int - 当前帧人数
            - active_tracks: int - 活跃轨迹数
            - detector_name: str - 检测器名称
            - tracker_name: str - 跟踪器名称

        Returns
        -------
        np.ndarray
            绘制后的图像
        """
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        # 信息面板背景
        panel_h = 120
        panel = np.zeros((panel_h, w, 3), dtype=np.uint8)
        frame = np.vstack([panel, frame])

        y_offset = 25
        x_left = 10
        x_right = w // 2

        # 左上角信息
        info_left = [
            f"Detector: {info.get('detector_name', 'YOLOv8')}",
            f"Tracker: {info.get('tracker_name', 'DeepSORT')}",
            f"Frame: {info.get('frame_id', 0)}/{info.get('total_frames', '?')}",
        ]

        # 右上角信息
        info_right = [
            f"FPS: {info.get('fps', 0):.1f}",
            f"Persons: {info.get('person_count', 0)}",
            f"Active Tracks: {info.get('active_tracks', 0)}",
        ]

        # 绘制左列信息
        for i, text in enumerate(info_left):
            y = y_offset + i * 25
            cv2.putText(frame, text, (x_left, y), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # 绘制右列信息
        for i, text in enumerate(info_right):
            y = y_offset + i * 25
            cv2.putText(frame, text, (x_right, y), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        return frame

    def draw_all(
        self,
        frame: np.ndarray,
        tracks: List[Dict],
        trajectories: Dict[int, List[Tuple[float, float, int]]],
        info: Dict,
    ) -> np.ndarray:
        """
        绘制完整可视化（检测框、轨迹、信息面板）

        Parameters
        ----------
        frame : np.ndarray
            BGR 格式图像
        tracks : List[Dict]
            当前帧跟踪结果
        trajectories : Dict[int, List[Tuple[float, float, int]]]
            所有轨迹历史
        info : Dict
            系统信息

        Returns
        -------
        np.ndarray
            绘制后的图像
        """
        # 绘制每个目标的检测框
        for track in tracks:
            frame = self.draw_detection(frame, track)

        # 绘制定位点
        for track in tracks:
            frame = self.draw_location_point(frame, track)

        # 绘制运动轨迹
        active_ids = [t["track_id"] for t in tracks]
        frame = self.draw_all_trajectories(
            frame, trajectories, info.get("frame_id", 0), active_ids
        )

        # 绘制信息面板
        frame = self.draw_info(frame, info)

        return frame

    def save_frame(
        self,
        frame: np.ndarray,
        path: str,
    ) -> None:
        """保存单帧图片"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        cv2.imwrite(path, frame)

    def auto_save_paper_frames(
        self,
        frames_data: List[Tuple[np.ndarray, int, str]],
        output_dir: str,
    ) -> List[str]:
        """
        自动保存论文展示帧

        Parameters
        ----------
        frames_data : List[Tuple[np.ndarray, int, str]]
            要保存的帧数据 [(frame, frame_id, description), ...]
        output_dir : str
            输出目录

        Returns
        -------
        List[str]
            保存的文件路径列表
        """
        os.makedirs(output_dir, exist_ok=True)
        saved_paths = []

        for frame, frame_id, desc in frames_data:
            filename = f"paper_{desc}_{frame_id:04d}.jpg"
            filepath = os.path.join(output_dir, filename)
            self.save_frame(frame, filepath)
            saved_paths.append(filepath)
            print(f"已保存论文图片: {filepath}")

        return saved_paths