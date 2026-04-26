"""
可视化模块
负责绘制检测框、跟踪ID、轨迹线和统计信息
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import config


class Visualizer:
    """
    结果可视化类
    在视频帧上叠加检测框、跟踪ID、轨迹信息和统计面板
    """

    def __init__(self, cfg: Dict = None):
        """
        初始化可视化器

        Args:
            cfg: 可视化配置
        """
        self.cfg = cfg if cfg is not None else config.VISUALIZATION_CONFIG

        self.box_thickness = self.cfg.get("box_thickness", 2)
        self.font_scale = self.cfg.get("font_scale", 0.6)
        self.font_thickness = self.cfg.get("font_thickness", 1)
        self.trail_length = self.cfg.get("trail_length", 30)
        self.colors = self.cfg.get("colors", [])
        self.info_panel_bg = self.cfg.get("info_panel_bg", (50, 50, 50, 180))
        self.text_color = self.cfg.get("text_color", (255, 255, 255))

        # 预定义调色板
        if not self.colors:
            self.colors = self._generate_color_palette(50)

        # 字体
        self.font = cv2.FONT_HERSHEY_SIMPLEX

        # 截图计数
        self.screenshot_count = 0

    def _generate_color_palette(self, n: int) -> List[Tuple[int, int, int]]:
        """生成调色板"""
        colors = []
        for i in range(n):
            hue = int(180 * i / n)
            color = cv2.cvtColor(
                np.uint8([[[hue, 255, 255]]]),
                cv2.COLOR_HSV2BGR
            )[0][0]
            colors.append(tuple(map(int, color)))
        return colors

    def get_color(self, track_id: int) -> Tuple[int, int, int]:
        """根据track_id获取颜色"""
        return self.colors[track_id % len(self.colors)]

    def draw_frame(
        self,
        frame: np.ndarray,
        detections: List[Dict],
        tracks: List[Dict],
        frame_id: int,
        fps: float,
        show_info: bool = True
    ) -> np.ndarray:
        """
        绘制完整的结果画面

        Args:
            frame: 原始帧
            detections: 检测结果
            tracks: 跟踪结果
            frame_id: 帧编号
            fps: 当前FPS
            show_info: 是否显示信息面板

        Returns:
            绘制完成的帧
        """
        result = frame.copy()

        # 绘制检测框
        for det in detections:
            self._draw_detection_box(result, det)

        # 绘制跟踪轨迹线
        for track in tracks:
            self._draw_track_trail(result, track)

        # 绘制跟踪框和ID
        for track in tracks:
            self._draw_track_box(result, track)

        # 绘制定位点（底边中心）
        for track in tracks:
            self._draw_position_point(result, track)

        # 显示统计信息
        if show_info:
            self._draw_info_panel(result, frame_id, fps, len(tracks), len(detections))

        return result

    def _draw_detection_box(self, frame: np.ndarray, detection: Dict):
        """绘制检测框（无跟踪ID时使用）"""
        x1, y1, x2, y2 = map(int, detection['bbox'])
        conf = detection['confidence']

        # 绘制边界框
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), self.box_thickness)

        # 绘制标签
        label = f"Conf: {conf:.2f}"
        self._draw_label(frame, (x1, y1), label, (0, 255, 0))

    def _draw_track_box(self, frame: np.ndarray, track: Dict):
        """绘制跟踪框和ID标签"""
        x1, y1, x2, y2 = map(int, track['bbox'])
        track_id = track['track_id']
        conf = track['confidence']

        color = self.get_color(track_id)

        # 绘制边界框
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.box_thickness)

        # 绘制标签背景
        label = f"ID:{track_id} {conf:.2f}"
        label_size = cv2.getTextSize(label, self.font, self.font_scale, self.font_thickness)[0]

        bg_y1 = max(y1 - label_size[1] - 10, 0)
        cv2.rectangle(frame, (x1, bg_y1), (x1 + label_size[0] + 10, y1), color, -1)

        # 绘制标签文字
        cv2.putText(
            frame, label,
            (x1 + 5, y1 - 5),
            self.font, self.font_scale, (255, 255, 255),
            self.font_thickness, cv2.LINE_AA
        )

    def _draw_track_trail(self, frame: np.ndarray, track: Dict):
        """绘制历史轨迹线"""
        trail = track.get('trail', [])
        if len(trail) < 2:
            return

        track_id = track['track_id']
        color = self.get_color(track_id)

        # 绘制轨迹线
        for i in range(1, len(trail)):
            pt1 = (int(trail[i-1][0]), int(trail[i-1][1]))
            pt2 = (int(trail[i][0]), int(trail[i][1]))

            # 渐变透明度
            alpha = i / len(trail)
            thickness = max(1, int(2 * alpha))

            cv2.line(frame, pt1, pt2, color, thickness)

    def _draw_position_point(self, frame: np.ndarray, track: Dict):
        """绘制定位点（脚底中心点）"""
        bottom_center = track.get('bottom_center', [])
        if not bottom_center:
            return

        x, y = int(bottom_center[0]), int(bottom_center[1])
        track_id = track['track_id']
        color = self.get_color(track_id)

        # 绘制圆点
        cv2.circle(frame, (x, y), 5, color, -1)
        cv2.circle(frame, (x, y), 5, (255, 255, 255), 1)

    def _draw_label(self, frame: np.ndarray, position: Tuple[int, int], text: str, color: Tuple[int, int, int]):
        """绘制文本标签"""
        x, y = position
        cv2.putText(
            frame, text,
            (x, y - 5),
            self.font, self.font_scale, color,
            self.font_thickness, cv2.LINE_AA
        )

    def _draw_info_panel(self, frame: np.ndarray, frame_id: int, fps: float, track_count: int, det_count: int):
        """绘制信息面板"""
        h, w = frame.shape[:2]

        # 面板配置
        panel_width = 320
        panel_height = 180
        panel_x = 10
        panel_y = 10

        # 绘制半透明背景
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y),
                      (panel_x + panel_width, panel_y + panel_height),
                      (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # 边框
        cv2.rectangle(frame, (panel_x, panel_y),
                      (panel_x + panel_width, panel_y + panel_height),
                      (100, 100, 100), 1)

        # 系统标题
        cv2.putText(
            frame,
            "YOLOv11 + BoT-SORT Tracking System",
            (panel_x + 10, panel_y + 25),
            self.font, 0.5, (0, 255, 255), 1, cv2.LINE_AA
        )

        cv2.line(frame, (panel_x + 5, panel_y + 32),
                 (panel_x + panel_width - 5, panel_y + 32),
                 (100, 100, 100), 1)

        # 检测器信息
        y_offset = panel_y + 55
        info_lines = [
            f"Detector: YOLOv11",
            f"Tracker: BoT-SORT",
            f"─────────────────────────────────",
            f"Frame: {frame_id}",
            f"FPS: {fps:.1f}",
            f"Detections: {det_count}",
            f"Active Tracks: {track_count}"
        ]

        for i, line in enumerate(info_lines):
            color = self.text_color
            if "───" in line:
                color = (100, 100, 100)
            cv2.putText(
                frame,
                line,
                (panel_x + 15, y_offset + i * 18),
                self.font, 0.4, color, 1, cv2.LINE_AA
            )

    def draw_detections_only(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """仅绘制检测结果"""
        result = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = map(int, det['bbox'])
            conf = det['confidence']

            cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"person {conf:.2f}"
            label_size = cv2.getTextSize(label, self.font, self.font_scale, self.font_thickness)[0]
            cv2.rectangle(result, (x1, y1 - label_size[1] - 10),
                         (x1 + label_size[0] + 10, y1), (0, 255, 0), -1)
            cv2.putText(result, label, (x1 + 5, y1 - 5),
                       self.font, self.font_scale, (255, 255, 255),
                       self.font_thickness, cv2.LINE_AA)
        return result

    def save_screenshot(self, frame: np.ndarray, scene_type: str, output_dir: str):
        """
        保存场景截图

        Args:
            frame: 待保存的帧
            scene_type: 场景类型
            output_dir: 输出目录
        """
        filename = f"{scene_type}_{self.screenshot_count:04d}.jpg"
        filepath = f"{output_dir}/{filename}"
        cv2.imwrite(filepath, frame)
        self.screenshot_count += 1
        print(f"[Screenshot] 已保存: {filepath}")
        return filepath

    def draw_scene_label(self, frame: np.ndarray, label: str):
        """在帧上绘制场景标签"""
        h, w = frame.shape[:2]

        # 标签位置：顶部居中
        text_size = cv2.getTextSize(label, self.font, 0.8, 2)[0]
        x = (w - text_size[0]) // 2
        y = 50

        # 背景
        cv2.rectangle(frame, (x - 10, y - text_size[1] - 10),
                     (x + text_size[0] + 10, y + 10),
                     (0, 0, 0), -1)
        cv2.addWeighted(frame, 0.7, frame, 0.3, 0, frame)

        # 文字
        cv2.putText(frame, label, (x, y),
                   self.font, 0.8, (255, 255, 0), 2, cv2.LINE_AA)

        return frame