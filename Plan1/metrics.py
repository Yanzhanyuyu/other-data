"""性能统计、结果导出与图表绘制模块。"""

from __future__ import annotations

import csv
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils import ensure_dir


@dataclass
class FrameMetric:
    frame_id: int
    detections: int
    active_tracks: int
    fps: float
    detection_ms: float
    tracking_ms: float


@dataclass
class MetricsRecorder:
    """记录帧级指标并生成统计结果。"""

    records: List[FrameMetric] = field(default_factory=list)
    start_time: float = 0.0
    end_time: float = 0.0
    summary: Dict[str, float] = field(default_factory=dict)

    def start(self) -> None:
        self.start_time = time.perf_counter()

    def log_frame(
        self,
        frame_id: int,
        detections: int,
        active_tracks: int,
        fps: float,
        detection_ms: float,
        tracking_ms: float,
    ) -> None:
        self.records.append(
            FrameMetric(
                frame_id=frame_id,
                detections=detections,
                active_tracks=active_tracks,
                fps=float(fps),
                detection_ms=float(detection_ms),
                tracking_ms=float(tracking_ms),
            )
        )

    def finalize(self, total_tracks: int, lost_tracks: int, id_switch_estimate: int) -> Dict[str, float]:
        self.end_time = time.perf_counter()

        total_frames = len(self.records)
        if total_frames == 0:
            self.summary = {
                "total_frames": 0,
                "avg_fps": 0.0,
                "avg_detection_ms": 0.0,
                "avg_tracking_ms": 0.0,
                "total_tracks": 0,
                "lost_tracks": 0,
                "id_switch_estimate": 0,
                "runtime_sec": 0.0,
            }
            return self.summary

        fps_list = np.array([r.fps for r in self.records], dtype=np.float32)
        det_ms_list = np.array([r.detection_ms for r in self.records], dtype=np.float32)
        trk_ms_list = np.array([r.tracking_ms for r in self.records], dtype=np.float32)

        self.summary = {
            "total_frames": float(total_frames),
            "avg_fps": float(np.mean(fps_list)),
            "avg_detection_ms": float(np.mean(det_ms_list)),
            "avg_tracking_ms": float(np.mean(trk_ms_list)),
            "total_tracks": float(total_tracks),
            "lost_tracks": float(lost_tracks),
            "id_switch_estimate": float(id_switch_estimate),
            "runtime_sec": float(self.end_time - self.start_time),
        }
        return self.summary

    def export_metrics(self, output_dir: str) -> Dict[str, str]:
        ensure_dir(output_dir)

        frame_csv_path = os.path.join(output_dir, "frame_metrics.csv")
        with open(frame_csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["frame_id", "detections", "active_tracks", "fps", "detection_ms", "tracking_ms"])
            for r in self.records:
                writer.writerow([r.frame_id, r.detections, r.active_tracks, f"{r.fps:.6f}", f"{r.detection_ms:.6f}", f"{r.tracking_ms:.6f}"])

        summary_csv_path = os.path.join(output_dir, "summary_metrics.csv")
        with open(summary_csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "value"])
            for key, val in self.summary.items():
                writer.writerow([key, f"{val:.6f}" if isinstance(val, float) else val])

        summary_txt_path = os.path.join(output_dir, "summary_metrics.txt")
        with open(summary_txt_path, "w", encoding="utf-8") as f:
            f.write("HOG+SVM+Kalman 跟踪实验统计\n")
            f.write("=" * 42 + "\n")
            f.write(f"总帧数: {int(self.summary.get('total_frames', 0))}\n")
            f.write(f"平均 FPS: {self.summary.get('avg_fps', 0.0):.3f}\n")
            f.write(f"平均单帧检测耗时(ms): {self.summary.get('avg_detection_ms', 0.0):.3f}\n")
            f.write(f"平均单帧跟踪耗时(ms): {self.summary.get('avg_tracking_ms', 0.0):.3f}\n")
            f.write(f"轨迹总数: {int(self.summary.get('total_tracks', 0))}\n")
            f.write(f"丢失轨迹数量: {int(self.summary.get('lost_tracks', 0))}\n")
            f.write(f"ID变更估计次数: {int(self.summary.get('id_switch_estimate', 0))}\n")
            f.write(f"程序总运行时间(s): {self.summary.get('runtime_sec', 0.0):.3f}\n")

        return {
            "frame_csv": frame_csv_path,
            "summary_csv": summary_csv_path,
            "summary_txt": summary_txt_path,
        }

    def plot_charts(self, charts_dir: str) -> Dict[str, str]:
        ensure_dir(charts_dir)
        if not self.records:
            return {}

        frames = [r.frame_id for r in self.records]
        detections = [r.detections for r in self.records]
        fps_values = [r.fps for r in self.records]
        det_ms = [r.detection_ms for r in self.records]
        trk_ms = [r.tracking_ms for r in self.records]

        # 图1：每帧检测人数曲线
        plt.figure(figsize=(10, 4.8))
        plt.plot(frames, detections, color="#2E8B57", linewidth=1.8)
        plt.title("Per-Frame Person Count")
        plt.xlabel("Frame")
        plt.ylabel("Detections")
        plt.grid(alpha=0.3)
        count_chart = os.path.join(charts_dir, "detections_per_frame.png")
        plt.tight_layout()
        plt.savefig(count_chart, dpi=220)
        plt.close()

        # 图2：FPS变化曲线
        plt.figure(figsize=(10, 4.8))
        plt.plot(frames, fps_values, color="#1E90FF", linewidth=1.8)
        plt.title("FPS Over Time")
        plt.xlabel("Frame")
        plt.ylabel("FPS")
        plt.grid(alpha=0.3)
        fps_chart = os.path.join(charts_dir, "fps_over_time.png")
        plt.tight_layout()
        plt.savefig(fps_chart, dpi=220)
        plt.close()

        # 图3：检测与跟踪耗时曲线
        plt.figure(figsize=(10, 4.8))
        plt.plot(frames, det_ms, color="#DC143C", linewidth=1.8, label="Detection ms")
        plt.plot(frames, trk_ms, color="#FF8C00", linewidth=1.8, label="Tracking ms")
        plt.title("Detection and Tracking Time")
        plt.xlabel("Frame")
        plt.ylabel("Time (ms)")
        plt.legend()
        plt.grid(alpha=0.3)
        time_chart = os.path.join(charts_dir, "detection_tracking_time.png")
        plt.tight_layout()
        plt.savefig(time_chart, dpi=220)
        plt.close()

        return {
            "detections_chart": count_chart,
            "fps_chart": fps_chart,
            "time_chart": time_chart,
        }
