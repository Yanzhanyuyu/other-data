# -*- coding: utf-8 -*-
"""
Statistics metrics module.
Collects detection and tracking performance data, generates statistical charts.
"""

import csv
import os
import time
from typing import List, Dict, Optional
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import config


class MetricsCollector:
    """
    Performance metrics collector.
    Collects per-frame detection and tracking performance data with chart generation.
    """

    def __init__(self, output_dir: str = config.OUTPUT_DIR):
        """
        Initialize metrics collector.

        Args:
            output_dir: Output directory path
        """
        self.output_dir = output_dir
        self.charts_dir = config.CHARTS_DIR

        # Per-frame statistics
        self.frame_data: List[Dict] = []

        # Summary statistics
        self.total_frames = 0
        self.total_detection_time = 0.0
        self.total_tracking_time = 0.0

        # Track statistics
        self.track_lengths: List[int] = []
        self.track_ids_seen: set = set()
        self.id_switches = 0

        # Real-time statistics
        self.detection_times: List[float] = []
        self.tracking_times: List[float] = []
        self.fps_history: List[float] = []
        self.person_counts: List[int] = []
        self.active_track_counts: List[int] = []

        # Frame processing timing
        self.frame_start_time = time.time()

    def record_frame(
        self,
        frame_id: int,
        detection_time: float,
        tracking_time: float,
        detection_count: int,
        track_count: int,
        tracks: List[Dict]
    ):
        """
        Record statistics for a single frame.

        Args:
            frame_id: Frame number
            detection_time: Detection time (seconds)
            tracking_time: Tracking time (seconds)
            detection_count: Number of people detected
            track_count: Number of active tracks
            tracks: Current track list
        """
        self.frame_data.append({
            'frame_id': frame_id,
            'detection_time': detection_time,
            'tracking_time': tracking_time,
            'detection_count': detection_count,
            'track_count': track_count
        })

        self.total_frames += 1
        self.total_detection_time += detection_time
        self.total_tracking_time += tracking_time

        self.detection_times.append(detection_time)
        self.tracking_times.append(tracking_time)
        self.person_counts.append(detection_count)
        self.active_track_counts.append(track_count)

        # Record track information
        for track in tracks:
            self.track_ids_seen.add(track['track_id'])
            self.track_lengths.append(track.get('age', 1))

    def calculate_fps(self) -> float:
        """Calculate current FPS"""
        if len(self.detection_times) == 0:
            return 0.0
        return 1.0 / (np.mean(self.detection_times) + 1e-6)

    def update_fps_history(self, current_fps: float):
        """Update FPS history"""
        self.fps_history.append(current_fps)

    def get_summary(self) -> Dict:
        """Get summary statistics"""
        avg_det_time = self.total_detection_time / max(1, self.total_frames)
        avg_track_time = self.total_tracking_time / max(1, self.total_frames)
        total_time = self.total_detection_time + self.total_tracking_time
        avg_fps = self.total_frames / total_time if total_time > 0 else 0

        return {
            'total_frames': self.total_frames,
            'avg_detection_time_ms': avg_det_time * 1000,
            'avg_tracking_time_ms': avg_track_time * 1000,
            'avg_total_time_ms': (avg_det_time + avg_track_time) * 1000,
            'avg_fps': avg_fps,
            'unique_track_ids': len(self.track_ids_seen),
            'max_concurrent_tracks': max(self.active_track_counts) if self.active_track_counts else 0,
            'avg_concurrent_tracks': np.mean(self.active_track_counts) if self.active_track_counts else 0,
            'avg_track_length': np.mean(self.track_lengths) if self.track_lengths else 0,
            'total_track_switches': self.id_switches
        }

    def save_to_csv(self) -> str:
        """
        Save statistics to CSV file.

        Returns:
            CSV file path
        """
        csv_path = os.path.join(self.output_dir, 'statistics.csv')

        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)

            # Write summary
            summary = self.get_summary()
            writer.writerow(['Performance Statistics Summary'])
            writer.writerow(['Metric', 'Value'])
            writer.writerow(['Total Frames', summary['total_frames']])
            writer.writerow(['Avg Detection Time (ms)', f"{summary['avg_detection_time_ms']:.2f}"])
            writer.writerow(['Avg Tracking Time (ms)', f"{summary['avg_tracking_time_ms']:.2f}"])
            writer.writerow(['Avg Total Time (ms)', f"{summary['avg_total_time_ms']:.2f}"])
            writer.writerow(['Avg FPS', f"{summary['avg_fps']:.2f}"])
            writer.writerow(['Unique Track IDs', summary['unique_track_ids']])
            writer.writerow(['Max Concurrent Tracks', summary['max_concurrent_tracks']])
            writer.writerow(['Avg Concurrent Tracks', f"{summary['avg_concurrent_tracks']:.2f}"])
            writer.writerow(['Avg Track Length', f"{summary['avg_track_length']:.2f}"])
            writer.writerow(['Track Switches', summary['total_track_switches']])
            writer.writerow([])

            # Write per-frame data
            writer.writerow(['Per-Frame Data'])
            writer.writerow(['Frame', 'Detection Time (ms)', 'Tracking Time (ms)', 'Detection Count', 'Active Tracks'])

            for data in self.frame_data:
                writer.writerow([
                    data['frame_id'],
                    f"{data['detection_time'] * 1000:.2f}",
                    f"{data['tracking_time'] * 1000:.2f}",
                    data['detection_count'],
                    data['track_count']
                ])

        print(f"[Metrics] Statistics saved: {csv_path}")
        return csv_path

    def generate_charts(self):
        """Generate performance statistics charts"""
        os.makedirs(self.charts_dir, exist_ok=True)

        frames = list(range(1, self.total_frames + 1))

        # 1. FPS curve
        self._plot_fps_curve(frames)

        # 2. Person count curve
        self._plot_person_count_curve(frames)

        # 3. Detection and tracking time curves
        self._plot_time_curves(frames)

        # 4. Active track count curve
        self._plot_track_count_curve(frames)

        print(f"[Charts] Charts saved to: {self.charts_dir}")

    def _plot_fps_curve(self, frames: List[int]):
        """Plot FPS curve"""
        plt.figure(figsize=(12, 4))

        if len(frames) <= 300:
            plt.plot(frames, self.fps_history, 'b-', linewidth=1)
        else:
            step = len(frames) // 300
            sampled_frames = frames[::step]
            sampled_fps = self.fps_history[::step]
            plt.plot(sampled_frames, sampled_fps, 'b-', linewidth=1)

        avg_fps = np.mean(self.fps_history) if self.fps_history else 0
        plt.axhline(y=avg_fps, color='r', linestyle='--', label=f'Average: {avg_fps:.1f} FPS')

        plt.xlabel('Frame', fontsize=11)
        plt.ylabel('FPS', fontsize=11)
        plt.title('Frame Rate (FPS) Over Time', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.charts_dir, 'fps_curve.png'), dpi=150)
        plt.close()

    def _plot_person_count_curve(self, frames: List[int]):
        """Plot person count curve"""
        plt.figure(figsize=(12, 4))

        if len(frames) <= 300:
            plt.plot(frames, self.person_counts, 'g-', linewidth=1)
        else:
            step = len(frames) // 300
            sampled_frames = frames[::step]
            sampled_counts = self.person_counts[::step]
            plt.plot(sampled_frames, sampled_counts, 'g-', linewidth=1)

        avg_count = np.mean(self.person_counts) if self.person_counts else 0
        plt.axhline(y=avg_count, color='r', linestyle='--', label=f'Average: {avg_count:.1f}')

        plt.xlabel('Frame', fontsize=11)
        plt.ylabel('Person Count', fontsize=11)
        plt.title('Number of People Per Frame', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.charts_dir, 'person_count.png'), dpi=150)
        plt.close()

    def _plot_time_curves(self, frames: List[int]):
        """Plot detection and tracking time curves"""
        plt.figure(figsize=(12, 4))

        det_times_ms = [t * 1000 for t in self.detection_times]
        track_times_ms = [t * 1000 for t in self.tracking_times]

        if len(frames) <= 300:
            plt.plot(frames, det_times_ms, 'b-', label='Detection', linewidth=1, alpha=0.8)
            plt.plot(frames, track_times_ms, 'r-', label='Tracking', linewidth=1, alpha=0.8)
        else:
            step = len(frames) // 300
            sampled_frames = frames[::step]
            sampled_det = det_times_ms[::step]
            sampled_track = track_times_ms[::step]
            plt.plot(sampled_frames, sampled_det, 'b-', label='Detection', linewidth=1, alpha=0.8)
            plt.plot(sampled_frames, sampled_track, 'r-', label='Tracking', linewidth=1, alpha=0.8)

        avg_det = np.mean(det_times_ms) if det_times_ms else 0
        avg_track = np.mean(track_times_ms) if track_times_ms else 0
        plt.axhline(y=avg_det, color='b', linestyle='--', alpha=0.5)
        plt.axhline(y=avg_track, color='r', linestyle='--', alpha=0.5)

        plt.xlabel('Frame', fontsize=11)
        plt.ylabel('Time (ms)', fontsize=11)
        plt.title('Detection and Tracking Time Per Frame', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.charts_dir, 'time_curves.png'), dpi=150)
        plt.close()

    def _plot_track_count_curve(self, frames: List[int]):
        """Plot active track count curve"""
        plt.figure(figsize=(12, 4))

        if len(frames) <= 300:
            plt.plot(frames, self.active_track_counts, 'm-', linewidth=1)
        else:
            step = len(frames) // 300
            sampled_frames = frames[::step]
            sampled_tracks = self.active_track_counts[::step]
            plt.plot(sampled_frames, sampled_tracks, 'm-', linewidth=1)

        avg_tracks = np.mean(self.active_track_counts) if self.active_track_counts else 0
        max_tracks = max(self.active_track_counts) if self.active_track_counts else 0
        plt.axhline(y=avg_tracks, color='r', linestyle='--', label=f'Average: {avg_tracks:.1f}')
        plt.axhline(y=max_tracks, color='g', linestyle=':', label=f'Max: {max_tracks}')

        plt.xlabel('Frame', fontsize=11)
        plt.ylabel('Active Tracks', fontsize=11)
        plt.title('Number of Active Tracks Over Time', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.charts_dir, 'track_count.png'), dpi=150)
        plt.close()

    def get_table_data(self) -> str:
        """
        Generate performance statistics table (for paper).

        Returns:
            Formatted table string
        """
        summary = self.get_summary()

        table = f"""
============================================================
           YOLOv11 + BoT-SORT Performance Statistics
============================================================
  Total Frames                  |  {summary['total_frames']}
  Avg Detection Time            |  {summary['avg_detection_time_ms']:.2f} ms
  Avg Tracking Time             |  {summary['avg_tracking_time_ms']:.2f} ms
  Avg Processing Time           |  {summary['avg_total_time_ms']:.2f} ms
  Avg FPS                       |  {summary['avg_fps']:.2f}
  Unique Track IDs              |  {summary['unique_track_ids']}
  Max Concurrent Tracks         |  {summary['max_concurrent_tracks']}
  Avg Concurrent Tracks         |  {summary['avg_concurrent_tracks']:.2f}
  Avg Track Length              |  {summary['avg_track_length']:.2f} frames
  Track Switches                |  {summary['total_track_switches']}
============================================================
"""
        return table