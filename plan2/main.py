"""
YOLOv8 + DeepSORT 人物检测与跟踪系统 - 主程序
"""

import argparse
import os
import sys
import time
from typing import List, Dict, Tuple

import cv2
import numpy as np

from config import (
    INPUT_VIDEO, OUTPUT_DIR, OUTPUT_VIDEO, CHARTS_DIR,
    PAPER_FRAMES_DIR, YOLOV8_CONFIG, DEEPSORT_CONFIG,
    VISUALIZE_CONFIG, METRICS_CONFIG, SYSTEM_INFO,
)
from detector.detector_yolov8 import YOLOv8Detector
from tracker.tracker_deepsort import DeepSORTTrackerWrapper
from utils.visualize import Visualizer
from utils.metrics import MetricsCollector


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="YOLOv8 + DeepSORT 人物检测与跟踪系统")
    parser.add_argument("--video", "-v", type=str, default=INPUT_VIDEO, help="输入视频路径")
    parser.add_argument("--output", "-o", type=str, default=OUTPUT_VIDEO, help="输出视频路径")
    parser.add_argument("--model", "-m", type=str, default=YOLOV8_CONFIG["model_name"], help="YOLOv8 模型名称")
    parser.add_argument("--conf", type=float, default=YOLOV8_CONFIG["conf_threshold"], help="置信度阈值")
    parser.add_argument("--imgsz", type=int, default=YOLOV8_CONFIG["imgsz"], help="输入图像尺寸")
    parser.add_argument("--device", type=str, default=YOLOV8_CONFIG["device"], help="推理设备")
    parser.add_argument("--max-age", type=int, default=DEEPSORT_CONFIG["max_age"], help="轨迹最大存活帧数")
    parser.add_argument("--save-video", action="store_true", default=True, help="保存结果视频")
    parser.add_argument("--skip-frames", type=int, default=0, help="跳过帧数")
    return parser.parse_args()


def create_sample_video(video_path: str, duration_sec: int = 10, fps: int = 30):
    """当输入视频不存在时，创建示例测试视频"""
    os.makedirs(os.path.dirname(video_path), exist_ok=True)
    width, height = 1280, 720
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
    np.random.seed(42)
    num_persons = 5
    persons = []
    for i in range(num_persons):
        persons.append({
            "x": np.random.randint(100, width - 100),
            "y": np.random.randint(300, height - 100),
            "vx": np.random.randint(-5, 5),
            "vy": np.random.randint(-3, 3),
            "w": np.random.randint(40, 80),
            "h": np.random.randint(100, 200),
        })
    total_frames = duration_sec * fps
    for frame_idx in range(total_frames):
        frame = np.ones((height, width, 3), dtype=np.uint8) * 200
        for p in persons:
            p["x"] += p["vx"]
            p["y"] += p["vy"]
            if p["x"] < 0 or p["x"] > width - p["w"]:
                p["vx"] = -p["vx"]
            if p["y"] < 0 or p["y"] > height - p["h"]:
                p["vy"] = -p["vy"]
            x1, y1 = int(p["x"]), int(p["y"])
            x2, y2 = int(p["x"] + p["w"]), int(p["y"] + p["h"])
            color = (np.random.randint(50, 150), np.random.randint(100, 200), np.random.randint(150, 250))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
            head_y = y1 - 20
            cv2.circle(frame, (int(p["x"] + p["w"] / 2), head_y), 15, color, -1)
        writer.write(frame)
    writer.release()
    print(f"已生成示例视频: {video_path}")


def process_video(
    video_path: str,
    output_path: str,
    detector: YOLOv8Detector,
    tracker: DeepSORTTrackerWrapper,
    visualizer: Visualizer,
    metrics: MetricsCollector,
    save_video: bool = True,
    skip_frames: int = 0,
) -> Tuple[bool, Dict]:
    """处理视频主循环"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"错误: 无法打开视频 {video_path}")
        return False, {}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"\n{'='*60}")
    print(f"视频信息: {total_frames} 帧, {fps:.2f} FPS, {width}x{height}")
    print(f"{'='*60}\n")

    writer = None
    if save_video:
        # 安全地创建输出目录
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        # 使用 mp4v codec，兼容性最好
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height + 120))

    # 确保论文图片目录存在
    os.makedirs(PAPER_FRAMES_DIR, exist_ok=True)

    paper_frames: List = []
    frame_idx = 0
    last_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if skip_frames > 0:
                skip_frames -= 1
                frame_idx += 1
                continue

            frame_idx += 1

            detection_start = time.time()
            detections = detector.detect(frame)
            detection_time = (time.time() - detection_start) * 1000

            tracking_start = time.time()
            tracks = tracker.update(detections, frame, frame_idx)
            tracking_time = (time.time() - tracking_start) * 1000

            current_time = time.time()
            frame_fps = 1.0 / (current_time - last_time + 1e-6)
            last_time = current_time

            metrics.update(
                frame_id=frame_idx,
                detections=detections,
                tracks=tracks,
                detection_time_ms=detection_time,
                tracking_time_ms=tracking_time,
                fps=frame_fps,
            )

            trajectories = tracker.get_all_trajectories()
            info = {
                "frame_id": frame_idx,
                "total_frames": total_frames,
                "fps": frame_fps,
                "person_count": len(detections),
                "active_tracks": len(tracks),
                "detector_name": SYSTEM_INFO["detector_name"],
                "tracker_name": SYSTEM_INFO["tracker_name"],
            }

            annotated_frame = visualizer.draw_all(frame, tracks, trajectories, info)

            if writer:
                writer.write(annotated_frame)

            # 论文展示帧 - 直接保存到文件，不在内存中累积
            if len(tracks) >= 3 and len(paper_frames) == 0:
                cv2.imwrite(os.path.join(PAPER_FRAMES_DIR, f"paper_multi_person_{frame_idx:04d}.jpg"), annotated_frame)
                paper_frames.append(True)  # 标记已保存
            elif len(tracks) >= 2 and frame_idx > total_frames // 3 and len(paper_frames) == 1:
                cv2.imwrite(os.path.join(PAPER_FRAMES_DIR, f"paper_scale_variation_{frame_idx:04d}.jpg"), annotated_frame)
                paper_frames.append(True)
            elif frame_idx > total_frames * 2 // 3 and len(tracks) >= 2 and len(paper_frames) == 2:
                cv2.imwrite(os.path.join(PAPER_FRAMES_DIR, f"paper_occlusion_{frame_idx:04d}.jpg"), annotated_frame)
                paper_frames.append(True)

            if frame_idx % 100 == 0:
                tracker._trajectory_cache = {k: v[-200:] for k, v in tracker._trajectory_cache.items() if v}

            if frame_idx % 10 == 0:
                print(
                    f"进度: {frame_idx}/{total_frames} | "
                    f"FPS: {frame_fps:.1f} | "
                    f"检测: {len(detections)} | "
                    f"跟踪: {len(tracks)}",
                    flush=True
                )

    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        cap.release()
        if writer:
            writer.release()

        summary = metrics.get_summary()
        print(f"\n{'='*60}")
        print("性能统计摘要")
        print(f"{'='*60}")
        print(f"总帧数: {summary['total_frames']}")
        print(f"平均 FPS: {summary['avg_fps']:.2f}")
        print(f"平均检测耗时: {summary['avg_detection_time_ms']:.2f} ms")
        print(f"平均跟踪耗时: {summary['avg_tracking_time_ms']:.2f} ms")
        print(f"唯一轨迹数: {summary['total_unique_tracks']}")
        print(f"最长跟踪持续: {summary['max_track_duration']} 帧")
        print(f"{'='*60}\n")

        return True, summary


def main():
    """主函数"""
    args = parse_args()

    os.makedirs(os.path.dirname(args.video) if os.path.dirname(args.video) else "input", exist_ok=True)
    # 安全地创建输出目录 - 不要覆盖 result.mp4 文件
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(args.video):
        print(f"视频文件不存在: {args.video}")
        print("正在生成示例测试视频...")
        create_sample_video(args.video, duration_sec=15)

    print("初始化 YOLOv8 检测器...")
    detector = YOLOv8Detector(
        model_name=args.model,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
    )

    print("初始化 DeepSORT 跟踪器...")
    tracker = DeepSORTTrackerWrapper(
        max_age=args.max_age,
        n_init=DEEPSORT_CONFIG["n_init"],
        max_cosine_distance=DEEPSORT_CONFIG["max_cosine_distance"],
        max_iou_distance=DEEPSORT_CONFIG["max_iou_distance"],
        nn_budget=DEEPSORT_CONFIG["nn_budget"],
    )

    print("初始化可视化器...")
    visualizer = Visualizer(
        font_scale=VISUALIZE_CONFIG["font_scale"],
        thickness=VISUALIZE_CONFIG["box_thickness"],
    )

    print("初始化性能统计器...")
    metrics = MetricsCollector(output_dir=OUTPUT_DIR)

    print(f"\n开始处理视频: {args.video}")
    success, summary = process_video(
        video_path=args.video,
        output_path=args.output,
        detector=detector,
        tracker=tracker,
        visualizer=visualizer,
        metrics=metrics,
        save_video=args.save_video,
        skip_frames=args.skip_frames,
    )

    if success:
        if METRICS_CONFIG["save_csv"]:
            metrics.save_to_csv()
        if METRICS_CONFIG["save_charts"]:
            metrics.plot_charts()
        if METRICS_CONFIG["save_report"]:
            metrics.generate_summary_report(os.path.join(OUTPUT_DIR, "performance_report.txt"))
        print(f"\n处理完成!")
        print(f"结果视频: {args.output}")
        print(f"图表目录: {CHARTS_DIR}")
        print(f"论文图片: {PAPER_FRAMES_DIR}")
    else:
        print("处理失败!")
        sys.exit(1)


if __name__ == "__main__":
    main()