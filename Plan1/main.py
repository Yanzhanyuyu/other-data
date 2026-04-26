"""HOG + SVM + Kalman Filter 人物检测与跟踪系统主程序。"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import cv2

from detector import HOGPersonDetector
from metrics import MetricsRecorder
from tracker import MultiObjectTracker
from utils import ensure_dir
from visualize import ScreenshotManager, draw_tracking_overlay


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="传统方法人物检测与跟踪定位系统")
    parser.add_argument("--input", type=str, default="input/test_video.mp4", help="输入视频路径")
    parser.add_argument("--output-dir", type=str, default="output/hog_svm_kalman", help="输出目录")
    parser.add_argument("--result-name", type=str, default="result.avi", help="结果视频文件名")
    parser.add_argument(
        "--video-format",
        type=str,
        default="auto",
        choices=["auto", "avi", "mp4"],
        help="输出视频容器格式，auto 表示自动选择并回退。",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="最多处理帧数，0 表示处理完整视频。",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=100,
        help="每隔多少帧打印一次进度日志。",
    )

    parser.add_argument("--hit-threshold", type=float, default=0.0, help="HOG hitThreshold")
    parser.add_argument("--score-threshold", type=float, default=0.0, help="检测分数阈值")
    parser.add_argument("--nms-threshold", type=float, default=0.35, help="NMS 阈值")
    parser.add_argument("--min-box-area", type=int, default=2500, help="最小框面积")

    parser.add_argument("--match-distance", type=float, default=90.0, help="数据关联距离阈值")
    parser.add_argument("--max-missed", type=int, default=18, help="轨迹最大丢失帧数")
    parser.add_argument("--trace-length", type=int, default=60, help="轨迹历史长度")
    return parser


def _append_warning(base: Optional[str], new_msg: str) -> str:
    if base:
        return f"{base}; {new_msg}"
    return new_msg


def build_video_writer(
    output_dir: str,
    result_name: str,
    fps: float,
    frame_size: Tuple[int, int],
    format_hint: str = "auto",
) -> Tuple[cv2.VideoWriter, str, str]:
    """创建视频写入器，并自动回退到更通用编码器组合。"""
    safe_name = result_name.strip() if result_name.strip() else "result.avi"
    root, ext = os.path.splitext(safe_name)
    root = root if root else "result"
    ext = ext.lower()

    if format_hint == "avi":
        ext = ".avi"
    elif format_hint == "mp4":
        ext = ".mp4"
    elif ext not in (".avi", ".mp4"):
        ext = ".avi"

    requested_path = os.path.join(output_dir, f"{root}{ext}")
    candidates: List[Tuple[str, str]] = []

    if ext == ".mp4":
        candidates.extend(
            [
                ("mp4v", requested_path),
                ("avc1", requested_path),
                ("H264", requested_path),
                ("XVID", os.path.join(output_dir, f"{root}.avi")),
                ("MJPG", os.path.join(output_dir, f"{root}.avi")),
            ]
        )
    else:
        candidates.extend(
            [
                ("XVID", requested_path),
                ("MJPG", requested_path),
                ("DIVX", requested_path),
                ("mp4v", os.path.join(output_dir, f"{root}.mp4")),
            ]
        )

    tried: List[str] = []
    for codec, path in candidates:
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, frame_size)
        if writer.isOpened():
            return writer, path, codec
        writer.release()
        tried.append(f"{codec}@{os.path.basename(path)}")

    tried_text = ", ".join(tried)
    raise RuntimeError(f"无法创建输出视频，已尝试编码器组合: {tried_text}")


def generate_paper_analysis(summary: Dict[str, float], output_path: str) -> str:
    total_frames = int(summary.get("total_frames", 0))
    avg_fps = summary.get("avg_fps", 0.0)
    avg_det_ms = summary.get("avg_detection_ms", 0.0)
    avg_trk_ms = summary.get("avg_tracking_ms", 0.0)
    total_tracks = int(summary.get("total_tracks", 0))
    lost_tracks = int(summary.get("lost_tracks", 0))
    id_switch = int(summary.get("id_switch_estimate", 0))
    runtime_sec = summary.get("runtime_sec", 0.0)

    text = f"""# 实验结果与分析

本研究采用基于传统视觉方法的人物检测与跟踪定位方案，检测端使用 OpenCV 内置 HOG 特征与线性 SVM 分类器完成人体目标搜索。该方法通过多尺度滑动窗口在图像金字塔上逐区域提取梯度方向直方图特征，并利用训练好的分类器判断窗口是否为行人区域；随后结合非极大值抑制剔除重叠冗余框，从而获得较为稳定的人物检测结果。

在目标跟踪与定位环节，系统以 Kalman Filter 构建目标状态模型，将目标中心点位置与速度作为隐状态进行递推估计。每帧先由状态方程进行先验预测，再通过检测观测进行后验校正，并采用欧式距离完成检测框与历史轨迹的数据关联，从而实现多目标连续编号与轨迹维护。对于短时遮挡或漏检情况，系统允许轨迹在限定帧数内保留，以降低目标瞬时消失造成的轨迹中断问题。

从实验结果可观察到，系统能够在大多数常规场景下同时给出人物边界框、目标 ID、中心点坐标及历史运动轨迹，且同一目标在时序上保持了较好的颜色一致性与编号稳定性。输出视频还叠加了帧号、检测人数、实时 FPS 以及检测/跟踪耗时，满足论文可视化展示与过程复核需求。代表性截图覆盖了单人场景、多人场景以及遮挡或快速运动场景，能够反映传统方案在不同复杂度条件下的表现差异。

本次实验共处理 {total_frames} 帧，平均处理帧率为 {avg_fps:.2f} FPS，平均单帧检测耗时为 {avg_det_ms:.2f} ms，平均单帧跟踪耗时为 {avg_trk_ms:.2f} ms，累计形成轨迹 {total_tracks} 条，轨迹丢失约 {lost_tracks} 次，ID 变更估计约 {id_switch} 次，程序总运行时间约 {runtime_sec:.2f} s。总体而言，该方案在无 GPU 条件下具备可运行性与可复现性，适合资源受限环境中的基础研究与教学演示。

从方法特性看，传统 HOG+SVM+Kalman 方案具有以下优势：实现流程清晰、工程复杂度低、参数含义明确、可解释性强，且无需深度学习模型训练与高性能显卡即可完成端到端人物检测和轨迹定位。与此同时，其局限性也较为明显：HOG 滑窗检测计算量较大，导致实时性受限；在光照剧烈变化、目标尺度变化显著或遮挡频繁的场景中，检测稳定性下降；在高密度多目标复杂场景下，基于简单距离匹配的数据关联容易出现轨迹漂移、ID 交换及鲁棒性不足等问题。后续可通过改进特征表达、优化匹配策略或引入更强观测模型进一步提升系统性能。
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)
    return text


def save_manifest(
    output_dir: str,
    input_video: str,
    result_video: str,
    video_codec: str,
    screenshots: Dict[str, str],
    metrics_files: Dict[str, str],
    chart_files: Dict[str, str],
    analysis_file: str,
    summary: Dict[str, float],
    run_warning: Optional[str] = None,
) -> str:
    manifest = {
        "input_video": input_video,
        "result_video": result_video,
        "video_codec": video_codec,
        "screenshots": screenshots,
        "metrics_files": metrics_files,
        "chart_files": chart_files,
        "analysis_file": analysis_file,
        "summary": summary,
    }

    if run_warning:
        manifest["run_warning"] = run_warning

    path = os.path.join(output_dir, "output_manifest.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return path


def run_pipeline(args: argparse.Namespace) -> Dict[str, object]:
    input_path = os.path.normpath(args.input)
    output_dir = os.path.normpath(args.output_dir)
    charts_dir = os.path.join(output_dir, "charts")
    shots_dir = os.path.join(output_dir, "screenshots")
    ensure_dir(output_dir)
    ensure_dir(charts_dir)
    ensure_dir(shots_dir)

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"未找到输入视频: {input_path}")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开输入视频: {input_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps <= 1e-6:
        src_fps = 25.0

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if frame_width <= 0 or frame_height <= 0:
        raise RuntimeError("无法读取视频分辨率，请检查输入视频是否损坏。")

    writer, result_video_path, selected_codec = build_video_writer(
        output_dir=output_dir,
        result_name=args.result_name,
        fps=src_fps,
        frame_size=(frame_width, frame_height),
        format_hint=args.video_format,
    )
    print(f"视频输出: {result_video_path} | 编码器: {selected_codec}")

    detector = HOGPersonDetector(
        hit_threshold=args.hit_threshold,
        score_threshold=args.score_threshold,
        nms_threshold=args.nms_threshold,
        min_box_area=args.min_box_area,
    )
    tracker = MultiObjectTracker(
        max_missed=args.max_missed,
        match_distance_threshold=args.match_distance,
        max_trace_length=args.trace_length,
    )

    metrics = MetricsRecorder()
    metrics.start()
    screenshot_manager = ScreenshotManager(shots_dir)

    frame_idx = 0
    last_vis_frame = None
    run_warning: Optional[str] = None

    try:
        while True:
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break

            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1
            frame_start = time.perf_counter()

            boxes, _, det_ms = detector.detect(frame)

            trk_start = time.perf_counter()
            tracks = tracker.update(boxes)
            trk_ms = (time.perf_counter() - trk_start) * 1000.0

            frame_elapsed = time.perf_counter() - frame_start
            fps = 1.0 / frame_elapsed if frame_elapsed > 1e-9 else 0.0

            vis_frame = draw_tracking_overlay(
                frame=frame,
                tracks=tracks,
                frame_idx=frame_idx,
                detect_count=len(boxes),
                fps=fps,
                detect_ms=det_ms,
                track_ms=trk_ms,
            )

            writer.write(vis_frame)
            screenshot_manager.try_save(vis_frame, tracks, frame_idx)

            metrics.log_frame(
                frame_id=frame_idx,
                detections=len(boxes),
                active_tracks=len(tracks),
                fps=fps,
                detection_ms=det_ms,
                tracking_ms=trk_ms,
            )

            last_vis_frame = vis_frame

            if args.log_interval > 0 and frame_idx % args.log_interval == 0:
                print(
                    f"处理中: frame={frame_idx}, det={len(boxes)}, tracks={len(tracks)}, "
                    f"fps={fps:.2f}, det_ms={det_ms:.2f}, trk_ms={trk_ms:.2f}"
                )
    except KeyboardInterrupt:
        run_warning = _append_warning(run_warning, "处理被用户中断，已导出当前已处理部分结果")
        print(run_warning)
    except Exception as exc:
        run_warning = _append_warning(run_warning, f"处理中途异常: {type(exc).__name__}: {exc}")
        print(run_warning)
    finally:
        cap.release()
        writer.release()

    if frame_idx == 0:
        msg = "输入视频没有可读取帧，请检查视频内容。"
        if run_warning:
            msg = f"{msg} {run_warning}"
        raise RuntimeError(msg)

    screenshots = screenshot_manager.finalize(last_vis_frame, frame_idx)
    summary = metrics.finalize(
        total_tracks=tracker.total_tracks_created,
        lost_tracks=tracker.lost_track_count,
        id_switch_estimate=tracker.id_switch_estimate,
    )
    metrics_files: Dict[str, str] = {}
    chart_files: Dict[str, str] = {}

    try:
        metrics_files = metrics.export_metrics(output_dir)
    except Exception as exc:
        run_warning = _append_warning(run_warning, f"统计文件导出失败: {type(exc).__name__}: {exc}")
        print(run_warning)

    try:
        chart_files = metrics.plot_charts(charts_dir)
    except Exception as exc:
        run_warning = _append_warning(run_warning, f"图表导出失败: {type(exc).__name__}: {exc}")
        print(run_warning)

    analysis_path = os.path.join(output_dir, "paper_analysis_zh.md")
    try:
        generate_paper_analysis(summary, analysis_path)
    except Exception as exc:
        run_warning = _append_warning(run_warning, f"论文文本导出失败: {type(exc).__name__}: {exc}")
        print(run_warning)
        analysis_path = ""

    manifest_path = save_manifest(
        output_dir=output_dir,
        input_video=input_path,
        result_video=result_video_path,
        video_codec=selected_codec,
        screenshots=screenshots,
        metrics_files=metrics_files,
        chart_files=chart_files,
        analysis_file=analysis_path,
        summary=summary,
        run_warning=run_warning,
    )

    result_size = os.path.getsize(result_video_path) if os.path.exists(result_video_path) else 0
    if result_size < 1024:
        tiny_warn = f"输出视频体积异常偏小({result_size} bytes)，建议改用 --video-format avi 或检查是否提前终止"
        run_warning = _append_warning(run_warning, tiny_warn)
        print(tiny_warn)

    return {
        "result_video": result_video_path,
        "video_codec": selected_codec,
        "screenshots": screenshots,
        "metrics": metrics_files,
        "charts": chart_files,
        "analysis": analysis_path,
        "manifest": manifest_path,
        "summary": summary,
        "run_warning": run_warning,
    }


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    result = run_pipeline(args)

    print("处理完成。")
    print(f"结果视频: {result['result_video']}")
    print(f"视频编码器: {result['video_codec']}")
    print(f"统计文件: {result['metrics']}")
    print(f"图表文件: {result['charts']}")
    print(f"论文分析文本: {result['analysis']}")
    print(f"输出清单: {result['manifest']}")
    if result.get("run_warning"):
        print(f"运行提示: {result['run_warning']}")


if __name__ == "__main__":
    main()
