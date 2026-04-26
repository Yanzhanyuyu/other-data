# -*- coding: utf-8 -*-
"""
BoT-SORT tracking module.
Multi-object tracking with enhanced association strategy, suitable for complex scenarios.
"""

import numpy as np
from typing import List, Dict, Tuple
from scipy.optimize import linear_sum_assignment
import config


class BoTTracker:
    """
    BoT-SORT Tracker.

    Key improvements over ByteTrack:
    1. Kalman Filter + Camera Motion Compensation (GMC)
    2. Multi-metric association: IoU + feature similarity
    3. Appearance features for occlusion handling
    4. Multi-stage matching strategy
    """

    def __init__(self, cfg: Dict = None):
        """Initialize BoT-SORT tracker."""
        self.cfg = cfg if cfg is not None else config.BOTSORT_CONFIG

        self.track_thresh = self.cfg.get("track_thresh", 0.5)
        self.track_buffer = self.cfg.get("track_buffer", 30)
        self.match_thresh = self.cfg.get("match_thresh", 0.8)
        self.min_box_area = self.cfg.get("min_box_area", 150)
        self.max_time_lost = self.cfg.get("max_time_lost", 30)

        self.tracks: Dict[int, 'Track'] = {}
        self.next_id = 1
        self.frame_count = 0

        self.gmc_enabled = True
        self.transform_matrix = np.eye(3)

        self.track_switches = 0
        self.missed_frames = 0

    def update(self, detections: np.ndarray, frame=None) -> List[Dict]:
        """Update tracker with new detections."""
        self.frame_count += 1

        if frame is not None and self.gmc_enabled:
            self._apply_gmc(frame)

        dets = self._preprocess_detections(detections)

        if len(dets) == 0:
            self._mark_missed_tracks()
            return self._get_active_tracks()

        high_dets = dets[dets[:, 4] >= self.track_thresh]
        low_dets = dets[dets[:, 4] < self.track_thresh]

        self._predict_tracks()

        current_tracks = list(self.tracks.values())
        active_tracks = [t for t in current_tracks if t.state == 'tracked']

        new_det_indices = []

        # Stage 1: IoU matching with high confidence detections
        if len(active_tracks) > 0 and len(high_dets) > 0:
            matched, unmatched_track_indices, unmatched_det_indices = self._match_tracks_to_detections(
                active_tracks, high_dets, method='iou'
            )

            # Update matched tracks
            for track_idx, det_idx in matched:
                active_tracks[track_idx].update(high_dets[det_idx])

            # Stage 2: Appearance matching for unmatched tracks
            if len(unmatched_track_indices) > 0 and len(unmatched_det_indices) > 0:
                unmatched_tracks = [active_tracks[i] for i in unmatched_track_indices]
                unmatched_high_dets = high_dets[unmatched_det_indices]

                matched2, _, unmatched_det_indices2 = self._match_tracks_to_detections(
                    unmatched_tracks, unmatched_high_dets, method='appearance'
                )

                for track_idx, det_idx in matched2:
                    unmatched_tracks[track_idx].update(unmatched_high_dets[det_idx])

                # Convert to original indices
                final_unmatched = [unmatched_det_indices[i] for i in unmatched_det_indices2]
                new_det_indices = final_unmatched
            else:
                new_det_indices = list(unmatched_det_indices) if len(unmatched_det_indices) > 0 else []
        elif len(high_dets) > 0:
            new_det_indices = list(range(len(high_dets)))

        # Create new tracks from unmatched detections
        for det_idx in new_det_indices:
            new_track = Track(high_dets[det_idx], self.next_id, self.frame_count)
            self.tracks[self.next_id] = new_track
            self.next_id += 1

        # Match low confidence detections
        if len(low_dets) > 0 and len(self.tracks) > 0:
            tracked = [t for t in self.tracks.values() if t.state == 'tracked']
            if tracked:
                matched_low, _, _ = self._match_tracks_to_detections(
                    tracked, low_dets, method='iou'
                )
                for track_idx, det_idx in matched_low:
                    tracked[track_idx].update(low_dets[det_idx])

        self._mark_missed_tracks()
        return self._get_active_tracks()

    def _preprocess_detections(self, detections: np.ndarray) -> np.ndarray:
        """Filter out small detections."""
        if len(detections) == 0:
            return np.empty((0, 6))

        areas = (detections[:, 2] - detections[:, 0]) * (detections[:, 3] - detections[:, 1])
        valid_mask = areas >= self.min_box_area
        return detections[valid_mask]

    def _apply_gmc(self, frame):
        """Camera motion compensation placeholder."""
        pass

    def _predict_tracks(self):
        """Kalman filter prediction."""
        for track in self.tracks.values():
            if track.state == 'tracked':
                track.predict()

    def _match_tracks_to_detections(
        self,
        tracks: List['Track'],
        detections: np.ndarray,
        method: str = 'iou'
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Match tracks to detections using Hungarian algorithm."""
        if len(tracks) == 0:
            unmatched = np.arange(len(detections), dtype=int)
            return np.empty((0, 2)), np.array([], dtype=int), unmatched

        if len(detections) == 0:
            unmatched = np.arange(len(tracks), dtype=int)
            return np.empty((0, 2)), unmatched, np.array([], dtype=int)

        cost_matrix = np.zeros((len(tracks), len(detections)))

        for i, track in enumerate(tracks):
            for j in range(len(detections)):
                if method == 'iou':
                    cost_matrix[i, j] = 1.0 - self._calculate_iou(
                        track.get_bbox(), detections[j, :4]
                    )
                else:
                    cost_matrix[i, j] = 1.0 - self._calculate_feature_similarity(
                        track.mean, detections[j]
                    )

        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        matched = []
        unmatched_tracks = set(range(len(tracks)))
        unmatched_dets = set(range(len(detections)))

        for i, j in zip(row_ind, col_ind):
            if cost_matrix[i, j] <= self.match_thresh:
                matched.append([i, j])
                unmatched_tracks.discard(i)
                unmatched_dets.discard(j)

        unmatched_track_arr = np.array(sorted(unmatched_tracks), dtype=int)
        unmatched_det_arr = np.array(sorted(unmatched_dets), dtype=int)

        return np.array(matched), unmatched_track_arr, unmatched_det_arr

    def _calculate_iou(self, bbox1, bbox2) -> float:
        """Calculate IoU between two bounding boxes."""
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2

        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)

        if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
            return 0.0

        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        bbox1_area = (x1_max - x1_min) * (y1_max - y1_min)
        bbox2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = bbox1_area + bbox2_area - inter_area

        return inter_area / union_area if union_area > 0 else 0.0

    def _calculate_feature_similarity(self, mean_state, detection) -> float:
        """Calculate feature similarity (simplified using position distance)."""
        det_bbox = detection[:4]
        if len(mean_state) >= 4:
            diff = mean_state[:4] - det_bbox
            dist = np.sqrt(np.sum(diff ** 2)) / 100.0
            return max(0, 1.0 - dist)
        return 0.5

    def _mark_missed_tracks(self):
        """Mark tracks as missed if not updated."""
        for track_id, track in list(self.tracks.items()):
            if track.state == 'missed':
                track.missed_frames += 1
                if track.missed_frames > self.max_time_lost:
                    del self.tracks[track_id]
            elif track.state == 'tracked' and not track.updated:
                track.state = 'missed'
                track.missed_frames = 1
                self.missed_frames += 1

    def _get_active_tracks(self) -> List[Dict]:
        """Get currently active tracks."""
        active = []
        for track_id, track in self.tracks.items():
            if track.state == 'tracked':
                active.append({
                    'track_id': track_id,
                    'bbox': track.get_bbox().tolist(),
                    'center': track.get_center().tolist(),
                    'bottom_center': [
                        (track.mean[0] + track.mean[2]) / 2,
                        track.mean[3]
                    ],
                    'confidence': track.confidence,
                    'age': self.frame_count - track.start_frame,
                    'trail': track.trail.copy()
                })
        return active

    def get_stats(self) -> Dict:
        """Get tracking statistics."""
        active_count = sum(1 for t in self.tracks.values() if t.state == 'tracked')
        total_tracks = len(self.tracks)

        return {
            'frame_count': self.frame_count,
            'active_tracks': active_count,
            'total_tracks': total_tracks,
            'track_switches': self.track_switches,
            'missed_frames': self.missed_frames
        }


class Track:
    """Single target track with Kalman filter state."""

    def __init__(self, detection: np.ndarray, track_id: int, frame_id: int):
        """Initialize track."""
        self.track_id = track_id
        self.start_frame = frame_id
        self.frame_count = frame_id
        self.confidence = float(detection[4])

        self.state = 'tracked'
        self.missed_frames = 0

        x1, y1, x2, y2 = detection[:4]
        self.mean = np.array([x1, y1, x2, y2, 0, 0, 0, 0])
        self.covariance = np.eye(8) * 100

        self.trail: List[List[float]] = []
        self.update_trail()
        self.updated = True

    def update(self, detection: np.ndarray):
        """Update track state."""
        x1, y1, x2, y2 = detection[:4]
        self.mean[:4] = [x1, y1, x2, y2]
        self.confidence = float(detection[4])
        self.state = 'tracked'
        self.missed_frames = 0
        self.frame_count += 1
        self.updated = True
        self.update_trail()

    def predict(self):
        """Kalman filter prediction step."""
        dt = 1.0
        F = np.array([
            [1, 0, 0, 0, dt, 0, 0, 0],
            [0, 1, 0, 0, 0, dt, 0, 0],
            [0, 0, 1, 0, 0, 0, dt, 0],
            [0, 0, 0, 1, 0, 0, 0, dt],
            [0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 1]
        ])

        self.mean = F @ self.mean
        self.covariance = F @ self.covariance @ F.T + np.eye(8)
        self.updated = False

    def update_trail(self):
        """Update trail history with bottom center point."""
        bottom_center = [(self.mean[0] + self.mean[2]) / 2, self.mean[3]]
        self.trail.append(bottom_center)

        max_trail = config.VISUALIZATION_CONFIG.get('trail_length', 30)
        if len(self.trail) > max_trail:
            self.trail.pop(0)

    def get_bbox(self) -> np.ndarray:
        """Get current bounding box."""
        return self.mean[:4].copy()

    def get_center(self) -> np.ndarray:
        """Get bounding box center."""
        x1, y1, x2, y2 = self.get_bbox()
        return np.array([(x1 + x2) / 2, (y1 + y2) / 2])


def prepare_tracker_output(tracks: List[Dict]) -> Dict:
    """Prepare tracker output data."""
    return {
        'tracks': tracks,
        'track_count': len(tracks),
        'track_ids': [t['track_id'] for t in tracks],
        'positions': [t['bottom_center'] for t in tracks]
    }