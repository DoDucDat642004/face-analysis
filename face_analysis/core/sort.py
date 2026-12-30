"""Pure library implementation of SORT (Simple, Online and Realtime Tracker).

Adapted from Alex Bewley's SORT (https://github.com/abewley/sort, GPLv3) with:
- Zero import-time GUI (`matplotlib`/`TkAgg`), `skimage`, or global PRNG side effects
- Instance-scoped track IDs (no cross-session global counter bleed)
- Degenerate bounding-box division/sqrt guards
- Strict `min_hits` confirmation without startup-frame bypass ghosts
- Built-in linear Kalman & assignment fallbacks when optional `filterpy`/`lap` are absent
"""

from __future__ import annotations

import importlib.util

import numpy as np

try:
    from filterpy.kalman import KalmanFilter as _ExternalKalmanFilter
except ImportError:
    _ExternalKalmanFilter = None


class _LinearKalmanFilter:
    """Minimal exact linear Kalman filter matching filterpy.kalman.KalmanFilter(dim_x, dim_z)."""

    def __init__(self, dim_x: int, dim_z: int) -> None:
        self.dim_x = dim_x
        self.dim_z = dim_z
        self.x = np.zeros((dim_x, 1), dtype=np.float64)
        self.P = np.eye(dim_x, dtype=np.float64)
        self.Q = np.eye(dim_x, dtype=np.float64)
        self.F = np.eye(dim_x, dtype=np.float64)
        self.H = np.zeros((dim_z, dim_x), dtype=np.float64)
        self.R = np.eye(dim_z, dtype=np.float64)
        self._I = np.eye(dim_x, dtype=np.float64)

    def predict(self) -> None:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z: np.ndarray) -> None:
        z_col = np.asarray(z, dtype=np.float64).reshape((self.dim_z, 1))
        y = z_col - (self.H @ self.x)
        pht = self.P @ self.H.T
        s = self.H @ pht + self.R
        k = pht @ np.linalg.pinv(s)
        self.x = self.x + (k @ y)
        ikh = self._I - (k @ self.H)
        self.P = (ikh @ self.P @ ikh.T) + (k @ self.R @ k.T)


def _create_kalman_filter(dim_x: int = 7, dim_z: int = 4):
    if _ExternalKalmanFilter is not None:
        return _ExternalKalmanFilter(dim_x=dim_x, dim_z=dim_z)
    return _LinearKalmanFilter(dim_x=dim_x, dim_z=dim_z)


def linear_assignment(cost_matrix: np.ndarray) -> np.ndarray:
    if cost_matrix.size == 0:
        return np.empty((0, 2), dtype=int)
    if importlib.util.find_spec("lap") is not None:
        import lap

        _, x, _ = lap.lapjv(cost_matrix, extend_cost=True)
        return np.array([[x[i], i] for i in range(len(x)) if x[i] >= 0], dtype=int)
    try:
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        return np.array(list(zip(row_ind, col_ind)), dtype=int)
    except ImportError:
        # Deterministic greedy fallback when neither lap nor scipy is installed
        pairs: list[list[int]] = []
        used_rows: set[int] = set()
        used_cols: set[int] = set()
        flat_order = np.argsort(cost_matrix, axis=None)
        n_cols = cost_matrix.shape[1]
        for flat_idx in flat_order:
            r = int(flat_idx // n_cols)
            c = int(flat_idx % n_cols)
            if r not in used_rows and c not in used_cols:
                used_rows.add(r)
                used_cols.add(c)
                pairs.append([r, c])
        return np.array(pairs, dtype=int) if pairs else np.empty((0, 2), dtype=int)


def iou_batch(bb_test: np.ndarray, bb_gt: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between ``[N, >=4]`` and ``[M, >=4]`` `[x1, y1, x2, y2]` boxes."""
    bb_gt_exp = np.expand_dims(bb_gt, 0)
    bb_test_exp = np.expand_dims(bb_test, 1)

    xx1 = np.maximum(bb_test_exp[..., 0], bb_gt_exp[..., 0])
    yy1 = np.maximum(bb_test_exp[..., 1], bb_gt_exp[..., 1])
    xx2 = np.minimum(bb_test_exp[..., 2], bb_gt_exp[..., 2])
    yy2 = np.minimum(bb_test_exp[..., 3], bb_gt_exp[..., 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    wh = w * h

    area_test = np.maximum(0.0, bb_test_exp[..., 2] - bb_test_exp[..., 0]) * np.maximum(
        0.0, bb_test_exp[..., 3] - bb_test_exp[..., 1]
    )
    area_gt = np.maximum(0.0, bb_gt_exp[..., 2] - bb_gt_exp[..., 0]) * np.maximum(
        0.0, bb_gt_exp[..., 3] - bb_gt_exp[..., 1]
    )
    denom = np.maximum(area_test + area_gt - wh, 1e-9)
    return wh / denom


def convert_bbox_to_z(bbox) -> np.ndarray:
    """Convert ``[x1, y1, x2, y2]`` to ``[cx, cy, scale, aspect_ratio]`` column vector safely."""
    w = max(float(bbox[2]) - float(bbox[0]), 1e-6)
    h = max(float(bbox[3]) - float(bbox[1]), 1e-6)
    cx = float(bbox[0]) + w / 2.0
    cy = float(bbox[1]) + h / 2.0
    scale = w * h
    ratio = w / h
    return np.array([cx, cy, scale, ratio], dtype=np.float64).reshape((4, 1))


def convert_x_to_bbox(x, score: float | None = None) -> np.ndarray:
    """Convert Kalman state ``[cx, cy, scale, ratio, ...]`` back to ``[x1, y1, x2, y2]`` safely."""
    flat = np.asarray(x, dtype=np.float64).ravel()
    scale = max(float(flat[2]), 1e-6)
    ratio = max(float(flat[3]), 1e-6)
    w = float(np.sqrt(max(scale * ratio, 1e-12)))
    h = max(scale / max(w, 1e-6), 1e-6)
    x1 = flat[0] - w / 2.0
    y1 = flat[1] - h / 2.0
    x2 = flat[0] + w / 2.0
    y2 = flat[1] + h / 2.0
    if score is None:
        return np.array([x1, y1, x2, y2], dtype=np.float64).reshape((1, 4))
    return np.array([x1, y1, x2, y2, float(score)], dtype=np.float64).reshape((1, 5))


class KalmanBoxTracker:
    """Single tracked bounding-box state modeled with constant-velocity 7D Kalman dynamics."""

    def __init__(self, bbox, track_id: int) -> None:
        self.kf = _create_kalman_filter(dim_x=7, dim_z=4)
        self.kf.F = np.array(
            [
                [1, 0, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0, 0, 1],
                [0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 1],
            ],
            dtype=np.float64,
        )
        self.kf.H = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0],
            ],
            dtype=np.float64,
        )
        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = convert_bbox_to_z(bbox)
        self.time_since_update = 0
        self.id = int(track_id)
        self.history: list[np.ndarray] = []
        self.hits = 1
        self.hit_streak = 1
        self.age = 0

    def update(self, bbox) -> None:
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(convert_bbox_to_z(bbox))

    def predict(self) -> np.ndarray:
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(convert_x_to_bbox(self.kf.x))
        return self.history[-1]

    def get_state(self) -> np.ndarray:
        return convert_x_to_bbox(self.kf.x)


def associate_detections_to_trackers(
    detections: np.ndarray,
    trackers: np.ndarray,
    iou_threshold: float = 0.3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(trackers) == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(len(detections), dtype=int),
            np.empty((0,), dtype=int),
        )
    if len(detections) == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.empty((0,), dtype=int),
            np.arange(len(trackers), dtype=int),
        )

    iou_matrix = iou_batch(detections, trackers)
    if min(iou_matrix.shape) > 0:
        above = (iou_matrix > iou_threshold).astype(np.int32)
        if above.sum(1).max() == 1 and above.sum(0).max() == 1:
            matched_indices = np.stack(np.where(above), axis=1)
        else:
            matched_indices = linear_assignment(-iou_matrix)
    else:
        matched_indices = np.empty((0, 2), dtype=int)

    unmatched_detections = [d for d in range(len(detections)) if d not in matched_indices[:, 0]]
    unmatched_trackers = [t for t in range(len(trackers)) if t not in matched_indices[:, 1]]

    matches: list[np.ndarray] = []
    for match in matched_indices:
        if iou_matrix[match[0], match[1]] < iou_threshold:
            unmatched_detections.append(int(match[0]))
            unmatched_trackers.append(int(match[1]))
        else:
            matches.append(match.reshape(1, 2))

    matched_arr = np.concatenate(matches, axis=0) if matches else np.empty((0, 2), dtype=int)
    return (
        matched_arr,
        np.array(unmatched_detections, dtype=int),
        np.array(unmatched_trackers, dtype=int),
    )


class Sort:
    """Instance-isolated multi-object bounding-box tracker."""

    def __init__(self, max_age: int = 1, min_hits: int = 3, iou_threshold: float = 0.3) -> None:
        self.max_age = int(max_age)
        self.min_hits = max(1, int(min_hits))
        self.iou_threshold = float(iou_threshold)
        self.trackers: list[KalmanBoxTracker] = []
        self.frame_count = 0
        self._next_id = 1

    def update(self, dets: np.ndarray | None = None) -> np.ndarray:
        if dets is None or len(dets) == 0:
            dets_arr = np.empty((0, 5), dtype=np.float64)
        else:
            dets_arr = np.asarray(dets, dtype=np.float64)

        self.frame_count += 1
        trks = np.zeros((len(self.trackers), 5), dtype=np.float64)
        to_del: list[int] = []
        for idx in range(len(self.trackers)):
            pos = self.trackers[idx].predict()[0]
            trks[idx, :] = [pos[0], pos[1], pos[2], pos[3], 0.0]
            if np.any(np.isnan(pos)) or np.any(~np.isfinite(pos)):
                to_del.append(idx)

        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for idx in reversed(to_del):
            self.trackers.pop(idx)

        matched, unmatched_dets, _ = associate_detections_to_trackers(
            dets_arr, trks, self.iou_threshold
        )

        for match in matched:
            self.trackers[int(match[1])].update(dets_arr[int(match[0]), :])

        for det_idx in unmatched_dets:
            trk = KalmanBoxTracker(dets_arr[int(det_idx), :], track_id=self._next_id)
            self._next_id += 1
            self.trackers.append(trk)

        ret: list[np.ndarray] = []
        idx = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()[0]
            if trk.time_since_update < 1 and trk.hit_streak >= self.min_hits:
                ret.append(np.concatenate((d, [float(trk.id)])).reshape(1, -1))
            idx -= 1
            if trk.time_since_update > self.max_age:
                self.trackers.pop(idx)

        if ret:
            return np.concatenate(ret, axis=0)
        return np.empty((0, 5), dtype=np.float64)
