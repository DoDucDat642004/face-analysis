"""FaceTracker combining post-Kalman coordinate clamping with illumination-invariant Re-ID."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from face_analysis.core.sort import Sort


@dataclass
class _IdentityEntry:
    canonical_id: int
    descriptor: np.ndarray | None
    last_seen_frame: int


def extract_face_descriptor(crop: np.ndarray) -> np.ndarray | None:
    """Compute an L2-normalized illumination-invariant spatial + chromaticity face descriptor."""
    if crop is None or crop.size == 0:
        return None
    arr = np.asarray(crop, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.shape[0] < 4 or arr.shape[1] < 4 or arr.shape[2] < 3:
        return None

    h, w = arr.shape[:2]
    y0 = int(h * 0.1)
    y1 = max(y0 + 2, int(h * 0.9))
    x0 = int(w * 0.1)
    x1 = max(x0 + 2, int(w * 0.9))
    core = arr[y0:y1, x0:x1, :3]

    ys = np.linspace(0, core.shape[0] - 1, 12).astype(int)
    xs = np.linspace(0, core.shape[1] - 1, 12).astype(int)
    grid = core[np.ix_(ys, xs)]

    mean = grid.mean(axis=(0, 1), keepdims=True)
    std = grid.std(axis=(0, 1), keepdims=True) + 1e-5
    spatial = (grid - mean) / std

    rgb_sum = core.sum(axis=2, keepdims=True) + 1e-5
    chroma = core[:, :, :2] / rgb_sum
    hist_c0, _ = np.histogram(chroma[:, :, 0], bins=8, range=(0.0, 1.0), density=True)
    hist_c1, _ = np.histogram(chroma[:, :, 1], bins=8, range=(0.0, 1.0), density=True)

    vec = np.concatenate(
        [spatial.ravel(), hist_c0.astype(np.float32) * 0.5, hist_c1.astype(np.float32) * 0.5]
    )
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-6 or not np.isfinite(norm):
        return None
    return vec / norm


class FaceTracker:
    """Confirmed multi-face tracker with post-Kalman bounds enforcement and appearance Re-ID."""

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        reid_max_age: int = 150,
        reid_similarity_threshold: float = 0.80,
        max_gallery_size: int = 512,
    ) -> None:
        self.tracker = Sort(
            max_age=max_age,
            min_hits=min_hits,
            iou_threshold=iou_threshold,
        )
        self.reid_max_age = int(reid_max_age)
        self.reid_similarity_threshold = float(reid_similarity_threshold)
        self.max_gallery_size = max(1, int(max_gallery_size))
        self._frame_idx = 0
        self._next_canonical_id = 1
        self._raw_to_canonical: dict[int, int] = {}
        self._gallery: OrderedDict[int, _IdentityEntry] = OrderedDict()

    def _resolve_bounds(
        self,
        frame_shape: tuple[int, int] | None,
        frame: np.ndarray | None,
    ) -> tuple[int, int] | None:
        if frame_shape is not None:
            return int(frame_shape[0]), int(frame_shape[1])
        if frame is not None and hasattr(frame, "shape") and len(frame.shape) >= 2:
            return int(frame.shape[0]), int(frame.shape[1])
        return None

    def _clamp_box(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        bounds: tuple[int, int] | None,
    ) -> tuple[int, int, int, int] | None:
        ix1, iy1, ix2, iy2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
        if bounds is not None:
            h, w = bounds
            ix1 = max(0, min(w, ix1))
            iy1 = max(0, min(h, iy1))
            ix2 = max(0, min(w, ix2))
            iy2 = max(0, min(h, iy2))
        if ix2 <= ix1 or iy2 <= iy1:
            return None
        return ix1, iy1, ix2, iy2

    @staticmethod
    def _blend_descriptor(old_vec: np.ndarray | None, new_vec: np.ndarray | None, weight_old: float) -> np.ndarray | None:
        if new_vec is None:
            return old_vec
        if old_vec is None:
            return new_vec
        blended = weight_old * old_vec + (1.0 - weight_old) * new_vec
        norm = float(np.linalg.norm(blended))
        return blended / norm if norm > 1e-6 else old_vec

    def _find_reid_match(
        self,
        descriptor: np.ndarray | None,
        reserved_canonical_ids: set[int],
    ) -> int | None:
        if descriptor is None:
            return None
        best_cid: int | None = None
        best_sim = self.reid_similarity_threshold
        for cid, entry in self._gallery.items():
            if cid in reserved_canonical_ids or entry.descriptor is None:
                continue
            if (self._frame_idx - entry.last_seen_frame) > self.reid_max_age:
                continue
            sim = float(np.dot(descriptor, entry.descriptor))
            if sim >= best_sim:
                best_sim = sim
                best_cid = cid
        return best_cid

    def _prune_gallery(self, active_canonical_ids: set[int]) -> None:
        expired = [
            cid
            for cid, entry in self._gallery.items()
            if cid not in active_canonical_ids
            and (self._frame_idx - entry.last_seen_frame) > self.reid_max_age
        ]
        for cid in expired:
            self._gallery.pop(cid, None)

        while len(self._gallery) > self.max_gallery_size:
            evicted_cid = next((cid for cid in self._gallery if cid not in active_canonical_ids), None)
            if evicted_cid is None:
                break
            self._gallery.pop(evicted_cid, None)

        if expired or len(self._raw_to_canonical) > self.max_gallery_size * 2:
            self._raw_to_canonical = {
                raw: cid for raw, cid in self._raw_to_canonical.items() if cid in self._gallery
            }

    def _assign_canonical_id(
        self,
        raw_id: int,
        descriptor: np.ndarray | None,
        reserved_canonical_ids: set[int],
    ) -> int:
        existing = self._raw_to_canonical.get(raw_id)
        if existing is not None and existing in self._gallery:
            entry = self._gallery[existing]
            entry.last_seen_frame = self._frame_idx
            entry.descriptor = self._blend_descriptor(entry.descriptor, descriptor, 0.85)
            self._gallery.move_to_end(existing)
            reserved_canonical_ids.add(existing)
            return existing

        matched_cid = self._find_reid_match(descriptor, reserved_canonical_ids)
        if matched_cid is not None:
            self._raw_to_canonical[raw_id] = matched_cid
            entry = self._gallery[matched_cid]
            entry.last_seen_frame = self._frame_idx
            entry.descriptor = self._blend_descriptor(entry.descriptor, descriptor, 0.75)
            self._gallery.move_to_end(matched_cid)
            reserved_canonical_ids.add(matched_cid)
            return matched_cid

        cid = self._next_canonical_id
        self._next_canonical_id += 1
        self._raw_to_canonical[raw_id] = cid
        self._gallery[cid] = _IdentityEntry(
            canonical_id=cid,
            descriptor=descriptor,
            last_seen_frame=self._frame_idx,
        )
        reserved_canonical_ids.add(cid)
        self._prune_gallery(reserved_canonical_ids)
        return cid

    def update(
        self,
        boxes,
        frame_shape: tuple[int, int] | None = None,
        frame: np.ndarray | None = None,
    ) -> list[list[int]]:
        """Update tracker state and return clamped ``[x1, y1, x2, y2, person_id]`` integer tracks."""
        self._frame_idx += 1
        bounds = self._resolve_bounds(frame_shape, frame)

        valid_dets: list[list[float]] = []
        if boxes is not None:
            for box in boxes:
                if len(box) < 4:
                    continue
                bx1, by1, bx2, by2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                if bounds is not None:
                    h, w = bounds
                    bx1 = max(0.0, min(float(w), bx1))
                    by1 = max(0.0, min(float(h), by1))
                    bx2 = max(0.0, min(float(w), bx2))
                    by2 = max(0.0, min(float(h), by2))
                if bx2 <= bx1 or by2 <= by1:
                    continue
                score = float(box[4]) if len(box) >= 5 else 1.0
                valid_dets.append([bx1, by1, bx2, by2, score])

        dets_arr = (
            np.array(valid_dets, dtype=np.float64)
            if valid_dets
            else np.empty((0, 5), dtype=np.float64)
        )
        raw_tracks = self.tracker.update(dets_arr)
        if len(raw_tracks) == 0:
            self._prune_gallery(set())
            return []

        parsed_tracks: list[tuple[int, int, int, int, int]] = []
        reserved_canonical_ids: set[int] = set()
        for trk in raw_tracks:
            clamped = self._clamp_box(trk[0], trk[1], trk[2], trk[3], bounds)
            if clamped is None:
                continue
            raw_id = int(round(trk[4]))
            if raw_id in self._raw_to_canonical:
                reserved_canonical_ids.add(self._raw_to_canonical[raw_id])
            parsed_tracks.append((*clamped, raw_id))

        output: list[list[int]] = []
        for x1, y1, x2, y2, raw_id in parsed_tracks:
            descriptor = (
                extract_face_descriptor(frame[y1:y2, x1:x2]) if frame is not None else None
            )
            cid = self._assign_canonical_id(raw_id, descriptor, reserved_canonical_ids)
            output.append([x1, y1, x2, y2, cid])
        return output
