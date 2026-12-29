"""Unified single-frame and video/camera stream inference pipeline."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from emotion.predict import predict_batch_emotion
from face_analysis.analysis.statistics import analyze_people
from face_analysis.core.records import AnalysisReport, PersonTrackHistory
from face_analysis.core.tracker import FaceTracker
from face_analysis.core.transforms import image_to_tensor
from face_analysis.core.visualize import draw_emotion_bars, draw_face
from gender_race_age.predict import predict_batch_gra


def extract_yolo_detections(results, frame_shape: tuple[int, int]) -> list[list[float]]:
    """Extract clamped ``[x1, y1, x2, y2, score]`` detections from Ultralytics YOLO output."""
    if not results:
        return []
    boxes_obj = results[0].boxes
    if boxes_obj is None:
        return []

    xyxy = boxes_obj.xyxy.cpu().numpy()
    confs = (
        boxes_obj.conf.cpu().numpy()
        if getattr(boxes_obj, "conf", None) is not None
        else np.ones((len(xyxy),), dtype=np.float32)
    )

    h, w = int(frame_shape[0]), int(frame_shape[1])
    detections: list[list[float]] = []
    for idx, box in enumerate(xyxy):
        x1 = max(0.0, min(float(w), float(box[0])))
        y1 = max(0.0, min(float(h), float(box[1])))
        x2 = max(0.0, min(float(w), float(box[2])))
        y2 = max(0.0, min(float(h), float(box[3])))
        if x2 <= x1 or y2 <= y1:
            continue
        score = float(confs[idx]) if idx < len(confs) else 1.0
        detections.append([x1, y1, x2, y2, score])
    return detections


def process_frame(
    frame: np.ndarray,
    ctx: dict[str, Any],
    tracks_store: dict[int, PersonTrackHistory],
    *,
    tracker: FaceTracker | None = None,
    frame_idx: int | None = None,
    fps: float | None = None,
) -> int:
    """Detect, optionally track, classify, record, and annotate faces on ``frame`` in-place."""
    yolo, emo_model, gra_model, idx_to_label = ctx["models"]
    device = ctx["device"]
    cfg = ctx["cfg"]
    emo_tf = ctx["emo_tf"]
    gra_tf = ctx["gra_tf"]

    emo_model.eval()
    gra_model.eval()

    frame_orig = frame.copy()
    h, w = frame.shape[:2]
    results = yolo.predict(frame_orig, conf=cfg.YOLO_CONF, verbose=False)
    detections = extract_yolo_detections(results, (h, w))

    if tracker is not None:
        tracked_faces = tracker.update(detections, frame_shape=(h, w), frame=frame_orig)
    else:
        tracked_faces = [
            [int(round(d[0])), int(round(d[1])), int(round(d[2])), int(round(d[3])), pid]
            for pid, d in enumerate(detections, start=1)
        ]

    emo_batch = []
    gra_batch = []
    crop_meta: list[tuple[int, int, int, int, int]] = []

    for x1, y1, x2, y2, pid in tracked_faces:
        cx1 = max(0, min(w, int(x1)))
        cy1 = max(0, min(h, int(y1)))
        cx2 = max(0, min(w, int(x2)))
        cy2 = max(0, min(h, int(y2)))
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        face_crop = frame_orig[cy1:cy2, cx1:cx2]
        if face_crop.size == 0:
            continue

        emo_batch.append(image_to_tensor(face_crop, emo_tf))
        gra_batch.append(image_to_tensor(face_crop, gra_tf))
        crop_meta.append((cx1, cy1, cx2, cy2, int(pid)))

    if not emo_batch:
        return 0

    emo_tensor = torch.stack(emo_batch).to(device)
    gra_tensor = torch.stack(gra_batch).to(device)

    emo_labels, emo_confs, emo_probs = predict_batch_emotion(emo_model, emo_tensor, idx_to_label)
    gra_results = predict_batch_gra(gra_model, gra_tensor)
    emo_label_list = [idx_to_label[i] for i in range(len(idx_to_label))]

    time_sec = (float(frame_idx) / float(fps)) if (frame_idx is not None and fps) else None

    for idx, (x1, y1, x2, y2, pid) in enumerate(crop_meta):
        emo = emo_labels[idx]
        emo_conf = float(emo_confs[idx])
        gra = gra_results[idx]

        if pid not in tracks_store:
            tracks_store[pid] = PersonTrackHistory(person_id=pid)

        tracks_store[pid].record(
            emotion=emo,
            emotion_conf=emo_conf,
            gender=gra["gender"],
            race=gra["race"],
            age=gra["age"],
            frame=frame_idx,
            time_sec=time_sec,
        )

        label_text = f"ID:{pid} | {emo} | {gra['gender']} | {gra['race']} | {gra['age']}"
        draw_face(frame, (x1, y1, x2, y2), label_text)
        bar_x = min(x2 + 10, max(0, w - 120))
        draw_emotion_bars(frame, emo_probs[idx], emo_label_list, bar_x, y1)

    return len(crop_meta)


def run_capture_stream(
    source: str | int,
    output_dir: str | Path,
    output_video_name: str,
    window_title: str,
    ctx: dict[str, Any],
    *,
    show: bool = True,
    pace_to_fps: bool = False,
) -> AnalysisReport | None:
    """Shared video/camera capture loop delegating per-frame detection, Re-ID, and analytics."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video/camera source: {source}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    target_frame_time = 1.0 / max(fps, 1.0)

    save_path = os.path.join(str(out_dir), output_video_name)
    writer = cv2.VideoWriter(
        save_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot initialize output video writer at: {save_path}")

    cfg = ctx["cfg"]
    min_track_frames = int(getattr(cfg, "MIN_TRACK_FRAMES", 3))
    tracker = FaceTracker(
        max_age=30,
        min_hits=min_track_frames,
        iou_threshold=0.3,
        reid_max_age=150,
        reid_similarity_threshold=0.80,
    )
    tracks_store: dict[int, PersonTrackHistory] = {}
    frame_idx = 0

    try:
        while True:
            start_time = time.time()
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            process_frame(
                frame,
                ctx,
                tracks_store,
                tracker=tracker,
                frame_idx=frame_idx,
                fps=fps,
            )

            elapsed = time.time() - start_time
            if show and pace_to_fps and elapsed < target_frame_time:
                time.sleep(target_frame_time - elapsed)

            display_fps = 1.0 / max(time.time() - start_time, 1e-6)
            cv2.putText(
                frame,
                f"FPS:{display_fps:.1f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
            writer.write(frame)

            if show:
                cv2.imshow(window_title, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        writer.release()
        if show:
            cv2.destroyAllWindows()

    return analyze_people(tracks_store, output_dir=out_dir, min_frames=min_track_frames)
