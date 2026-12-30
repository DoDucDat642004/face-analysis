"""Normalized demographic & emotion aggregation and headless visualization."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from face_analysis.analysis.export_csv import export_people_csv
from face_analysis.analysis.export_excel import export_people_excel
from face_analysis.core.labels import (
    AGE_LABELS,
    EMOTION_LABELS,
    GENDER_LABELS,
    RACE_LABELS,
)
from face_analysis.core.records import (
    AnalysisReport,
    FrameObservation,
    PersonAggregate,
    PersonTrackHistory,
)

CATEGORY_MAP: dict[str, tuple[str, list[str]]] = {
    "Emotion": ("emotion", EMOTION_LABELS),
    "Gender": ("gender", GENDER_LABELS),
    "Race": ("race", RACE_LABELS),
    "Age": ("age", AGE_LABELS),
}


def _get_figure_classes():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    return Figure, FigureCanvasAgg


def _get_seaborn():
    try:
        import seaborn as sns

        return sns
    except ImportError:
        return None


def _save_figure(fig, save_path: str | Path) -> Path:
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _, FigureCanvasAgg = _get_figure_classes()
    canvas = FigureCanvasAgg(fig)
    canvas.print_figure(str(out_path), dpi=200, bbox_inches="tight")
    return out_path


def _paired_dataframe(
    people: list[PersonAggregate],
    attr_a: str,
    attr_b: str,
    col_a: str,
    col_b: str,
) -> pd.DataFrame:
    rows = []
    for person in people:
        va = getattr(person, attr_a)
        vb = getattr(person, attr_b)
        if va is not None and vb is not None:
            rows.append({col_a: va, col_b: vb})
    return pd.DataFrame(rows, columns=[col_a, col_b])


def _plot_counts_grid(people: list[PersonAggregate], save_path: str | Path) -> Path | None:
    if not people:
        return None
    Figure, _ = _get_figure_classes()
    fig = Figure(figsize=(14, 8))
    fig.suptitle("Thống kê số lượng người theo nhóm", fontsize=15, fontweight="bold")
    axes = [fig.add_subplot(2, 2, i + 1) for i in range(4)]

    for ax, (title, (attr, labels)) in zip(axes, CATEGORY_MAP.items()):
        values = [getattr(p, attr) for p in people if getattr(p, attr) is not None]
        counter = Counter(values)
        counts = [int(counter.get(lbl, 0)) for lbl in labels]
        total = max(sum(counts), 1)

        bars = ax.bar(labels, counts, color="#3186ff", edgecolor="black", linewidth=0.7)
        for bar, cnt in zip(bars, counts):
            if cnt > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.05,
                    f"{cnt}\n({cnt / total * 100:.1f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Số lượng")
        ax.tick_params(axis="x", rotation=25)

    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    return _save_figure(fig, save_path)


def _plot_percent_grid(people: list[PersonAggregate], save_path: str | Path) -> Path | None:
    if not people:
        return None
    Figure, _ = _get_figure_classes()
    fig = Figure(figsize=(14, 8))
    fig.suptitle("Tỷ lệ phần trăm phân bố", fontsize=15, fontweight="bold")
    axes = [fig.add_subplot(2, 2, i + 1) for i in range(4)]

    for ax, (title, (attr, labels)) in zip(axes, CATEGORY_MAP.items()):
        values = [getattr(p, attr) for p in people if getattr(p, attr) is not None]
        counter = Counter(values)
        non_zero = [(lbl, counter[lbl]) for lbl in labels if counter.get(lbl, 0) > 0]
        if not non_zero:
            ax.text(0.5, 0.5, "No Data", ha="center", va="center")
            ax.axis("off")
            continue
        labels_f, counts_f = zip(*non_zero)
        ax.pie(
            counts_f,
            labels=labels_f,
            autopct=lambda pct: f"{pct:.1f}%" if pct >= 2.0 else "",
            startangle=90,
            wedgeprops={"edgecolor": "white", "linewidth": 1},
        )
        ax.set_title(title, fontweight="bold")

    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    return _save_figure(fig, save_path)


def _plot_heatmap(
    df: pd.DataFrame,
    row_col: str,
    col_col: str,
    title: str,
    save_path: str | Path,
    *,
    cmap: str = "Blues",
    row_order: list[str] | None = None,
    col_order: list[str] | None = None,
) -> Path | None:
    if df.empty:
        return None
    pivot = pd.crosstab(df[row_col], df[col_col])
    if pivot.empty:
        return None

    if row_order:
        rows = [r for r in row_order if r in pivot.index] + [
            r for r in pivot.index if r not in row_order
        ]
        pivot = pivot.reindex(rows, fill_value=0)
    if col_order:
        cols = [c for c in col_order if c in pivot.columns] + [
            c for c in pivot.columns if c not in col_order
        ]
        pivot = pivot.reindex(columns=cols, fill_value=0)

    Figure, _ = _get_figure_classes()
    fig = Figure(figsize=(9, 6))
    ax = fig.add_subplot(111)

    sns = _get_seaborn()
    if sns is not None:
        sns.heatmap(pivot, annot=True, fmt="d", cmap=cmap, linewidths=0.5, ax=ax)
    else:
        im = ax.imshow(pivot.values, cmap=cmap, aspect="auto")
        fig.colorbar(im, ax=ax)
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_xticklabels([str(c) for c in pivot.columns], rotation=25, ha="right")
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_yticklabels([str(r) for r in pivot.index])
        for r_idx in range(pivot.shape[0]):
            for c_idx in range(pivot.shape[1]):
                ax.text(
                    c_idx,
                    r_idx,
                    str(int(pivot.iat[r_idx, c_idx])),
                    ha="center",
                    va="center",
                    color="black",
                )

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(col_col)
    ax.set_ylabel(row_col)
    fig.tight_layout()
    return _save_figure(fig, save_path)


def plot_emotion_gender(people: list[PersonAggregate], save_path: str | Path) -> Path | None:
    df = _paired_dataframe(people, "emotion", "gender", "Emotion", "Gender")
    if df.empty:
        return None
    pivot = pd.crosstab(df["Emotion"], df["Gender"])
    ordered = [e for e in EMOTION_LABELS if e in pivot.index] + [
        e for e in pivot.index if e not in EMOTION_LABELS
    ]
    pivot = pivot.reindex(ordered, fill_value=0)

    Figure, _ = _get_figure_classes()
    fig = Figure(figsize=(8, 5))
    ax = fig.add_subplot(111)

    sns = _get_seaborn()
    if sns is not None:
        sns.countplot(data=df, x="Emotion", hue="Gender", order=ordered, ax=ax)
    else:
        x = np.arange(len(pivot.index))
        genders = list(pivot.columns)
        width = 0.8 / max(len(genders), 1)
        for idx, gender in enumerate(genders):
            offset = (idx - (len(genders) - 1) / 2.0) * width
            ax.bar(x + offset, pivot[gender].values, width=width, label=str(gender))
        ax.set_xticks(x)
        ax.set_xticklabels([str(e) for e in pivot.index], rotation=25)
        ax.legend(title="Gender")

    ax.set_title("Phân bố cảm xúc theo giới tính", fontweight="bold")
    ax.set_ylabel("Số lượng")
    fig.tight_layout()
    return _save_figure(fig, save_path)


def plot_emotion_gender_heatmap(people: list[PersonAggregate], save_path: str | Path) -> Path | None:
    df = _paired_dataframe(people, "emotion", "gender", "Emotion", "Gender")
    return _plot_heatmap(
        df,
        "Emotion",
        "Gender",
        "Emotion x Gender Heatmap",
        save_path,
        cmap="Purples",
        row_order=EMOTION_LABELS,
        col_order=GENDER_LABELS,
    )


def plot_emotion_age_heatmap(people: list[PersonAggregate], save_path: str | Path) -> Path | None:
    df = _paired_dataframe(people, "emotion", "age", "Emotion", "Age")
    return _plot_heatmap(
        df,
        "Emotion",
        "Age",
        "Emotion x Age Heatmap",
        save_path,
        cmap="YlOrRd",
        row_order=EMOTION_LABELS,
        col_order=AGE_LABELS,
    )


def plot_emotion_race_heatmap(people: list[PersonAggregate], save_path: str | Path) -> Path | None:
    df = _paired_dataframe(people, "emotion", "race", "Emotion", "Race")
    return _plot_heatmap(
        df,
        "Emotion",
        "Race",
        "Emotion x Race Heatmap",
        save_path,
        cmap="GnBu",
        row_order=EMOTION_LABELS,
        col_order=RACE_LABELS,
    )


def plot_emotion_timeline(timeline: list[FrameObservation], save_path: str | Path) -> Path | None:
    if not timeline:
        return None
    df = pd.DataFrame([obs.to_dict() for obs in timeline])
    if "confidence" in df.columns and df["confidence"].notna().any():
        filtered = df[df["confidence"].fillna(1.0) >= 0.5]
        if not filtered.empty:
            df = filtered
    if df.empty:
        return None

    grouped = (
        df.groupby(["time", "emotion"])["person_id"]
        .nunique()
        .reset_index(name="count")
    )
    Figure, _ = _get_figure_classes()
    fig = Figure(figsize=(12, 5))
    ax = fig.add_subplot(111)

    for emo in [e for e in EMOTION_LABELS if e in set(grouped["emotion"])] + [
        e for e in grouped["emotion"].unique() if e not in EMOTION_LABELS
    ]:
        sub = grouped[grouped["emotion"] == emo].sort_values("time")
        ax.plot(sub["time"], sub["count"], linewidth=2, marker="o", markersize=3, label=str(emo))

    ax.set_title("Diễn biến cảm xúc theo thời gian", fontweight="bold")
    ax.set_xlabel("Thời gian (giây)")
    ax.set_ylabel("Số lượng người")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(title="Emotion", loc="best")
    fig.tight_layout()
    return _save_figure(fig, save_path)


def plot_confidence_distribution(confidences: list[float], save_path: str | Path) -> Path | None:
    if not confidences:
        return None
    Figure, _ = _get_figure_classes()
    fig = Figure(figsize=(8, 4))
    ax = fig.add_subplot(111)

    sns = _get_seaborn()
    if sns is not None:
        sns.histplot(confidences, bins=20, kde=True, color="steelblue", ax=ax)
    else:
        ax.hist(confidences, bins=20, color="steelblue", edgecolor="white")

    ax.set_title("Phân phối độ tin cậy mô hình", fontweight="bold")
    ax.set_xlabel("Độ tin cậy (Confidence Score)")
    ax.set_ylabel("Tần suất")
    fig.tight_layout()
    return _save_figure(fig, save_path)


def analyze_people(
    tracks_by_id: Mapping[int, PersonTrackHistory],
    output_dir: str | Path = "output",
    *,
    min_frames: int = 1,
) -> AnalysisReport | None:
    """Build normalized ``AnalysisReport`` from confirmed person tracks and write charts/exports."""
    if not tracks_by_id:
        return None

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    people: list[PersonAggregate] = []
    all_confidences: list[float] = []
    all_timeline: list[FrameObservation] = []

    threshold = max(1, int(min_frames))
    for pid in sorted(tracks_by_id.keys(), key=int):
        track = tracks_by_id[pid]
        if not isinstance(track, PersonTrackHistory):
            raise TypeError(f"Expected PersonTrackHistory for track {pid}, got {type(track).__name__}")
        if track.frames_seen < threshold:
            continue
        aggregate = track.to_aggregate()
        if aggregate is None:
            continue
        people.append(aggregate)
        all_confidences.extend(track.emotion_confs)
        all_timeline.extend(track.timeline)

    all_timeline.sort(key=lambda obs: (obs.frame, obs.person_id))
    report = AnalysisReport(
        people=people,
        timeline=all_timeline,
        emotion_confidences=all_confidences,
    )

    with (out_dir / "people_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(report.to_dict(), fh, ensure_ascii=False, indent=2)

    export_people_csv(report, out_dir)
    export_people_excel(report, out_dir)

    if people:
        _plot_counts_grid(people, out_dir / "statistics_counts.png")
        _plot_percent_grid(people, out_dir / "statistics_percent.png")
        plot_emotion_gender(people, out_dir / "emotion_gender.png")
        plot_emotion_gender_heatmap(people, out_dir / "emotion_gender_heatmap.png")
        plot_emotion_age_heatmap(people, out_dir / "emotion_age_heatmap.png")
        plot_emotion_race_heatmap(people, out_dir / "emotion_race_heatmap.png")

    if all_timeline:
        plot_emotion_timeline(all_timeline, out_dir / "emotion_timeline.png")
    if all_confidences:
        plot_confidence_distribution(all_confidences, out_dir / "emotion_confidence.png")

    return report
