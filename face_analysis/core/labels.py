"""Canonical label taxonomies and normalization rules shared across DetectFace."""

from __future__ import annotations

EMOTION_LABELS: list[str] = ["angry", "fear", "happy", "neutral", "sad", "surprise"]
IDX_TO_EMOTION: dict[int, str] = dict(enumerate(EMOTION_LABELS))
EMOTION_TO_IDX: dict[str, int] = {label: idx for idx, label in enumerate(EMOTION_LABELS)}

GENDER_LABELS: list[str] = ["Male", "Female"]
IDX_TO_GENDER: dict[int, str] = dict(enumerate(GENDER_LABELS))

RACE_LABELS: list[str] = ["White", "Black", "Latino_Hispanic", "Asian", "Indian"]
IDX_TO_RACE: dict[int, str] = dict(enumerate(RACE_LABELS))
RACE_ALIASES: dict[str, str] = {
    "Latino": "Latino_Hispanic",
    "Hispanic": "Latino_Hispanic",
}

AGE_LABELS: list[str] = ["0-9", "10-19", "20-29", "30-39", "40-59", "60+"]
IDX_TO_AGE: dict[int, str] = dict(enumerate(AGE_LABELS))


def normalize_race_label(label: str | None) -> str | None:
    """Normalize historical or display race aliases to the canonical FairFace taxonomy."""
    if label is None:
        return None
    cleaned = str(label).strip()
    if not cleaned:
        return None
    return RACE_ALIASES.get(cleaned, cleaned)
