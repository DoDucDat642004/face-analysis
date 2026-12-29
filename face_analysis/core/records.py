"""Typed domain models separating per-person entity grain from per-frame observations."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from face_analysis.core.labels import normalize_race_label


def majority_vote(values: list[str]) -> str | None:
    """Return the modal non-empty label with deterministic alphabetical tie-breaking."""
    cleaned = [str(v) for v in values if v is not None and str(v) != ""]
    if not cleaned:
        return None
    counts = Counter(cleaned)
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


@dataclass(frozen=True)
class FrameObservation:
    """Single frame-level emotion observation for a tracked person."""

    person_id: int
    frame: int
    time: float
    emotion: str
    confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PersonAggregate:
    """Aggregated entity-level demographic and emotion summary for one person."""

    person_id: int
    emotion: str | None
    gender: str | None
    race: str | None
    age: str | None
    mean_emotion_conf: float | None
    frames_seen: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PersonTrackHistory:
    """Mutable session accumulator for all observations belonging to one person ID."""

    person_id: int
    emotions: list[str] = field(default_factory=list)
    emotion_confs: list[float] = field(default_factory=list)
    genders: list[str] = field(default_factory=list)
    races: list[str] = field(default_factory=list)
    ages: list[str] = field(default_factory=list)
    timeline: list[FrameObservation] = field(default_factory=list)

    def record(
        self,
        emotion: str | None,
        emotion_conf: float | None,
        gender: str | None,
        race: str | None,
        age: str | None,
        *,
        frame: int | None = None,
        time_sec: float | None = None,
    ) -> None:
        if emotion is not None:
            self.emotions.append(str(emotion))
        if emotion_conf is not None:
            self.emotion_confs.append(float(emotion_conf))
        if gender is not None:
            self.genders.append(str(gender))
        norm_race = normalize_race_label(race)
        if norm_race is not None:
            self.races.append(norm_race)
        if age is not None:
            self.ages.append(str(age))
        if frame is not None and emotion is not None:
            self.timeline.append(
                FrameObservation(
                    person_id=int(self.person_id),
                    frame=int(frame),
                    time=float(time_sec if time_sec is not None else 0.0),
                    emotion=str(emotion),
                    confidence=float(emotion_conf) if emotion_conf is not None else None,
                )
            )

    @property
    def frames_seen(self) -> int:
        return max(
            len(self.emotions),
            len(self.genders),
            len(self.races),
            len(self.ages),
            len(self.timeline),
        )

    def to_aggregate(self) -> PersonAggregate | None:
        maj_emotion = majority_vote(self.emotions)
        maj_gender = majority_vote(self.genders)
        maj_race = majority_vote(self.races)
        maj_age = majority_vote(self.ages)
        if all(v is None for v in (maj_emotion, maj_gender, maj_race, maj_age)):
            return None
        mean_conf = (
            round(sum(self.emotion_confs) / len(self.emotion_confs), 6)
            if self.emotion_confs
            else None
        )
        return PersonAggregate(
            person_id=int(self.person_id),
            emotion=maj_emotion,
            gender=maj_gender,
            race=maj_race,
            age=maj_age,
            mean_emotion_conf=mean_conf,
            frames_seen=self.frames_seen,
        )


@dataclass(frozen=True)
class AnalysisReport:
    """Normalized analysis output keeping entity grain and event grain strictly distinct."""

    people: list[PersonAggregate]
    timeline: list[FrameObservation]
    emotion_confidences: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "people": [p.to_dict() for p in self.people],
            "timeline": [t.to_dict() for t in self.timeline],
        }
