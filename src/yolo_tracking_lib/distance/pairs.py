import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from itertools import combinations

from .meter import DistanceMeasurement

PAIR_MODES = ("nearest", "all")


@dataclass(frozen=True)
class PairSettings:
    mode: str = "nearest"
    class_ids: Collection[int] | None = None
    max_distance: float | None = None

    def __post_init__(self):
        if self.mode not in PAIR_MODES:
            raise ValueError(f"Невідомий режим пар {self.mode!r}, доступні: {', '.join(PAIR_MODES)}")
        if self.max_distance is not None and self.max_distance <= 0:
            raise ValueError("max_distance має бути більшим за 0")
        if self.class_ids is not None:
            object.__setattr__(self, "class_ids", frozenset(self.class_ids))


@dataclass(frozen=True)
class PairDistance:
    id_a: int
    class_id_a: int
    id_b: int
    class_id_b: int
    distance: float
    raw_distance: float
    unreliable: bool


def floor_distance(position_a: tuple[float, float, float], position_b: tuple[float, float, float]) -> float:
    return math.hypot(position_a[0] - position_b[0], position_a[2] - position_b[2])


def compute_pair_distances(objects: Mapping[int, tuple[int, DistanceMeasurement]],
                           settings: PairSettings) -> list[PairDistance]:
    candidates = sorted(
        (obj_id, class_id, measurement) for obj_id, (class_id, measurement) in objects.items()
        if settings.class_ids is None or class_id in settings.class_ids
    )
    pairs = []
    for (id_a, class_a, measurement_a), (id_b, class_b, measurement_b) in combinations(candidates, 2):
        distance = floor_distance(measurement_a.smoothed.position, measurement_b.smoothed.position)
        if settings.max_distance is not None and distance > settings.max_distance:
            continue
        pairs.append(PairDistance(
            id_a, class_a, id_b, class_b, distance,
            floor_distance(measurement_a.raw.position, measurement_b.raw.position),
            measurement_a.raw.truncated or measurement_b.raw.truncated,
        ))
    return pairs


def select_pairs_to_show(pairs: list[PairDistance], mode: str) -> list[PairDistance]:
    if mode == "all":
        return list(pairs)
    nearest = {}
    for pair in pairs:
        for obj_id in (pair.id_a, pair.id_b):
            if obj_id not in nearest or pair.distance < nearest[obj_id].distance:
                nearest[obj_id] = pair
    return list(dict.fromkeys(nearest.values()))
