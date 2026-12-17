import math

import pytest

from yolo_tracking_lib.distance.estimation import DistanceEstimate
from yolo_tracking_lib.distance.meter import DistanceMeasurement
from yolo_tracking_lib.distance.pairs import (
    PairSettings,
    compute_pair_distances,
    floor_distance,
    select_pairs_to_show,
)


def estimate(x, y, z, truncated=False):
    return DistanceEstimate(z, math.sqrt(x * x + y * y + z * z), (x, y, z), "height", truncated)


def measurement(x, y, z, truncated=False, raw=None):
    smoothed = estimate(x, y, z, truncated)
    return DistanceMeasurement(estimate(*raw, truncated) if raw else smoothed, smoothed)


def test_floor_distance_ignores_height():
    assert floor_distance((0, -1.0, 3), (4, 0.5, 6)) == pytest.approx(5)


def test_all_pairs_are_computed_once_with_ordered_ids():
    objects = {3: (0, measurement(0, 0, 2)), 1: (0, measurement(1, 0, 2)), 2: (2, measurement(0, 0, 5))}
    pairs = compute_pair_distances(objects, PairSettings())
    assert [(pair.id_a, pair.id_b) for pair in pairs] == [(1, 2), (1, 3), (2, 3)]
    pair_1_3 = pairs[1]
    assert (pair_1_3.class_id_a, pair_1_3.class_id_b) == (0, 0)
    assert pair_1_3.distance == pytest.approx(1)


def test_less_than_two_objects_give_no_pairs():
    assert compute_pair_distances({}, PairSettings()) == []
    assert compute_pair_distances({1: (0, measurement(0, 0, 2))}, PairSettings()) == []


def test_raw_and_smoothed_distances():
    objects = {1: (0, measurement(0, 0, 2, raw=(0, 0, 2.5))), 2: (0, measurement(0, 0, 4))}
    pair = compute_pair_distances(objects, PairSettings())[0]
    assert pair.distance == pytest.approx(2)
    assert pair.raw_distance == pytest.approx(1.5)


def test_pair_with_truncated_object_is_unreliable():
    objects = {1: (0, measurement(0, 0, 2, truncated=True)), 2: (0, measurement(0, 0, 4)), 3: (0, measurement(1, 0, 4))}
    pairs = {(pair.id_a, pair.id_b): pair for pair in compute_pair_distances(objects, PairSettings())}
    assert pairs[(1, 2)].unreliable
    assert pairs[(1, 3)].unreliable
    assert not pairs[(2, 3)].unreliable


def test_class_filter():
    objects = {1: (0, measurement(0, 0, 2)), 2: (2, measurement(0, 0, 5)), 3: (0, measurement(1, 0, 2))}
    pairs = compute_pair_distances(objects, PairSettings(class_ids=[0]))
    assert [(pair.id_a, pair.id_b) for pair in pairs] == [(1, 3)]


def test_max_distance_filter_uses_smoothed_distance():
    objects = {1: (0, measurement(0, 0, 2, raw=(0, 0, 10))), 2: (0, measurement(1, 0, 2)), 3: (0, measurement(0, 0, 9))}
    pairs = compute_pair_distances(objects, PairSettings(max_distance=1.5))
    assert [(pair.id_a, pair.id_b) for pair in pairs] == [(1, 2)]


def test_nearest_mode_keeps_nearest_pair_for_each_object():
    objects = {
        1: (0, measurement(0, 0, 2)),
        2: (0, measurement(1, 0, 2)),
        3: (0, measurement(5, 0, 2)),
        4: (0, measurement(7, 0, 2)),
        5: (0, measurement(20, 0, 2)),
    }
    pairs = compute_pair_distances(objects, PairSettings())
    shown = select_pairs_to_show(pairs, "nearest")
    assert sorted((pair.id_a, pair.id_b) for pair in shown) == [(1, 2), (3, 4), (4, 5)]


def test_all_mode_shows_every_pair():
    objects = {obj_id: (0, measurement(obj_id, 0, 2)) for obj_id in range(4)}
    pairs = compute_pair_distances(objects, PairSettings(mode="all"))
    assert select_pairs_to_show(pairs, "all") == pairs
    assert len(pairs) == 6


@pytest.mark.parametrize("kwargs", [{"mode": "closest"}, {"max_distance": 0}, {"max_distance": -1}])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        PairSettings(**kwargs)
