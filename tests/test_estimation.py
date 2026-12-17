import math

import pytest

from yolo_tracking_lib.distance.camera import CameraIntrinsics
from yolo_tracking_lib.distance.estimation import PinholeDistanceEstimator
from yolo_tracking_lib.distance.object_sizes import ObjectSize, ObjectSizes

CAMERA = CameraIntrinsics(640, 480, 500, 500, 320, 240)
SIZES = ObjectSizes({
    "person": ObjectSize(height=1.7, width=0.5),
    "pole": ObjectSize(height=2.0),
    "sign": ObjectSize(width=0.8),
}, include_defaults=False)


@pytest.fixture
def estimator():
    return PinholeDistanceEstimator(CAMERA, SIZES)


def project(depth, x, y, real_width, real_height, camera=CAMERA):
    center_x = camera.cx + camera.fx * x / depth
    center_y = camera.cy + camera.fy * y / depth
    half_width = camera.fx * real_width / depth / 2
    half_height = camera.fy * real_height / depth / 2
    return center_x - half_width, center_y - half_height, center_x + half_width, center_y + half_height


def test_height_is_preferred(estimator):
    result = estimator.estimate("person", (300, 70, 350, 410))
    assert result.dimension == "height"
    assert result.depth == pytest.approx(500 * 1.7 / 340)
    assert not result.truncated


def test_object_in_center_distance_equals_depth(estimator):
    result = estimator.estimate("person", project(5.0, 0, 0, 0.5, 1.7))
    assert result.depth == pytest.approx(5.0)
    assert result.distance == pytest.approx(5.0)
    assert result.position == pytest.approx((0, 0, 5.0))


def test_off_center_position_is_recovered(estimator):
    result = estimator.estimate("person", project(4.0, 1.2, -0.3, 0.5, 1.7))
    assert result.position == pytest.approx((1.2, -0.3, 4.0))
    assert result.distance == pytest.approx(math.sqrt(1.2 ** 2 + 0.3 ** 2 + 4.0 ** 2))


def test_distance_is_inversely_proportional_to_box_height(estimator):
    near = estimator.estimate("pole", (300, 100, 320, 300))
    far = estimator.estimate("pole", (300, 150, 320, 250))
    assert far.depth == pytest.approx(2 * near.depth)


def test_width_is_used_when_height_is_unknown(estimator):
    result = estimator.estimate("sign", (280, 200, 360, 260))
    assert result.dimension == "width"
    assert result.depth == pytest.approx(500 * 0.8 / 80)


def test_width_is_used_when_height_is_truncated(estimator):
    result = estimator.estimate("person", (300, 0, 350, 300))
    assert result.dimension == "width"
    assert result.depth == pytest.approx(500 * 0.5 / 50)
    assert not result.truncated


def test_truncated_height_without_alternative(estimator):
    result = estimator.estimate("pole", (300, 200, 320, 480))
    assert result.dimension == "height"
    assert result.truncated


def test_both_dimensions_truncated_falls_back_to_height(estimator):
    result = estimator.estimate("person", (0, 0, 100, 300))
    assert result.dimension == "height"
    assert result.truncated


def test_edge_margin_is_relative_to_frame_size():
    box = (300, 8, 320, 300)
    assert PinholeDistanceEstimator(CAMERA, SIZES, edge_margin=0.01).estimate("pole", box).truncated is False
    assert PinholeDistanceEstimator(CAMERA, SIZES, edge_margin=0.02).estimate("pole", box).truncated is True


def test_box_ending_slightly_before_edge_is_truncated(estimator):
    assert estimator.estimate("pole", (300, 200, 320, 475)).truncated
    assert estimator.estimate("pole", (300, 200, 320, 460)).truncated is False


def test_zero_edge_margin_requires_touching_edge():
    estimator = PinholeDistanceEstimator(CAMERA, SIZES, edge_margin=0)
    assert estimator.estimate("pole", (300, 200, 320, 479)).truncated is False
    assert estimator.estimate("pole", (300, 200, 320, 480)).truncated is True


def test_unknown_class_returns_none(estimator):
    assert estimator.estimate("kite", (300, 100, 350, 200)) is None


def test_default_object_sizes_are_used():
    estimator = PinholeDistanceEstimator(CAMERA)
    result = estimator.estimate("person", (300, 70, 350, 410))
    assert result.depth == pytest.approx(500 * 1.70 / 340)


@pytest.mark.parametrize("box", [(300, 100, 300, 200), (300, 200, 350, 100)])
def test_invalid_box(estimator, box):
    with pytest.raises(ValueError):
        estimator.estimate("person", box)


def test_frame_size_scales_camera(estimator):
    box_full = project(5.0, 0.5, 0.2, 0.5, 1.7)
    box_half = tuple(value / 2 for value in box_full)
    full = estimator.estimate("person", box_full)
    half = estimator.estimate("person", box_half, frame_size=(320, 240))
    assert half.position == pytest.approx(full.position)


def test_frame_size_affects_truncation(estimator):
    box = (100, 50, 120, 240)
    assert not estimator.estimate("pole", box).truncated
    assert estimator.estimate("pole", box, frame_size=(320, 240)).truncated


@pytest.mark.parametrize("edge_margin", [-0.01, 0.5, 2])
def test_invalid_edge_margin(edge_margin):
    with pytest.raises(ValueError):
        PinholeDistanceEstimator(CAMERA, SIZES, edge_margin=edge_margin)
