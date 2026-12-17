import pytest

from yolo_tracking_lib.distance.meter import ObjectDistanceMeter
from yolo_tracking_lib.distance.object_sizes import ObjectSize, ObjectSizes
from yolo_tracking_lib.distance.smoothing import ExponentialSmoother

SIZES = ObjectSizes({"pole": ObjectSize(height=2.0)}, include_defaults=False)
CAMERA_CONFIG = {"width": 640, "height": 480, "fx": 500, "fy": 500}


def box_at(depth, frame_height=480, focal_length=500, x=300):
    half_height = focal_length * 2.0 / depth / 2
    return x, frame_height / 2 - half_height, x + 20, frame_height / 2 + half_height


def test_without_smoother_raw_and_smoothed_are_equal():
    meter = ObjectDistanceMeter(CAMERA_CONFIG, SIZES)
    result = meter.measure(1, "pole", box_at(5.0), 0, (640, 480))
    assert result.raw == result.smoothed
    assert result.raw.depth == pytest.approx(5.0)


def test_unknown_class_returns_none():
    meter = ObjectDistanceMeter(CAMERA_CONFIG, SIZES)
    assert meter.measure(1, "kite", box_at(5.0), 0, (640, 480)) is None


def test_smoothing_is_applied_per_key():
    meter = ObjectDistanceMeter(CAMERA_CONFIG, SIZES, ExponentialSmoother(alpha=0.5))
    meter.measure(1, "pole", box_at(4.0), 0, (640, 480))
    meter.measure(2, "pole", box_at(8.0), 0, (640, 480))
    first = meter.measure(1, "pole", box_at(5.0), 1, (640, 480))
    second = meter.measure(2, "pole", box_at(8.0), 1, (640, 480))
    assert first.raw.depth == pytest.approx(5.0)
    assert first.smoothed.depth == pytest.approx(4.5)
    assert second.smoothed.depth == pytest.approx(8.0)


def test_smoothed_position_is_scaled_consistently():
    meter = ObjectDistanceMeter(CAMERA_CONFIG, SIZES, ExponentialSmoother(alpha=0.5))
    meter.measure(1, "pole", box_at(4.0, x=500), 0, (640, 480))
    result = meter.measure(1, "pole", box_at(6.0, x=500), 1, (640, 480))
    ratio = result.smoothed.depth / result.raw.depth
    assert result.smoothed.depth == pytest.approx(5.0)
    assert result.smoothed.position == pytest.approx(tuple(value * ratio for value in result.raw.position))
    assert result.smoothed.distance == pytest.approx(result.raw.distance * ratio)


def test_truncated_values_are_not_smoothed():
    meter = ObjectDistanceMeter(CAMERA_CONFIG, SIZES, ExponentialSmoother(alpha=0.5))
    meter.measure(1, "pole", box_at(4.0), 0, (640, 480))
    truncated = meter.measure(1, "pole", (300, 300, 320, 480), 1, (640, 480))
    assert truncated.raw.truncated
    assert truncated.smoothed == truncated.raw
    after = meter.measure(1, "pole", box_at(6.0), 2, (640, 480))
    assert after.smoothed.depth == pytest.approx(4.0 + (6.0 - 4.0) * 0.75)


def test_camera_config_without_size_uses_frame_size():
    meter = ObjectDistanceMeter({"horizontal_fov": 90}, SIZES)
    assert meter.get_camera((640, 480)).fx == pytest.approx(320)
    assert meter.get_camera((1280, 720)).fx == pytest.approx(640)


def test_camera_config_is_scaled_to_frame_size():
    meter = ObjectDistanceMeter(CAMERA_CONFIG, SIZES)
    camera = meter.get_camera((320, 240))
    assert (camera.width, camera.height, camera.fx, camera.cx) == (320, 240, 250, 160)
    full = meter.measure(1, "pole", box_at(5.0), 0, (640, 480))
    half = meter.measure(2, "pole", tuple(value / 2 for value in box_at(5.0)), 0, (320, 240))
    assert half.raw.position == pytest.approx(full.raw.position)


@pytest.mark.parametrize("config", [{}, {"fx": -1}, {"horizontal_fov": 200}])
def test_invalid_camera_config_fails_early(config):
    with pytest.raises(ValueError):
        ObjectDistanceMeter(config, SIZES)


@pytest.mark.parametrize("edge_margin", [-0.01, 0.5])
def test_invalid_edge_margin(edge_margin):
    with pytest.raises(ValueError):
        ObjectDistanceMeter(CAMERA_CONFIG, SIZES, edge_margin=edge_margin)
