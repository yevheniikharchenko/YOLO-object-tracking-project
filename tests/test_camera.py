import json
import math

import numpy as np
import pytest

from yolo_tracking_lib.distance.camera import CameraIntrinsics


def test_horizontal_fov_90_gives_half_width_focal_length():
    camera = CameraIntrinsics.from_fov(640, 480, horizontal_fov=90)
    assert camera.fx == pytest.approx(320)
    assert camera.fy == pytest.approx(320)
    assert (camera.cx, camera.cy) == (320, 240)


def test_fov_round_trip():
    camera = CameraIntrinsics.from_fov(1920, 1080, horizontal_fov=70, vertical_fov=43)
    assert camera.horizontal_fov == pytest.approx(70)
    assert camera.vertical_fov == pytest.approx(43)


def test_vertical_fov_only():
    camera = CameraIntrinsics.from_fov(640, 480, vertical_fov=90)
    assert camera.fx == pytest.approx(240)
    assert camera.fy == pytest.approx(240)


def test_diagonal_fov():
    camera = CameraIntrinsics.from_fov(1920, 1080, diagonal_fov=78)
    diagonal = math.hypot(1920, 1080)
    assert camera.fx == pytest.approx(diagonal / 2 / math.tan(math.radians(39)))
    assert camera.fx == camera.fy


@pytest.mark.parametrize("kwargs", [
    {},
    {"horizontal_fov": 0},
    {"horizontal_fov": 180},
    {"diagonal_fov": 78, "horizontal_fov": 70},
])
def test_invalid_fov(kwargs):
    with pytest.raises(ValueError):
        CameraIntrinsics.from_fov(640, 480, **kwargs)


def test_from_reference():
    camera = CameraIntrinsics.from_reference(640, 480, real_size=1.7, distance=3.0, pixel_size=340)
    assert camera.fx == pytest.approx(600)
    assert camera.fy == pytest.approx(600)


@pytest.mark.parametrize("args", [(0, 3, 340), (1.7, 0, 340), (1.7, 3, -1)])
def test_from_reference_rejects_non_positive(args):
    with pytest.raises(ValueError):
        CameraIntrinsics.from_reference(640, 480, *args)


def test_from_matrix_and_back():
    matrix = [[800, 0, 310], [0, 790, 250], [0, 0, 1]]
    camera = CameraIntrinsics.from_matrix(640, 480, matrix)
    assert (camera.fx, camera.fy, camera.cx, camera.cy) == (800, 790, 310, 250)
    np.testing.assert_allclose(camera.camera_matrix, matrix)


def test_from_matrix_rejects_wrong_shape():
    with pytest.raises(ValueError):
        CameraIntrinsics.from_matrix(640, 480, [[800, 0], [0, 800]])


@pytest.mark.parametrize("kwargs", [
    {"width": 0},
    {"height": -1},
    {"fx": 0},
    {"fy": -5},
])
def test_invalid_intrinsics(kwargs):
    values = {"width": 640, "height": 480, "fx": 500, "fy": 500, "cx": 320, "cy": 240} | kwargs
    with pytest.raises(ValueError):
        CameraIntrinsics(**values)


def test_from_dict_with_focal_length_only():
    camera = CameraIntrinsics.from_dict({"width": 640, "height": 480, "fx": 500})
    assert camera == CameraIntrinsics(640, 480, 500, 500, 320, 240)


def test_from_dict_with_fov():
    camera = CameraIntrinsics.from_dict({"width": 640, "height": 480, "horizontal_fov": 90})
    assert camera.fx == pytest.approx(320)


def test_from_dict_with_matrix():
    camera = CameraIntrinsics.from_dict({"width": 640, "height": 480,
                                         "camera_matrix": [[800, 0, 310], [0, 790, 250], [0, 0, 1]]})
    assert (camera.fx, camera.fy, camera.cx, camera.cy) == (800, 790, 310, 250)


@pytest.mark.parametrize("config", [
    {"height": 480, "fx": 500},
    {"width": 640, "height": 480},
    {"width": 640, "height": 480, "fy": 500},
    {"width": 640, "height": 480, "fx": 500, "horizontal_fov": 90},
    {"width": 640, "height": 480, "camera_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "diagonal_fov": 78},
])
def test_from_dict_rejects_invalid_config(config):
    with pytest.raises(ValueError):
        CameraIntrinsics.from_dict(config)


def test_file_round_trip(tmp_path):
    camera = CameraIntrinsics(1280, 720, 910.5, 905.25, 640.5, 359.75)
    path = tmp_path / "cameras" / "webcam.json"
    camera.to_file(path)
    assert CameraIntrinsics.from_file(path) == camera


def test_from_file_with_fov(tmp_path):
    path = tmp_path / "webcam.json"
    path.write_text(json.dumps({"width": 1920, "height": 1080, "diagonal_fov": 78}), encoding="utf-8")
    camera = CameraIntrinsics.from_file(path)
    assert camera == CameraIntrinsics.from_fov(1920, 1080, diagonal_fov=78)


@pytest.mark.parametrize("content", ["{not json", "[1, 2, 3]"])
def test_from_file_rejects_invalid_content(tmp_path, content):
    path = tmp_path / "webcam.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        CameraIntrinsics.from_file(path)


def test_scaled_to_keeps_fov():
    camera = CameraIntrinsics.from_fov(1920, 1080, horizontal_fov=70, vertical_fov=43)
    scaled = camera.scaled_to(1280, 720)
    assert (scaled.width, scaled.height) == (1280, 720)
    assert (scaled.cx, scaled.cy) == pytest.approx((640, 360))
    assert scaled.horizontal_fov == pytest.approx(70)
    assert scaled.vertical_fov == pytest.approx(43)


def test_scaled_to_same_size_returns_same_object():
    camera = CameraIntrinsics.from_fov(640, 480, horizontal_fov=60)
    assert camera.scaled_to(640, 480) is camera


def test_diagonal_fov_round_trip():
    camera = CameraIntrinsics.from_fov(1280, 720, diagonal_fov=78)
    assert camera.diagonal_fov == pytest.approx(78)
