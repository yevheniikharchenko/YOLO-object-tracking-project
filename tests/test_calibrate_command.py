import json

import pytest

from yolo_tracking_lib.cli import main
from yolo_tracking_lib.distance.camera import CameraIntrinsics


def test_calibrate_creates_camera_config(tmp_path, capsys):
    main(["calibrate", "my_webcam", "--real-size", "1.78", "--distance", "3", "--pixel-size", "290",
          "--output-dir", str(tmp_path)])
    camera = CameraIntrinsics.from_file(tmp_path / "my_webcam.json")
    assert (camera.width, camera.height) == (640, 480)
    assert camera.fy == pytest.approx(290 * 3 / 1.78)
    assert camera.fx == camera.fy
    output = capsys.readouterr().out
    assert "my_webcam.json" in output
    assert "--camera-config my_webcam.json" in output


def test_calibrate_uses_median_and_frame_size(tmp_path):
    main(["calibrate", "hd.json", "--real-size", "1.7", "--distance", "2", "--pixel-size", "400", "410", "600",
          "--width", "1280", "--height", "720", "--output-dir", str(tmp_path)])
    config = json.loads((tmp_path / "hd.json").read_text(encoding="utf-8"))
    assert (config["width"], config["height"]) == (1280, 720)
    assert config["fy"] == pytest.approx(410 * 2 / 1.7)
    assert (config["cx"], config["cy"]) == (640, 360)


def test_calibrated_camera_gives_reference_distance(tmp_path):
    from yolo_tracking_lib.distance.estimation import PinholeDistanceEstimator

    main(["calibrate", "cam", "--real-size", "1.78", "--distance", "3", "--pixel-size", "290",
          "--output-dir", str(tmp_path)])
    estimator = PinholeDistanceEstimator(CameraIntrinsics.from_file(tmp_path / "cam.json"))
    sizes = estimator.object_sizes
    box = (300, 100, 340, 100 + 290 * sizes["person"].height / 1.78)
    assert estimator.estimate("person", box).depth == pytest.approx(3.0)


def test_calibrate_does_not_overwrite_without_force(tmp_path, capsys):
    def calibrate(pixel_size, *extra):
        main(["calibrate", "cam", "--real-size", "1.78", "--distance", "3", "--pixel-size", pixel_size,
              "--output-dir", str(tmp_path), *extra])

    calibrate("290")
    with pytest.raises(SystemExit):
        calibrate("300")
    assert "--force" in capsys.readouterr().err
    assert CameraIntrinsics.from_file(tmp_path / "cam.json").fy == pytest.approx(290 * 3 / 1.78)

    calibrate("300", "--force")
    assert CameraIntrinsics.from_file(tmp_path / "cam.json").fy == pytest.approx(300 * 3 / 1.78)


@pytest.mark.parametrize("extra, message", [
    (["--pixel-size", "500"], "перевищувати"),
    (["--pixel-size", "0"], "більшим за 0"),
    (["--pixel-size", "290", "--distance", "-1"], "більшим за 0"),
])
def test_calibrate_rejects_invalid_values(tmp_path, capsys, extra, message):
    args = ["calibrate", "cam", "--real-size", "1.78", "--distance", "3", "--output-dir", str(tmp_path)] + extra
    with pytest.raises(SystemExit):
        main(args)
    assert message in capsys.readouterr().err
    assert not (tmp_path / "cam.json").exists()


def test_calibrate_rejects_path_in_name(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["calibrate", "sub/cam", "--real-size", "1.78", "--distance", "3", "--pixel-size", "290",
              "--output-dir", str(tmp_path)])
    assert "--output-dir" in capsys.readouterr().err
