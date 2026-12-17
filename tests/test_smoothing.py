import numpy as np
import pytest

from yolo_tracking_lib.distance.smoothing import (
    ExponentialSmoother,
    KalmanSmoother,
    MovingAverageSmoother,
    Smoother,
)

ALL_SMOOTHERS = [MovingAverageSmoother, ExponentialSmoother, KalmanSmoother]


def test_smoother_is_abstract():
    with pytest.raises(TypeError):
        Smoother()


@pytest.mark.parametrize("smoother_class", ALL_SMOOTHERS)
def test_first_value_is_returned_unchanged(smoother_class):
    smoother = smoother_class()
    assert smoother.update(1, 7.5, 0) == 7.5


@pytest.mark.parametrize("smoother_class", ALL_SMOOTHERS)
def test_constant_values_stay_constant(smoother_class):
    smoother = smoother_class()
    results = [smoother.update(1, 4.0, frame_id) for frame_id in range(20)]
    assert results == pytest.approx([4.0] * 20)


@pytest.mark.parametrize("smoother_class", ALL_SMOOTHERS)
def test_keys_are_independent(smoother_class):
    smoother = smoother_class()
    smoother.update(1, 0.0, 0)
    smoother.update(2, 100.0, 0)
    assert smoother.update(1, 0.0, 1) == pytest.approx(0.0)
    assert smoother.update(2, 100.0, 1) == pytest.approx(100.0)


@pytest.mark.parametrize("smoother_class", ALL_SMOOTHERS)
def test_tuple_keys_for_object_pairs(smoother_class):
    smoother = smoother_class()
    smoother.update((1, 2), 3.0, 0)
    assert (1, 2) in smoother
    assert (2, 1) not in smoother


@pytest.mark.parametrize("smoother_class", ALL_SMOOTHERS)
def test_long_gap_resets_state(smoother_class):
    smoother = smoother_class(max_gap=5)
    for frame_id in range(10):
        smoother.update(1, 0.0, frame_id)
    assert smoother.update(1, 50.0, 20) == 50.0


@pytest.mark.parametrize("smoother_class", ALL_SMOOTHERS)
def test_reset_forgets_key(smoother_class):
    smoother = smoother_class()
    smoother.update(1, 0.0, 0)
    smoother.reset(1)
    assert 1 not in smoother
    assert smoother.update(1, 9.0, 1) == 9.0


@pytest.mark.parametrize("smoother_class", ALL_SMOOTHERS)
def test_frame_id_must_increase(smoother_class):
    smoother = smoother_class()
    smoother.update(1, 0.0, 5)
    with pytest.raises(ValueError):
        smoother.update(1, 0.0, 5)
    with pytest.raises(ValueError):
        smoother.update(1, 0.0, 4)


@pytest.mark.parametrize("smoother_class", ALL_SMOOTHERS)
def test_noise_is_reduced(smoother_class):
    rng = np.random.default_rng(0)
    measurements = 10.0 + rng.normal(0.0, 0.5, size=300)
    smoother = smoother_class()
    smoothed = np.array([smoother.update(1, value, frame_id) for frame_id, value in enumerate(measurements)])
    raw_error = np.abs(measurements[50:] - 10.0).mean()
    smoothed_error = np.abs(smoothed[50:] - 10.0).mean()
    assert smoothed_error < raw_error / 2


def test_moving_average_uses_last_window_values():
    smoother = MovingAverageSmoother(window=3)
    results = [smoother.update(1, value, frame_id) for frame_id, value in enumerate([3.0, 6.0, 9.0, 12.0])]
    assert results == pytest.approx([3.0, 4.5, 6.0, 9.0])


def test_exponential_formula():
    smoother = ExponentialSmoother(alpha=0.5)
    smoother.update(1, 0.0, 0)
    assert smoother.update(1, 10.0, 1) == pytest.approx(5.0)


def test_exponential_accounts_for_skipped_frames():
    skipped = ExponentialSmoother(alpha=0.3)
    skipped.update(1, 0.0, 0)
    result_with_gap = skipped.update(1, 10.0, 3)

    consecutive = ExponentialSmoother(alpha=0.3)
    consecutive.update(1, 0.0, 0)
    for frame_id in range(1, 4):
        result_consecutive = consecutive.update(1, 10.0, frame_id)

    assert result_with_gap == pytest.approx(result_consecutive)


def test_kalman_follows_linear_motion_without_lag():
    kalman = KalmanSmoother()
    exponential = ExponentialSmoother(alpha=0.3)
    for frame_id in range(100):
        distance = 20.0 - 0.1 * frame_id
        kalman_result = kalman.update(1, distance, frame_id)
        exponential_result = exponential.update(1, distance, frame_id)
    true_distance = 20.0 - 0.1 * 99
    assert kalman_result == pytest.approx(true_distance, abs=0.05)
    assert abs(kalman_result - true_distance) < abs(exponential_result - true_distance)
    assert kalman.velocity(1) == pytest.approx(-0.1, abs=0.01)


def test_kalman_velocity_of_unknown_key_is_none():
    assert KalmanSmoother().velocity(42) is None


@pytest.mark.parametrize("window", [0, -2])
def test_moving_average_rejects_invalid_window(window):
    with pytest.raises(ValueError):
        MovingAverageSmoother(window=window)


@pytest.mark.parametrize("alpha", [0, -0.1, 1.5])
def test_exponential_rejects_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        ExponentialSmoother(alpha=alpha)


@pytest.mark.parametrize("kwargs", [{"process_noise": 0}, {"measurement_noise": -1}])
def test_kalman_rejects_invalid_noise(kwargs):
    with pytest.raises(ValueError):
        KalmanSmoother(**kwargs)


@pytest.mark.parametrize("max_gap", [0, -3])
def test_invalid_max_gap(max_gap):
    with pytest.raises(ValueError):
        ExponentialSmoother(max_gap=max_gap)
