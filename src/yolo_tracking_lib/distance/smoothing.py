from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Hashable

import numpy as np


class Smoother(ABC):
    def __init__(self, max_gap: int | None = 30):
        if max_gap is not None and max_gap < 1:
            raise ValueError("max_gap має бути не меншим за 1 або None")
        self.max_gap = max_gap
        self._last_frame_ids = {}

    def update(self, key: Hashable, value: float, frame_id: int) -> float:
        last_frame_id = self._last_frame_ids.get(key)
        if last_frame_id is not None and frame_id <= last_frame_id:
            raise ValueError(f"frame_id {frame_id} для ключа {key!r} не більший за попередній ({last_frame_id})")

        if last_frame_id is not None and self.max_gap is not None and frame_id - last_frame_id > self.max_gap:
            self.reset(key)
            last_frame_id = None

        self._last_frame_ids[key] = frame_id
        if last_frame_id is None:
            return self._start(key, float(value))
        return self._update(key, float(value), frame_id - last_frame_id)

    def reset(self, key: Hashable):
        self._last_frame_ids.pop(key, None)
        self._reset(key)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._last_frame_ids

    @abstractmethod
    def _start(self, key: Hashable, value: float) -> float:
        pass

    @abstractmethod
    def _update(self, key: Hashable, value: float, gap: int) -> float:
        pass

    @abstractmethod
    def _reset(self, key: Hashable):
        pass


class MovingAverageSmoother(Smoother):
    def __init__(self, window: int = 5, max_gap: int | None = 30):
        super().__init__(max_gap)
        if window < 1:
            raise ValueError("window має бути не меншим за 1")
        self.window = window
        self._values = {}

    def _start(self, key: Hashable, value: float) -> float:
        self._values[key] = deque([value], maxlen=self.window)
        return value

    def _update(self, key: Hashable, value: float, gap: int) -> float:
        values = self._values[key]
        values.append(value)
        return sum(values) / len(values)

    def _reset(self, key: Hashable):
        self._values.pop(key, None)


class ExponentialSmoother(Smoother):
    def __init__(self, alpha: float = 0.3, max_gap: int | None = 30):
        super().__init__(max_gap)
        if not 0 < alpha <= 1:
            raise ValueError("alpha має бути в межах від 0 (не включно) до 1")
        self.alpha = alpha
        self._values = {}

    def _start(self, key: Hashable, value: float) -> float:
        self._values[key] = value
        return value

    def _update(self, key: Hashable, value: float, gap: int) -> float:
        effective_alpha = 1 - (1 - self.alpha) ** gap
        smoothed = effective_alpha * value + (1 - effective_alpha) * self._values[key]
        self._values[key] = smoothed
        return smoothed

    def _reset(self, key: Hashable):
        self._values.pop(key, None)


class KalmanSmoother(Smoother):
    def __init__(self, process_noise: float = 0.001, measurement_noise: float = 1.0, max_gap: int | None = 30):
        super().__init__(max_gap)
        if process_noise <= 0 or measurement_noise <= 0:
            raise ValueError("process_noise і measurement_noise мають бути більшими за 0")
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self._states = {}

    def velocity(self, key: Hashable) -> float | None:
        state = self._states.get(key)
        return None if state is None else float(state[0][1])

    def _start(self, key: Hashable, value: float) -> float:
        x = np.array([value, 0.0])
        p = np.diag([self.measurement_noise, self.measurement_noise])
        self._states[key] = (x, p)
        return value

    def _update(self, key: Hashable, value: float, gap: int) -> float:
        x, p = self._states[key]
        dt = float(gap)

        f = np.array([[1.0, dt], [0.0, 1.0]])
        q = self.process_noise * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        x = f @ x
        p = f @ p @ f.T + q

        h = np.array([1.0, 0.0])
        innovation = value - h @ x
        innovation_variance = h @ p @ h + self.measurement_noise
        gain = p @ h / innovation_variance
        x = x + gain * innovation
        p = (np.eye(2) - np.outer(gain, h)) @ p

        self._states[key] = (x, p)
        return float(x[0])

    def _reset(self, key: Hashable):
        self._states.pop(key, None)
