from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, replace

from .camera import CameraIntrinsics
from .estimation import DistanceEstimate, PinholeDistanceEstimator
from .object_sizes import ObjectSizes
from .smoothing import Smoother


@dataclass(frozen=True)
class DistanceMeasurement:
    raw: DistanceEstimate
    smoothed: DistanceEstimate


class ObjectDistanceMeter:
    def __init__(self, camera_config: Mapping, object_sizes: ObjectSizes | None = None,
                 smoother: Smoother | None = None, edge_margin: float = 0.02):
        if not 0 <= edge_margin < 0.5:
            raise ValueError("edge_margin має бути часткою розміру кадру в межах від 0 до 0.5 (не включно)")
        self.camera_config = dict(camera_config)
        self.object_sizes = object_sizes if object_sizes is not None else ObjectSizes()
        self.smoother = smoother
        self.edge_margin = edge_margin
        self._estimators = {}
        CameraIntrinsics.from_dict({"width": 640, "height": 480} | self.camera_config)

    def get_camera(self, frame_size: tuple[int, int]) -> CameraIntrinsics:
        return self._get_estimator(frame_size).camera

    def measure(self, key: Hashable, class_name: str, box: Sequence[float], frame_id: int,
                frame_size: tuple[int, int]) -> DistanceMeasurement | None:
        raw = self._get_estimator(frame_size).estimate(class_name, box)
        if raw is None:
            return None
        if self.smoother is None or raw.truncated:
            return DistanceMeasurement(raw, raw)

        smoothed_depth = self.smoother.update(key, raw.depth, frame_id)
        ratio = smoothed_depth / raw.depth
        smoothed = replace(raw, depth=smoothed_depth, distance=raw.distance * ratio,
                           position=tuple(coordinate * ratio for coordinate in raw.position))
        return DistanceMeasurement(raw, smoothed)

    def _get_estimator(self, frame_size: tuple[int, int]) -> PinholeDistanceEstimator:
        frame_size = (int(frame_size[0]), int(frame_size[1]))
        estimator = self._estimators.get(frame_size)
        if estimator is None:
            config = {"width": frame_size[0], "height": frame_size[1]} | self.camera_config
            camera = CameraIntrinsics.from_dict(config).scaled_to(*frame_size)
            estimator = PinholeDistanceEstimator(camera, self.object_sizes, self.edge_margin)
            self._estimators[frame_size] = estimator
        return estimator
