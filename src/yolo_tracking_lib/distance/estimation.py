import math
from collections.abc import Sequence
from dataclasses import dataclass

from .camera import CameraIntrinsics
from .object_sizes import ObjectSizes


@dataclass(frozen=True)
class DistanceEstimate:
    depth: float
    distance: float
    position: tuple[float, float, float]
    dimension: str
    truncated: bool


class PinholeDistanceEstimator:
    def __init__(self, camera: CameraIntrinsics, object_sizes: ObjectSizes | None = None, edge_margin: float = 0.02):
        if not 0 <= edge_margin < 0.5:
            raise ValueError("edge_margin має бути часткою розміру кадру в межах від 0 до 0.5 (не включно)")
        self.camera = camera
        self.object_sizes = object_sizes if object_sizes is not None else ObjectSizes()
        self.edge_margin = edge_margin

    def estimate(self, class_name: str, box: Sequence[float],
                 frame_size: tuple[int, int] | None = None) -> DistanceEstimate | None:
        size = self.object_sizes.get(class_name)
        if size is None:
            return None

        x1, y1, x2, y2 = (float(value) for value in box)
        box_width, box_height = x2 - x1, y2 - y1
        if box_width <= 0 or box_height <= 0:
            raise ValueError(f"Некоректна рамка {tuple(box)}: x2 і y2 мають бути більшими за x1 і y1")

        camera = self.camera if frame_size is None else self.camera.scaled_to(*frame_size)
        margin_x, margin_y = camera.width * self.edge_margin, camera.height * self.edge_margin
        truncated_vertically = y1 <= margin_y or y2 >= camera.height - margin_y
        truncated_horizontally = x1 <= margin_x or x2 >= camera.width - margin_x

        candidates = []
        if size.height is not None:
            candidates.append(("height", camera.fy * size.height / box_height, truncated_vertically))
        if size.width is not None:
            candidates.append(("width", camera.fx * size.width / box_width, truncated_horizontally))
        dimension, depth, truncated = min(candidates, key=lambda candidate: candidate[2])

        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        position = ((center_x - camera.cx) * depth / camera.fx, (center_y - camera.cy) * depth / camera.fy, depth)
        return DistanceEstimate(depth, math.hypot(*position), position, dimension, truncated)
