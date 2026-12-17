import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

FOV_KEYS = ("horizontal_fov", "vertical_fov", "diagonal_fov")
MATRIX_KEYS = ("fx", "fy", "cx", "cy")


def _focal_length(size: float, fov_degrees: float) -> float:
    if not 0 < fov_degrees < 180:
        raise ValueError(f"Кут огляду має бути в межах (0, 180) градусів, отримано {fov_degrees}")
    return size / 2 / math.tan(math.radians(fov_degrees) / 2)


def _fov(size: float, focal_length: float) -> float:
    return math.degrees(2 * math.atan(size / 2 / focal_length))


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Розмір кадру має бути додатним, отримано {self.width}x{self.height}")
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError(f"Фокусна відстань має бути додатною, отримано fx={self.fx}, fy={self.fy}")

    @classmethod
    def from_fov(cls, width: int, height: int,
                 horizontal_fov: float | None = None,
                 vertical_fov: float | None = None,
                 diagonal_fov: float | None = None) -> "CameraIntrinsics":
        if diagonal_fov is not None:
            if horizontal_fov is not None or vertical_fov is not None:
                raise ValueError("Діагональний кут огляду не можна поєднувати з горизонтальним чи вертикальним")
            fx = fy = _focal_length(math.hypot(width, height), diagonal_fov)
        elif horizontal_fov is not None:
            fx = _focal_length(width, horizontal_fov)
            fy = _focal_length(height, vertical_fov) if vertical_fov is not None else fx
        elif vertical_fov is not None:
            fx = fy = _focal_length(height, vertical_fov)
        else:
            raise ValueError("Потрібно вказати хоча б один кут огляду")
        return cls(width, height, fx, fy, width / 2, height / 2)

    @classmethod
    def from_reference(cls, width: int, height: int,
                       real_size: float, distance: float, pixel_size: float) -> "CameraIntrinsics":
        if real_size <= 0 or distance <= 0 or pixel_size <= 0:
            raise ValueError("Реальний розмір, відстань і розмір у пікселях мають бути додатними")
        focal_length = pixel_size * distance / real_size
        return cls(width, height, focal_length, focal_length, width / 2, height / 2)

    @classmethod
    def from_matrix(cls, width: int, height: int, camera_matrix) -> "CameraIntrinsics":
        matrix = np.asarray(camera_matrix, dtype=float)
        if matrix.shape != (3, 3):
            raise ValueError(f"Матриця камери має бути розміру 3x3, отримано {matrix.shape}")
        return cls(width, height, matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2])

    @classmethod
    def from_dict(cls, config: dict) -> "CameraIntrinsics":
        try:
            width, height = int(config["width"]), int(config["height"])
        except KeyError as error:
            raise ValueError(f"У конфігурації камери відсутнє поле {error}") from None

        sources = [name for name, present in (
            ("fx/fy/cx/cy", any(key in config for key in MATRIX_KEYS)),
            ("camera_matrix", "camera_matrix" in config),
            ("кут огляду", any(key in config for key in FOV_KEYS)),
        ) if present]
        if len(sources) != 1:
            raise ValueError("Конфігурація камери має містити рівно один спосіб задання: "
                             "fx/fy/cx/cy, camera_matrix або кут огляду"
                             + (f"; знайдено: {', '.join(sources)}" if sources else ""))

        if "camera_matrix" in config:
            return cls.from_matrix(width, height, config["camera_matrix"])
        if any(key in config for key in FOV_KEYS):
            return cls.from_fov(width, height, **{key: config[key] for key in FOV_KEYS if key in config})

        if "fx" not in config:
            raise ValueError("У конфігурації камери відсутнє поле 'fx'")
        fx = float(config["fx"])
        return cls(width, height, fx, float(config.get("fy", fx)),
                   float(config.get("cx", width / 2)), float(config.get("cy", height / 2)))

    @classmethod
    def from_file(cls, path: str | Path) -> "CameraIntrinsics":
        path = Path(path)
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Файл конфігурації камери {path} містить некоректний JSON: {error}") from None
        if not isinstance(config, dict):
            raise ValueError(f"Файл конфігурації камери {path} має містити JSON-об'єкт")
        return cls.from_dict(config)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_file(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=4, ensure_ascii=False), encoding="utf-8")

    def scaled_to(self, width: int, height: int) -> "CameraIntrinsics":
        if (width, height) == (self.width, self.height):
            return self
        scale_x, scale_y = width / self.width, height / self.height
        return CameraIntrinsics(width, height, self.fx * scale_x, self.fy * scale_y,
                                self.cx * scale_x, self.cy * scale_y)

    @property
    def camera_matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @property
    def horizontal_fov(self) -> float:
        return _fov(self.width, self.fx)

    @property
    def vertical_fov(self) -> float:
        return _fov(self.height, self.fy)

    @property
    def diagonal_fov(self) -> float:
        return _fov(math.hypot(self.width, self.height), math.sqrt(self.fx * self.fy))
