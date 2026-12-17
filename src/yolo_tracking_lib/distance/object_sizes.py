import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ObjectSize:
    height: float | None = None
    width: float | None = None

    def __post_init__(self):
        if self.height is None and self.width is None:
            raise ValueError("Потрібно вказати хоча б один розмір: height або width")
        for name, value in (("height", self.height), ("width", self.width)):
            if value is not None and value <= 0:
                raise ValueError(f"Розмір {name} має бути додатним, отримано {value}")

    @classmethod
    def from_value(cls, value) -> "ObjectSize":
        if isinstance(value, bool):
            raise ValueError(f"Некоректний розмір об'єкта: {value!r}")
        if isinstance(value, (int, float)):
            return cls(height=float(value))
        if isinstance(value, Mapping):
            unknown = set(value) - {"height", "width"}
            if unknown:
                raise ValueError(f"Невідомі поля розміру об'єкта: {', '.join(sorted(unknown))}")
            return cls(**{key: float(size) for key, size in value.items()})
        raise ValueError(f"Некоректний розмір об'єкта: {value!r}")

    def to_dict(self) -> dict:
        return {key: value for key, value in (("height", self.height), ("width", self.width)) if value is not None}


DEFAULT_OBJECT_SIZES = {
    "person": ObjectSize(height=1.70, width=0.45),
    "bicycle": ObjectSize(height=1.05),
    "car": ObjectSize(height=1.50),
    "motorcycle": ObjectSize(height=1.15),
    "bus": ObjectSize(height=3.20),
    "train": ObjectSize(height=4.00),
    "truck": ObjectSize(height=3.00),
    "traffic light": ObjectSize(height=0.90, width=0.30),
    "fire hydrant": ObjectSize(height=0.75),
    "stop sign": ObjectSize(height=0.75, width=0.75),
    "parking meter": ObjectSize(height=1.40),
    "bench": ObjectSize(height=0.85),
    "cat": ObjectSize(height=0.25),
    "dog": ObjectSize(height=0.55),
    "horse": ObjectSize(height=1.60),
    "sheep": ObjectSize(height=0.90),
    "cow": ObjectSize(height=1.40),
    "elephant": ObjectSize(height=3.00),
    "bear": ObjectSize(height=1.00),
    "zebra": ObjectSize(height=1.40),
    "giraffe": ObjectSize(height=5.00),
    "backpack": ObjectSize(height=0.45),
    "suitcase": ObjectSize(height=0.65),
    "sports ball": ObjectSize(height=0.22, width=0.22),
    "bottle": ObjectSize(height=0.25),
    "wine glass": ObjectSize(height=0.20),
    "cup": ObjectSize(height=0.10),
    "chair": ObjectSize(height=0.90),
    "couch": ObjectSize(height=0.85),
    "dining table": ObjectSize(height=0.75),
    "toilet": ObjectSize(height=0.75),
    "laptop": ObjectSize(height=0.22, width=0.33),
    "microwave": ObjectSize(height=0.30),
    "oven": ObjectSize(height=0.85),
    "toaster": ObjectSize(height=0.20),
    "refrigerator": ObjectSize(height=1.75),
    "clock": ObjectSize(height=0.30, width=0.30),
    "vase": ObjectSize(height=0.30),
}


class ObjectSizes(Mapping):
    def __init__(self, sizes: Mapping[str, ObjectSize] | None = None, include_defaults: bool = True):
        self._sizes = dict(DEFAULT_OBJECT_SIZES) if include_defaults else {}
        if sizes:
            self._sizes.update(sizes)

    @classmethod
    def from_dict(cls, config: Mapping, include_defaults: bool = True) -> "ObjectSizes":
        sizes = {}
        for class_name, value in config.items():
            try:
                sizes[str(class_name)] = ObjectSize.from_value(value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Клас {class_name!r}: {error}") from None
        return cls(sizes, include_defaults)

    @classmethod
    def from_file(cls, path: str | Path, include_defaults: bool = True) -> "ObjectSizes":
        path = Path(path)
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Файл розмірів об'єктів {path} містить некоректний JSON: {error}") from None
        if not isinstance(config, dict):
            raise ValueError(f"Файл розмірів об'єктів {path} має містити JSON-об'єкт")
        return cls.from_dict(config, include_defaults)

    def to_dict(self) -> dict:
        return {class_name: size.to_dict() for class_name, size in self._sizes.items()}

    def to_file(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=4, ensure_ascii=False), encoding="utf-8")

    def __getitem__(self, class_name: str) -> ObjectSize:
        return self._sizes[class_name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._sizes)

    def __len__(self) -> int:
        return len(self._sizes)
