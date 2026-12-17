import json

import pytest

from yolo_tracking_lib.distance.object_sizes import DEFAULT_OBJECT_SIZES, ObjectSize, ObjectSizes

COCO_CLASS_NAMES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
}


def test_default_classes_are_coco_classes():
    assert set(DEFAULT_OBJECT_SIZES) <= COCO_CLASS_NAMES


def test_defaults_are_used_by_default():
    sizes = ObjectSizes()
    assert sizes["person"] == ObjectSize(height=1.70, width=0.45)
    assert len(sizes) == len(DEFAULT_OBJECT_SIZES)


def test_without_defaults():
    sizes = ObjectSizes(include_defaults=False)
    assert len(sizes) == 0
    assert "person" not in sizes
    assert sizes.get("person") is None


def test_unknown_class():
    sizes = ObjectSizes()
    assert "kite" not in sizes
    with pytest.raises(KeyError):
        sizes["kite"]


def test_overrides_and_additions():
    sizes = ObjectSizes({"person": ObjectSize(height=1.80), "kite": ObjectSize(width=1.0)})
    assert sizes["person"] == ObjectSize(height=1.80)
    assert sizes["kite"] == ObjectSize(width=1.0)
    assert sizes["car"] == DEFAULT_OBJECT_SIZES["car"]


def test_defaults_are_not_modified():
    ObjectSizes({"person": ObjectSize(height=1.80)})
    assert DEFAULT_OBJECT_SIZES["person"] == ObjectSize(height=1.70, width=0.45)


@pytest.mark.parametrize("kwargs", [{}, {"height": 0}, {"width": -1}, {"height": 1.7, "width": 0}])
def test_invalid_object_size(kwargs):
    with pytest.raises(ValueError):
        ObjectSize(**kwargs)


def test_object_size_from_number_is_height():
    assert ObjectSize.from_value(1.75) == ObjectSize(height=1.75)
    assert ObjectSize.from_value(2) == ObjectSize(height=2.0)


def test_object_size_from_mapping():
    assert ObjectSize.from_value({"width": 0.5}) == ObjectSize(width=0.5)
    assert ObjectSize.from_value({"height": 1.0, "width": 0.5}) == ObjectSize(height=1.0, width=0.5)


@pytest.mark.parametrize("value", [True, "1.7", [1.7], {"length": 4.5}, {}, {"height": -1}, {"height": "high"}])
def test_object_size_from_invalid_value(value):
    with pytest.raises(ValueError):
        ObjectSize.from_value(value)


def test_from_dict():
    sizes = ObjectSizes.from_dict({"person": 1.80, "kite": {"width": 1.0}})
    assert sizes["person"] == ObjectSize(height=1.80)
    assert sizes["kite"] == ObjectSize(width=1.0)
    assert "car" in sizes


def test_from_dict_without_defaults():
    sizes = ObjectSizes.from_dict({"person": 1.80}, include_defaults=False)
    assert list(sizes) == ["person"]


def test_from_dict_error_names_class():
    with pytest.raises(ValueError, match="kite"):
        ObjectSizes.from_dict({"kite": -1})


def test_file_round_trip(tmp_path):
    path = tmp_path / "sizes" / "object_sizes.json"
    sizes = ObjectSizes({"kite": ObjectSize(width=1.0)})
    sizes.to_file(path)
    loaded = ObjectSizes.from_file(path, include_defaults=False)
    assert dict(loaded) == dict(sizes)


def test_from_file_merges_with_defaults(tmp_path):
    path = tmp_path / "object_sizes.json"
    path.write_text(json.dumps({"person": 1.80}), encoding="utf-8")
    sizes = ObjectSizes.from_file(path)
    assert sizes["person"] == ObjectSize(height=1.80)
    assert sizes["car"] == DEFAULT_OBJECT_SIZES["car"]


@pytest.mark.parametrize("content", ["{not json", "[1, 2, 3]"])
def test_from_file_rejects_invalid_content(tmp_path, content):
    path = tmp_path / "object_sizes.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        ObjectSizes.from_file(path)
