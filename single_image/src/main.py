from pathlib import Path

from yolo_tracking_lib.object_tracker import ImageObjectTracker
from yolo_tracking_lib.paths import MODELS_DIR

MATERIALS_DIR = Path(__file__).resolve().parents[1] / "materials"

def main():
    model_name = "yolo11n.pt"
    model_path = MODELS_DIR / model_name

    image_name = "people_crowd"
    image_format = ".jpg"
    table_format = ".xlsx"

    image_path = MATERIALS_DIR / (image_name + image_format)
    output_image_path = MATERIALS_DIR / ("result_" + image_name + image_format)
    output_table_path = MATERIALS_DIR / ("result_table_" + image_name + table_format)

    object_tracker = ImageObjectTracker(
        model_path=model_path,
        image_path=image_path,
        output_image_path=output_image_path,
        output_table_path=output_table_path
    )

    object_tracker.run()

if __name__ == "__main__":
    main()
