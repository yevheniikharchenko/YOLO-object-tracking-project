import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib.object_tracker import ImageObjectTracker

def main():
    model_name = "yolo11n.pt"
    model_dir_path = "../models/"
    model_path = model_dir_path + model_name

    image_name = "people_crowd"
    image_format = ".jpg"
    table_format = ".xlsx"

    image_dir_path = "../materials/"
    image_path = image_dir_path + image_name + image_format
    output_image_path = image_dir_path + "result_" + image_name + image_format
    output_table_path = image_dir_path + "result_table_" + image_name + table_format

    object_tracker = ImageObjectTracker(
        model_path=model_path,
        image_path=image_path,
        output_image_path=output_image_path,
        output_table_path=output_table_path
    )

    object_tracker.run()

if __name__ == "__main__":
    main()
