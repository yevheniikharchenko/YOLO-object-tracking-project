import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib.object_tracker import VideoObjectTracker
from lib.paths import MODELS_DIR

MATERIALS_DIR = Path(__file__).resolve().parents[1] / "materials"

def main():
    model_name = "yolo11n.pt"
    model_path = MODELS_DIR / model_name

    video_name = "marathon_video"
    input_video_format = ".mp4"
    output_video_format = ".mp4"
    table_format = ".xlsx"

    video_dir_path = MATERIALS_DIR / video_name
    video_path = video_dir_path / (video_name + input_video_format)
    output_video_path = video_dir_path / ("result_" + video_name + output_video_format)
    output_table_path = video_dir_path / ("result_table_" + video_name + table_format)

    object_tracker = VideoObjectTracker(
        model_path=model_path,
        video_path=video_path,
        output_table_path=output_table_path,
        output_video_path=output_video_path
    )

    object_tracker.run()

if __name__ == "__main__":
    main()