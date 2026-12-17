import argparse
from datetime import datetime
from pathlib import Path

from .paths import MODELS_DIR, MATERIALS_DIR

IMAGE_MATERIALS_DIR = MATERIALS_DIR / "single_image"
VIDEO_MATERIALS_DIR = MATERIALS_DIR / "local_video"
STREAM_MATERIALS_DIR = MATERIALS_DIR / "stream_video"


def confidence_value(value: str) -> float:
    try:
        confidence = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' не є числом")
    if not 0 < confidence <= 1:
        raise argparse.ArgumentTypeError(f"{value} має бути в межах від 0 (не включно) до 1")
    return confidence


def non_negative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' не є цілим числом")
    if number < 0:
        raise argparse.ArgumentTypeError(f"{value} не може бути від'ємним")
    return number


def positive_int(value: str) -> int:
    number = non_negative_int(value)
    if number == 0:
        raise argparse.ArgumentTypeError("значення має бути більшим за 0")
    return number


def positive_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' не є числом")
    if number <= 0:
        raise argparse.ArgumentTypeError("значення має бути більшим за 0")
    return number


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default="yolo11n.pt", metavar="МОДЕЛЬ",
                        help="назва моделі з data/models або шлях до файлу моделі (за замовчуванням: %(default)s)")
    common.add_argument("--classes", type=non_negative_int, nargs="+", metavar="ID",
                        help="коди класів об'єктів, напр. --classes 0 2 (0 - люди, 2 - автомобілі, 24 - рюкзаки, "
                             "39 - пляшки, 63 - ноутбуки); якщо не вказано, буде запитано під час запуску")
    common.add_argument("--conf", type=confidence_value, metavar="ЧИСЛО",
                        help="коефіцієнт впевненості моделі, напр. --conf 0.25; якщо не вказано, буде запитано під час запуску")
    common.add_argument("--record", action="store_true",
                        help="зберегти оброблене зображення або відео")
    common.add_argument("--table", action="store_true",
                        help="зберегти таблицю Excel з координатами об'єктів")
    common.add_argument("--output-dir", type=Path, metavar="ДИРЕКТОРІЯ",
                        help="директорія для результатів (за замовчуванням: data/materials/<режим>/...)")

    parser = argparse.ArgumentParser(
        prog="yolo-track",
        description="Детекція та трекінг об'єктів за допомогою YOLO. За замовчуванням результат лише показується "
                    "у вікні; запис вмикається прапорцями --record і --table.",
    )
    subparsers = parser.add_subparsers(dest="mode", required=True, metavar="РЕЖИМ")

    image_parser = subparsers.add_parser("image", parents=[common], help="обробка одиничного зображення",
                                         description="Обробка одиничного зображення.")
    image_parser.add_argument("image", metavar="ЗОБРАЖЕННЯ",
                              help="шлях до зображення або назва файлу з data/materials/single_image")

    video_parser = subparsers.add_parser("video", parents=[common], help="обробка відеофайлу",
                                         description="Обробка відеофайлу.")
    video_parser.add_argument("video", metavar="ВІДЕО",
                              help="шлях до відео або назва файлу з data/materials/local_video")

    stream_parser = subparsers.add_parser("stream", parents=[common], help="обробка потоку з вебкамери",
                                          description="Обробка потоку з вебкамери.")
    stream_parser.add_argument("--camera", type=non_negative_int, default=0, metavar="ІНДЕКС",
                               help="індекс вебкамери (за замовчуванням: %(default)s)")
    stream_parser.add_argument("--width", type=positive_int, default=640, metavar="ШИРИНА",
                               help="ширина кадру (за замовчуванням: %(default)s)")
    stream_parser.add_argument("--height", type=positive_int, default=480, metavar="ВИСОТА",
                               help="висота кадру (за замовчуванням: %(default)s)")
    stream_parser.add_argument("--fps", type=positive_float, default=30, metavar="FPS",
                               help="частота кадрів записаного відео (за замовчуванням: %(default)s)")

    return parser


def find_file(parser: argparse.ArgumentParser, description: str, value: str, candidates: list) -> Path:
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    checked = "\n".join(f"  {candidate.resolve()}" for candidate in dict.fromkeys(candidates))
    parser.error(f"{description} '{value}' не знайдено. Перевірено:\n{checked}")


def main(argv: list | None = None):
    parser = build_parser()
    args = parser.parse_args(argv)

    model_path = find_file(parser, "Модель", args.model, [Path(args.model), MODELS_DIR / args.model])

    from .object_tracker import ImageObjectTracker, VideoObjectTracker, StreamObjectTracker

    common_kwargs = dict(
        model_path=model_path,
        enable_recording=args.record,
        enable_table_writing=args.table,
        object_classes=args.classes,
        confidence_coef=args.conf,
    )

    if args.mode == "image":
        image_path = find_file(parser, "Зображення", args.image,
                               [Path(args.image), IMAGE_MATERIALS_DIR / args.image])
        output_dir = args.output_dir or IMAGE_MATERIALS_DIR
        tracker = ImageObjectTracker(
            image_path=image_path,
            output_path=output_dir / f"result_{image_path.name}",
            output_table_path=output_dir / f"result_table_{image_path.stem}.xlsx",
            **common_kwargs,
        )
    elif args.mode == "video":
        video_name = Path(args.video).name
        video_path = find_file(parser, "Відео", args.video,
                               [Path(args.video),
                                VIDEO_MATERIALS_DIR / args.video,
                                VIDEO_MATERIALS_DIR / Path(video_name).stem / video_name])
        output_dir = args.output_dir or VIDEO_MATERIALS_DIR / video_path.stem
        tracker = VideoObjectTracker(
            video_path=video_path,
            output_path=output_dir / f"result_{video_path.stem}.mp4",
            output_table_path=output_dir / f"result_table_{video_path.stem}.xlsx",
            **common_kwargs,
        )
    else:
        stream_name = "stream_" + datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_dir = args.output_dir or STREAM_MATERIALS_DIR / stream_name
        tracker = StreamObjectTracker(
            webcam_index=args.camera,
            output_path=output_dir / f"result_{stream_name}.mp4",
            output_table_path=output_dir / f"result_table_{stream_name}.xlsx",
            frame_width=args.width,
            frame_height=args.height,
            fps=args.fps,
            **common_kwargs,
        )

    tracker.run()
