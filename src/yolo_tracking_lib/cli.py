import argparse
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .paths import CAMERAS_DIR, DATA_DIR, MODELS_DIR, MATERIALS_DIR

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


def fov_value(value: str) -> float:
    try:
        fov = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' не є числом")
    if not 0 < fov < 180:
        raise argparse.ArgumentTypeError(f"{value} має бути в межах від 0 до 180 градусів (не включно)")
    return fov


SMOOTHING_METHODS = ("kalman", "exponential", "moving-average", "none")
PAIR_MODES = ("nearest", "all")


def add_distance_arguments(parser: argparse.ArgumentParser, plot_help: str | None = None):
    group = parser.add_argument_group(
        "розрахунок відстаней (вмикається параметром --camera-config або --fov; "
        "розрахований на горизонтальний ракурс камери)")
    camera = group.add_mutually_exclusive_group()
    camera.add_argument("--camera-config", metavar="ФАЙЛ",
                        help="JSON-файл з параметрами камери: назва файлу з data/cameras або шлях до файлу")
    camera.add_argument("--fov", type=fov_value, metavar="ГРАДУСИ",
                        help="діагональний кут огляду камери в градусах, напр. --fov 78")
    group.add_argument("--object-sizes", metavar="ФАЙЛ",
                       help="JSON-файл, що змінює або доповнює стандартні розміри класів: "
                            "назва файлу з data або шлях до файлу")
    group.add_argument("--smoothing", choices=SMOOTHING_METHODS, default="kalman",
                       help="метод згладжування відстаней у часі: %(choices)s (за замовчуванням: %(default)s)")
    group.add_argument("--pairs", choices=PAIR_MODES,
                       help="рахувати відстані між об'єктами в площині підлоги та показувати для кожного об'єкта "
                            "лише найближчого сусіда (nearest) або всі пари (all); у таблицю записуються всі пари, "
                            "що пройшли фільтри")
    group.add_argument("--pair-classes", type=non_negative_int, nargs="+", metavar="ID",
                       help="рахувати відстані лише між об'єктами цих класів, напр. --pair-classes 0 "
                            "(за замовчуванням: усі відстежувані класи)")
    group.add_argument("--max-pair-distance", type=positive_float, metavar="МЕТРИ",
                       help="враховувати лише пари, ближчі за цю відстань, напр. --max-pair-distance 2")
    if plot_help is not None:
        group.add_argument("--plot", action="store_true", help=plot_help)


def add_common_arguments(parser: argparse.ArgumentParser, title: str, record_help: str, table_help: str, output_dir_help: str,
                         plot_help: str | None = None):
    group = parser.add_argument_group(title)
    group.add_argument("--model", default="yolo11n.pt", metavar="МОДЕЛЬ",
                       help="назва моделі з data/models або шлях до файлу моделі (за замовчуванням: %(default)s)")
    group.add_argument("--classes", type=non_negative_int, nargs="+", metavar="ID",
                       help="коди класів об'єктів, напр. --classes 0 2 (0 - люди, 2 - автомобілі, 24 - рюкзаки, "
                            "39 - пляшки, 63 - ноутбуки); якщо не вказано, буде запитано під час запуску")
    group.add_argument("--conf", type=confidence_value, metavar="ЧИСЛО",
                       help="коефіцієнт впевненості моделі від 0 до 1, напр. --conf 0.25; якщо не вказано, "
                            "буде запитано під час запуску")
    group.add_argument("--record", action="store_true", help=record_help)
    group.add_argument("--table", action="store_true", help=table_help)
    group.add_argument("--output-dir", type=Path, metavar="ДИРЕКТОРІЯ", help=output_dir_help)
    add_distance_arguments(parser, plot_help)


def build_common_arguments_help() -> str:
    help_parser = argparse.ArgumentParser(prog="yolo-track", usage=argparse.SUPPRESS, add_help=False)
    add_common_arguments(
        help_parser,
        title="спільні параметри всіх режимів (вказуються після режиму)",
        record_help="зберегти оброблене зображення або відео",
        table_help="зберегти таблицю Excel з координатами об'єктів",
        output_dir_help="директорія для результатів (за замовчуванням: data/materials/<режим>/...)",
        plot_help="побудувати графіки відстаней у часі в піддиректорії plots директорії результатів "
                  "(лише video і stream)",
    )
    return (help_parser.format_help().strip() + "\n\n"
            "Якщо задано параметри камери, біля кожного об'єкта показується відстань до нього в метрах,\n"
            "а в таблицю Excel додаються координати й відстані.\n"
            "З параметром --pairs також показуються відстані між об'єктами, а в таблицю додаються аркуші\n"
            "Pairs (відстані між парами на кожному кадрі) і Pairs_summary (підсумок для кожної пари).\n"
            "За замовчуванням результат лише показується у вікні, нічого не записується.\n"
            "Особливості параметрів для кожного режиму: yolo-track РЕЖИМ --help\n\n"
            "допоміжні функції:\n"
            "  plot ТАБЛИЦЯ          побудувати графіки відстаней з раніше збереженої таблиці Excel,\n"
            "                        без повторної обробки; докладніше: yolo-track plot --help\n"
            "  calibrate НАЗВА       створити конфігурацію камери в data/cameras за еталонним об'єктом відомого\n"
            "                        розміру на відомій відстані; докладніше: yolo-track calibrate --help")


def get_version() -> str:
    try:
        return version("yolo_object_tracking")
    except PackageNotFoundError:
        return "невідома (проєкт не встановлено через pip install -e .)"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yolo-track",
        usage="yolo-track [-h] [--version] РЕЖИМ [параметри]\n       yolo-track plot ТАБЛИЦЯ [--output-dir ДИРЕКТОРІЯ]\n"
              "       yolo-track calibrate НАЗВА --real-size МЕТРИ --distance МЕТРИ --pixel-size ПІКСЕЛІ [...]",
        description="Детекція та трекінг об'єктів за допомогою YOLO.",
        epilog=build_common_arguments_help(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {get_version()}",
                        help="показати версію та завершити роботу")
    subparsers = parser.add_subparsers(dest="mode", required=True, metavar="РЕЖИМ", prog="yolo-track")

    image_parser = subparsers.add_parser(
        "image", help="обробка одиничного зображення",
        description="Обробка одиничного зображення. За замовчуванням результат лише показується у вікні.")
    image_parser.add_argument("image", metavar="ЗОБРАЖЕННЯ",
                              help="шлях до зображення або назва файлу з data/materials/single_image")
    add_common_arguments(
        image_parser,
        title="спільні параметри",
        record_help="зберегти оброблене зображення як result_<назва>.<розширення>",
        table_help="зберегти таблицю Excel з координатами об'єктів як result_table_<назва>.xlsx",
        output_dir_help="директорія для результатів (за замовчуванням: data/materials/single_image)",
    )

    video_parser = subparsers.add_parser(
        "video", help="обробка відеофайлу",
        description="Обробка відеофайлу. За замовчуванням результат лише показується у вікні.")
    video_parser.add_argument("video", metavar="ВІДЕО",
                              help="шлях до відео або назва файлу з data/materials/local_video")
    add_common_arguments(
        video_parser,
        title="спільні параметри",
        record_help="зберегти оброблене відео як result_<назва>.mp4",
        table_help="зберегти таблицю Excel з координатами об'єктів на кожному кадрі як result_table_<назва>.xlsx",
        output_dir_help="директорія для результатів (за замовчуванням: data/materials/local_video/<назва>)",
        plot_help="побудувати графіки відстаней у часі в <директорія результатів>/plots",
    )

    stream_parser = subparsers.add_parser(
        "stream", help="обробка потоку з вебкамери",
        description="Обробка потоку з вебкамери. За замовчуванням результат лише показується у вікні.")
    add_common_arguments(
        stream_parser,
        title="спільні параметри",
        record_help="записати оброблений потік у відео result_stream_<дата_час>.mp4 з частотою кадрів --fps",
        table_help="зберегти таблицю Excel з координатами об'єктів на кожному кадрі "
                   "як result_table_stream_<дата_час>.xlsx",
        output_dir_help="директорія для результатів "
                        "(за замовчуванням: data/materials/stream_video/stream_<дата_час>)",
        plot_help="побудувати графіки відстаней у часі в <директорія результатів>/plots; "
                  "час кожного кадру фіксується під час роботи",
    )
    camera_group = stream_parser.add_argument_group("параметри вебкамери")
    camera_group.add_argument("--camera", type=non_negative_int, default=0, metavar="ІНДЕКС",
                              help="індекс вебкамери (за замовчуванням: %(default)s)")
    camera_group.add_argument("--width", type=positive_int, default=640, metavar="ШИРИНА",
                              help="ширина кадру (за замовчуванням: %(default)s)")
    camera_group.add_argument("--height", type=positive_int, default=480, metavar="ВИСОТА",
                              help="висота кадру (за замовчуванням: %(default)s)")
    camera_group.add_argument("--fps", type=positive_float, default=30, metavar="FPS",
                              help="частота кадрів записаного відео (за замовчуванням: %(default)s)")

    plot_parser = subparsers.add_parser(
        "plot",
        usage="yolo-track plot [-h] ТАБЛИЦЯ [--output-dir ДИРЕКТОРІЯ]",
        description="Допоміжна функція: побудова графіків відстаней з раніше збереженої таблиці Excel "
                    "(результат --table з розрахунком відстаней) без повторної обробки відео. "
                    "Будуються загальні графіки відстаней до об'єктів і між парами та детальні графіки "
                    "для об'єктів і пар, видимих щонайменше 1 секунду.")
    plot_parser.add_argument("table", metavar="ТАБЛИЦЯ", help="шлях до таблиці Excel (.xlsx)")
    plot_parser.add_argument("--output-dir", type=Path, metavar="ДИРЕКТОРІЯ",
                             help="директорія для графіків (за замовчуванням: піддиректорія plots "
                                  "поруч із таблицею)")

    calibrate_parser = subparsers.add_parser(
        "calibrate",
        usage="yolo-track calibrate [-h] НАЗВА --real-size МЕТРИ --distance МЕТРИ --pixel-size ПІКСЕЛІ [ПІКСЕЛІ ...]\n"
              "                           [--width ШИРИНА] [--height ВИСОТА] [--output-dir ДИРЕКТОРІЯ] [--force]",
        description="Допоміжна функція: калібрування камери за еталонним об'єктом. Поставте об'єкт відомого "
                    "розміру (наприклад, людину відомого зросту) на виміряній відстані від камери, запишіть "
                    "таблицю (--table) і візьміть з неї висоту рамки Y2 - Y1 у пікселях. Команда розраховує "
                    "фокусну відстань і зберігає конфігурацію камери, яку потім можна передати параметром "
                    "--camera-config НАЗВА.json.")
    calibrate_parser.add_argument("name", metavar="НАЗВА",
                                  help="назва конфігурації, напр. my_webcam (буде збережено як my_webcam.json)")
    calibrate_parser.add_argument("--real-size", type=positive_float, required=True, metavar="МЕТРИ",
                                  help="реальна висота еталонного об'єкта в метрах, напр. зріст людини 1.78")
    calibrate_parser.add_argument("--distance", type=positive_float, required=True, metavar="МЕТРИ",
                                  help="відстань від камери до об'єкта в метрах, напр. 3")
    calibrate_parser.add_argument("--pixel-size", type=positive_float, nargs="+", required=True, metavar="ПІКСЕЛІ",
                                  help="висота рамки об'єкта в пікселях (Y2 - Y1); можна вказати кілька значень "
                                       "з різних кадрів, тоді береться медіана")
    calibrate_parser.add_argument("--width", type=positive_int, default=640, metavar="ШИРИНА",
                                  help="ширина кадру, для якого виміряно рамку (за замовчуванням: %(default)s)")
    calibrate_parser.add_argument("--height", type=positive_int, default=480, metavar="ВИСОТА",
                                  help="висота кадру, для якого виміряно рамку (за замовчуванням: %(default)s)")
    calibrate_parser.add_argument("--output-dir", type=Path, metavar="ДИРЕКТОРІЯ",
                                  help="директорія для конфігурації (за замовчуванням: data/cameras)")
    calibrate_parser.add_argument("--force", action="store_true",
                                  help="перезаписати конфігурацію, якщо файл з такою назвою вже існує")

    return parser


def run_calibrate(parser: argparse.ArgumentParser, args: argparse.Namespace):
    from statistics import median

    from .distance.camera import CameraIntrinsics

    name = args.name if args.name.endswith(".json") else f"{args.name}.json"
    if Path(name).name != name:
        parser.error(f"Назва '{args.name}' не може містити шлях; директорію задає --output-dir")
    path = (args.output_dir or CAMERAS_DIR) / name
    if path.exists() and not args.force:
        parser.error(f"Конфігурація {path} вже існує; щоб перезаписати її, додайте --force")
    if any(size > args.height for size in args.pixel_size):
        parser.error(f"Висота рамки не може перевищувати висоту кадру {args.height}")

    pixel_size = median(args.pixel_size)
    camera = CameraIntrinsics.from_reference(args.width, args.height, args.real_size, args.distance, pixel_size)
    camera.to_file(path)
    print(f"Конфігурацію камери збережено: {path}")
    print(f"Висота рамки (медіана): {pixel_size:g} пікс., фокусна відстань: {camera.fy:.1f} пікс.")
    print(f"Кут огляду: горизонтальний {camera.horizontal_fov:.1f}°, вертикальний {camera.vertical_fov:.1f}°, "
          f"діагональний {camera.diagonal_fov:.1f}°")
    print(f"Використання: yolo-track stream --camera-config {name} ...")


def run_plot(parser: argparse.ArgumentParser, args: argparse.Namespace):
    table_path = find_file(parser, "Таблицю", args.table, [Path(args.table)])

    from .output.plotting import plot_tracking_tables, report_plots
    from .output.table_writing import read_tables_from_excel

    try:
        tables = read_tables_from_excel(table_path)
    except ValueError as error:
        parser.error(str(error))
    if not any("Distance_m" in table.frames for table in tables.objects) and tables.pairs is None:
        parser.error(f"У таблиці {table_path} немає відстаней: збережіть її з параметром --fov або --camera-config")

    output_dir = args.output_dir or table_path.parent / "plots"
    paths = plot_tracking_tables(tables, output_dir)
    report_plots(paths, output_dir)


def find_file(parser: argparse.ArgumentParser, description: str, value: str, candidates: list) -> Path:
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    checked = "\n".join(f"  {candidate.resolve()}" for candidate in dict.fromkeys(candidates))
    parser.error(f"{description} '{value}' не знайдено. Перевірено:\n{checked}")


def create_smoother(method: str):
    from .distance.smoothing import ExponentialSmoother, KalmanSmoother, MovingAverageSmoother

    smoothers = {"kalman": KalmanSmoother, "exponential": ExponentialSmoother,
                 "moving-average": MovingAverageSmoother}
    return smoothers[method]() if method in smoothers else None


def create_distance_meter(parser: argparse.ArgumentParser, args: argparse.Namespace):
    if args.camera_config is None and args.fov is None:
        if args.object_sizes is not None:
            parser.error("--object-sizes потребує параметрів камери: --camera-config або --fov")
        return None

    from .distance.camera import CameraIntrinsics
    from .distance.meter import ObjectDistanceMeter
    from .distance.object_sizes import ObjectSizes

    try:
        if args.camera_config is not None:
            camera_path = find_file(parser, "Конфігурацію камери", args.camera_config,
                                    [Path(args.camera_config), CAMERAS_DIR / args.camera_config])
            camera_config = CameraIntrinsics.from_file(camera_path).to_dict()
        else:
            camera_config = {"diagonal_fov": args.fov}

        object_sizes = None
        if args.object_sizes is not None:
            sizes_path = find_file(parser, "Файл розмірів класів", args.object_sizes,
                                   [Path(args.object_sizes), DATA_DIR / args.object_sizes])
            object_sizes = ObjectSizes.from_file(sizes_path)
    except ValueError as error:
        parser.error(str(error))

    return ObjectDistanceMeter(camera_config, object_sizes, create_smoother(args.smoothing))


def create_pair_settings(parser: argparse.ArgumentParser, args: argparse.Namespace, distance_meter):
    if args.pairs is None:
        if args.pair_classes is not None or args.max_pair_distance is not None:
            parser.error("--pair-classes і --max-pair-distance потребують параметра --pairs")
        return None
    if distance_meter is None:
        parser.error("--pairs потребує параметрів камери: --camera-config або --fov")
    if args.pair_classes is not None and args.classes is not None:
        untracked = sorted(set(args.pair_classes) - set(args.classes))
        if untracked:
            parser.error(f"Класи {' '.join(map(str, untracked))} з --pair-classes не вказано в --classes")

    from .distance.pairs import PairSettings

    return PairSettings(args.pairs, args.pair_classes, args.max_pair_distance)


def main(argv: list | None = None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.mode == "plot":
        run_plot(parser, args)
        return
    if args.mode == "calibrate":
        run_calibrate(parser, args)
        return

    model_path = find_file(parser, "Модель", args.model, [Path(args.model), MODELS_DIR / args.model])
    distance_meter = create_distance_meter(parser, args)
    pair_settings = create_pair_settings(parser, args, distance_meter)
    if getattr(args, "plot", False) and distance_meter is None:
        parser.error("--plot потребує параметрів камери: --camera-config або --fov")

    from .tracking.object_tracker import ImageObjectTracker, VideoObjectTracker, StreamObjectTracker

    common_kwargs = dict(
        model_path=model_path,
        enable_recording=args.record,
        enable_table_writing=args.table,
        object_classes=args.classes,
        confidence_coef=args.conf,
        distance_meter=distance_meter,
        pair_settings=pair_settings,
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
            plot_dir=output_dir / "plots" if args.plot else None,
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
            plot_dir=output_dir / "plots" if args.plot else None,
            **common_kwargs,
        )

    tracker.run()
