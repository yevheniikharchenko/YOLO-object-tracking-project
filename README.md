# YOLO-object-tracking-project
University project of object detection using YOLO (ultralytics) lib.

Університетський проєкт з детекції та трекінгу об'єктів за допомогою YOLO (бібліотека ultralytics). Підтримує три режими роботи: одиничне зображення, відеофайл і потік з вебкамери.

## Структура проєкту

```
yolo-object-tracking-project/
├── pyproject.toml              опис проєкту та залежностей
├── src/
│   └── yolo_tracking_lib/      бібліотека
│       ├── tracking/           трекери та об'єкти, що відстежуються
│       ├── visualization/      малювання рамок, підписів і траєкторій, кольори
│       ├── output/             запис відео та таблиць Excel
│       ├── cli.py              команда yolo-track
│       └── paths.py            шляхи до даних проєкту
├── data/
│   ├── models/                 моделі YOLO (yolo11n.pt, yolo11m.pt, yolo26n.pt)
│   └── materials/              вхідні файли та результати, окремо для кожного режиму
│       ├── single_image/
│       ├── local_video/
│       └── stream_video/       створюється під час запису з вебкамери
└── docs/
    └── testnotes/              нотатки з порівняння моделей на тестових зображеннях
```

## Вимоги

- Python 3.10 або новіший.
- `tkinter` (використовується, щоб визначити розмір екрана). На Windows і macOS він входить до стандартного встановлення Python; на Linux його, можливо, треба поставити окремо, наприклад `sudo apt install python3-tk`.

## Встановлення

1. Створіть і активуйте віртуальне середовище в корені проєкту:

   ```bash
   python -m venv .venv
   ```

   Windows:

   ```bash
   .venv\Scripts\activate
   ```

   Linux / macOS:

   ```bash
   source .venv/bin/activate
   ```

2. Встановіть проєкт у режимі редагування:

   ```bash
   pip install -e .
   ```

Команда встановлює всі залежності з `pyproject.toml` (ultralytics, OpenCV, pandas тощо), робить пакет `yolo_tracking_lib` з папки `src/` доступним для імпорту та додає в середовище команду `yolo-track`. Код при цьому не копіюється: середовище посилається на папку проєкту, тож зміни в коді діють одразу, без повторного встановлення.

Встановлення потрібно виконати один раз для кожного нового середовища, а також повторити, якщо змінилося розташування пакета або вміст `pyproject.toml`. Без нього запуск завершиться помилкою `ModuleNotFoundError: No module named 'yolo_tracking_lib'`.

Видалити проєкт із середовища:

```bash
pip uninstall yolo_object_tracking
```

## Запуск

Після встановлення в активованому середовищі доступна команда `yolo-track`. Її можна запускати з будь-якої директорії. Режим роботи вказується першим аргументом:

```bash
yolo-track image people_crowd.jpg
```

```bash
yolo-track video marathon_video.mp4
```

```bash
yolo-track stream
```

Ту саму команду можна викликати і так:

```bash
python -m yolo_tracking_lib image people_crowd.jpg
```

Довідка щодо всіх параметрів:

```bash
yolo-track --help
```

```bash
yolo-track video --help
```

### Вхідні файли

Для `image` і `video` вказується шлях до файлу або лише його назва. Назва шукається в `data/materials/single_image/` або `data/materials/local_video/` відповідно; для відео також у підпапці з такою самою назвою, наприклад `data/materials/local_video/marathon_video/marathon_video.mp4`.

### Параметри

Спільні для всіх режимів:

| Параметр | Опис |
|---|---|
| `--model МОДЕЛЬ` | назва моделі з `data/models/` або шлях до файлу моделі (за замовчуванням `yolo11n.pt`) |
| `--classes ID [ID ...]` | коди класів об'єктів: `0` - люди, `2` - автомобілі, `24` - рюкзаки, `39` - пляшки, `63` - ноутбуки |
| `--conf ЧИСЛО` | коефіцієнт впевненості моделі від 0 до 1, наприклад `0.25` |
| `--record` | зберегти оброблене зображення або відео |
| `--table` | зберегти таблицю Excel з координатами об'єктів |
| `--output-dir ДИРЕКТОРІЯ` | директорія для результатів |

Якщо `--classes` або `--conf` не вказано, програма запитає їх під час запуску.

Параметри вказуються після режиму: `yolo-track video marathon_video.mp4 --record`, а не `yolo-track --record video ...`. Загальна довідка `yolo-track --help` описує спільні параметри, а довідка режиму, наприклад `yolo-track video --help`, уточнює, що саме і куди записується в цьому режимі.

Лише для `stream`:

| Параметр | Опис |
|---|---|
| `--camera ІНДЕКС` | індекс вебкамери (за замовчуванням `0`) |
| `--width ШИРИНА`, `--height ВИСОТА` | розмір кадру (за замовчуванням `640` × `480`) |
| `--fps FPS` | частота кадрів записаного відео (за замовчуванням `30`) |

### Приклади

Відео з людьми та автомобілями, із записом відео й таблиці:

```bash
yolo-track video marathon_video.mp4 --classes 0 2 --conf 0.3 --record --table
```

Зображення з іншою моделлю, без запису:

```bash
yolo-track image cars_corner.jpg --model yolo11m.pt --classes 2 --conf 0.25
```

Друга вебкамера в роздільності 1280×720 із записом у власну директорію:

```bash
yolo-track stream --camera 1 --width 1280 --height 720 --record --output-dir recordings
```

## Керування вікном

- Відео та вебкамера: клавіша `Esc` (працює на будь-якій розкладці), `Q` або закриття вікна.
- Зображення: будь-яка клавіша або закриття вікна.

## Результати

За замовчуванням результат лише показується у вікні, і нічого не записується. Запис вмикається прапорцями `--record` (зображення або відео) та `--table` (таблиця Excel). Якщо `--output-dir` не вказано, результати зберігаються так:

- Зображення: `data/materials/single_image/result_<назва>.jpg` і `result_table_<назва>.xlsx`.
- Відеофайл: `data/materials/local_video/<назва_відео>/result_<назва_відео>.mp4` і `result_table_<назва_відео>.xlsx`.
- Вебкамера: `data/materials/stream_video/stream_<дата_час>/`.

## Версії

Поточна версія: 1.0.0. Перелік змін у кожній версії - у [CHANGELOG.md](CHANGELOG.md), архіви вихідного коду - на сторінці [Releases](https://github.com/yevheniikharchenko/YOLO-object-tracking-project/releases).

Встановлену версію можна перевірити командою:

```bash
yolo-track --version
```

Після оновлення проєкту до нової версії повторно виконайте `pip install -e .`, інакше `yolo-track --version` показуватиме попередній номер.
