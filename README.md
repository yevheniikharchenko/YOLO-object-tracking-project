# YOLO-object-tracking-project
University project of object detection using YOLO (ultralytics) lib.

Університетський проєкт з детекції та трекінгу об'єктів за допомогою YOLO (бібліотека ultralytics). Підтримує три режими роботи: одиничне зображення, відеофайл і потік з вебкамери.

## Структура проєкту

```
yolo-object-tracking-project/
├── pyproject.toml              опис проєкту та залежностей
├── src/
│   └── yolo_tracking_lib/      спільна бібліотека: трекери, візуалізація, запис результатів
├── apps/                       програми для кожного режиму роботи
│   ├── single_image/main.py    обробка одиничного зображення
│   ├── local_video/main.py     обробка відеофайлу
│   └── stream_video/main.py    обробка потоку з вебкамери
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

Команда встановлює всі залежності з `pyproject.toml` (ultralytics, OpenCV, pandas тощо) і робить пакет `yolo_tracking_lib` з папки `src/` доступним для імпорту. Код при цьому не копіюється: середовище посилається на папку проєкту, тож зміни в коді діють одразу, без повторного встановлення.

Встановлення потрібно виконати один раз для кожного нового середовища, а також повторити, якщо змінилося розташування пакета або вміст `pyproject.toml`. Без нього запуск завершиться помилкою `ModuleNotFoundError: No module named 'yolo_tracking_lib'`.

Видалити проєкт із середовища:

```bash
pip uninstall yolo_object_tracking
```

## Запуск

Скрипти можна запускати з будь-якої директорії: шляхи до моделей і матеріалів визначаються від розташування файлів.

Одиничне зображення:

```bash
python apps/single_image/main.py
```

Відеофайл:

```bash
python apps/local_video/main.py
```

Вебкамера:

```bash
python apps/stream_video/main.py
```

Після запуску програма запитує коди класів об'єктів (наприклад, `0` - люди, `2` - автомобілі) та коефіцієнт впевненості моделі. Назва вхідного зображення чи відео та модель задаються у відповідному `apps/<режим>/main.py`.

## Керування вікном

- Відео та вебкамера: клавіша `Esc` (працює на будь-якій розкладці), `Q` або закриття вікна.
- Зображення: будь-яка клавіша або закриття вікна.

## Результати

- Зображення: `data/materials/single_image/result_<назва>.jpg`.
- Відеофайл: оброблене відео та таблиця Excel з координатами об'єктів у `data/materials/local_video/<назва_відео>/`.
- Вебкамера: за замовчуванням нічого не записує. Щоб записати відео й таблицю, передайте `enable_video_writing=True` та `enable_table_writing=True` у `StreamObjectTracker` у `apps/stream_video/main.py`; результати зберігаються в `data/materials/stream_video/stream_<дата_час>/`.
