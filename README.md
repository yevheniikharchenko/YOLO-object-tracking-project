# YOLO-object-tracking-project
University project of object detection using YOLO (ultralytics) lib.

Університетський проєкт з детекції та трекінгу об'єктів за допомогою YOLO (бібліотека ultralytics). Підтримує три режими роботи: одиничне зображення, відеофайл і потік з вебкамери.

## Структура проєкту

```
yolo-object-tracking-project/
├── pyproject.toml          опис проєкту та залежностей
├── models/                 моделі YOLO (yolo11n.pt, yolo11m.pt, yolo26n.pt)
├── yolo_tracking_lib/      спільна бібліотека: трекери, візуалізація, запис результатів
├── single_image/           обробка одиничного зображення
│   ├── materials/          вхідні зображення та результати
│   └── src/main.py
├── local_video/            обробка відеофайлу
│   ├── materials/          вхідні відео та результати
│   └── src/main.py
└── stream_video/           обробка потоку з вебкамери
    └── src/main.py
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

Команда встановлює всі залежності з `pyproject.toml` (ultralytics, OpenCV, pandas тощо) і робить пакет `yolo_tracking_lib` доступним для імпорту. Код при цьому не копіюється: середовище посилається на папку проєкту, тож зміни в коді діють одразу, без повторного встановлення.

Встановлення потрібно виконати один раз для кожного нового середовища. Без нього запуск завершиться помилкою `ModuleNotFoundError: No module named 'yolo_tracking_lib'`.

Видалити проєкт із середовища:

```bash
pip uninstall yolo_object_tracking
```

## Запуск

Скрипти можна запускати з будь-якої директорії: шляхи до моделей і матеріалів визначаються від розташування файлів.

Одиничне зображення:

```bash
python single_image/src/main.py
```

Відеофайл:

```bash
python local_video/src/main.py
```

Вебкамера:

```bash
python stream_video/src/main.py
```

Після запуску програма запитує коди класів об'єктів (наприклад, `0` - люди, `2` - автомобілі) та коефіцієнт впевненості моделі. Назва вхідного зображення чи відео та модель задаються у відповідному `main.py`.

## Керування вікном

- Відео та вебкамера: клавіша `Esc` (працює на будь-якій розкладці), `Q` або закриття вікна.
- Зображення: будь-яка клавіша або закриття вікна.

## Результати

- Зображення: `single_image/materials/result_<назва>.jpg`.
- Відеофайл: оброблене відео та таблиця Excel з координатами об'єктів у `local_video/materials/<назва_відео>/`.
- Вебкамера: за замовчуванням нічого не записує. Щоб записати відео й таблицю, передайте `enable_video_writing=True` та `enable_table_writing=True` у `StreamObjectTracker` у `stream_video/src/main.py`; результати зберігаються в `stream_video/materials/stream_<дата_час>/`.
