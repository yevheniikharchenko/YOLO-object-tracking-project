import numpy as np
import cv2
from ultralytics import YOLO
import tkinter as tk
import re
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path

from ..visualization.visualizer import Visualizer, is_exit_requested, is_window_closed
from ..output.async_video_writer import AsyncVideoWriter
from .tracked_object import TrackedObject
from ..output.table_writing import build_tracking_tables, write_tables_to_excel
from ..distance.meter import ObjectDistanceMeter
from ..distance.pairs import PairSettings, compute_pair_distances, select_pairs_to_show

class ObjectTracker(ABC):
    def __init__(self, model_path: str | Path, output_path: str | Path | None = None, output_table_path: str | Path | None = None, enable_recording: bool = False, enable_table_writing: bool = False, object_classes: list | None = None, confidence_coef: float | None = None, distance_meter: ObjectDistanceMeter | None = None, pair_settings: PairSettings | None = None):
        if enable_recording and output_path is None:
            raise ValueError("Для запису результату потрібно вказати output_path")
        if enable_table_writing and output_table_path is None:
            raise ValueError("Для запису таблиці потрібно вказати output_table_path")
        if pair_settings is not None and distance_meter is None:
            raise ValueError("Для відстаней між об'єктами потрібно вказати distance_meter")

        self.model = YOLO(model_path)
        self.output_path = output_path
        self.output_table_path = output_table_path
        self.enable_recording = enable_recording
        self.enable_table_writing = enable_table_writing

        self.objects = {}
        self.object_classes = object_classes
        self.confidence_coef = confidence_coef
        self.distance_meter = distance_meter
        self.pair_settings = pair_settings
        self.pair_records = []
        self.frame_times = None
        self.window_name = "<window_name>"

        root = tk.Tk()
        self.screen_width = root.winfo_screenwidth()
        self.screen_height = root.winfo_screenheight()
        root.destroy()

    @abstractmethod
    def run(self):
        pass

    def _get_user_inputs(self):
        if self.object_classes is None:
            raw_classes = input("Введіть коди класів об'єктів для ідентифікації через пробіл / кому:\n"
                                "(0 - люди, 2 - автомобілі, 24 - рюкзаки, 39 - пляшки, 63 - ноутбуки)\n")
            self.object_classes = list(map(int, re.split(r'[ ,\s\n]+', raw_classes.strip())))
        if self.confidence_coef is None:
            self.confidence_coef = float(input("Введіть коєфіцієнт впевненості моделі (напр. 0.25):\n"))

    @staticmethod
    def _ensure_parent_dir(path: str | Path):
        parent_dir = os.path.dirname(path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

    def _get_preview_scale(self, width: int, height: int) -> float:
        return min(self.screen_width / width, self.screen_height / height) / 1.5

    def _make_preview(self, frame: np.ndarray, scale_factor: float) -> np.ndarray:
        return cv2.resize(frame, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_AREA)

    def _track(self, frame: np.ndarray):
        return self.model.track(
            source=frame,
            classes=self.object_classes,
            conf=self.confidence_coef,
            tracker="botsort.yaml",
            persist=True,
            verbose=False
        )

    def _build_tables(self):
        return build_tracking_tables(self.objects, self.model.names,
                                     include_distance=self.distance_meter is not None,
                                     pair_records=self.pair_records if self.pair_settings is not None else None,
                                     frame_times=self.frame_times)

    def _write_objects_to_excel(self):
        self._ensure_parent_dir(self.output_table_path)
        write_tables_to_excel(self.output_table_path, self._build_tables())

    def _process_predictions(self, frame: np.ndarray, frame_id: int, results, visualizer: Visualizer) -> list:
        curr_object_ids = []

        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            classes = results[0].boxes.cls.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().tolist()
            curr_object_ids = results[0].boxes.id.int().cpu().tolist()
            frame_height, frame_width = frame.shape[:2]
            measurements, centers = {}, {}

            for box, cls, conf, obj_id in zip(boxes, classes, confs, curr_object_ids):
                if obj_id not in self.objects:
                    self.objects[obj_id] = TrackedObject(obj_id, cls)
                curr_obj = self.objects[obj_id]

                class_name = self.model.names[cls]
                distance = None
                if self.distance_meter is not None:
                    distance = self.distance_meter.measure(obj_id, class_name, box, frame_id, (frame_width, frame_height))

                x1, y1, x2, y2 = map(int, box)
                curr_obj.append_position(frame_id, x1, y1, x2, y2, distance)
                if distance is not None:
                    measurements[obj_id] = (cls, distance)
                    centers[obj_id] = ((x1 + x2) // 2, (y1 + y2) // 2)

                label = f"{obj_id} {class_name} {conf:.2f}"
                if distance is not None:
                    label += f" {distance.smoothed.distance:.1f}m" + ("?" if distance.smoothed.truncated else "")

                visualizer.draw_object_bbox(frame, x1, y1, x2, y2, curr_obj.bg_color)
                visualizer.draw_object_label(frame, x1, y1, label, curr_obj.bg_color, curr_obj.text_color)

            if self.pair_settings is not None:
                self._process_pairs(frame, frame_id, measurements, centers, visualizer)

        return curr_object_ids

    def _process_pairs(self, frame: np.ndarray, frame_id: int, measurements: dict, centers: dict, visualizer: Visualizer):
        pairs = compute_pair_distances(measurements, self.pair_settings)
        self.pair_records.extend((frame_id, pair) for pair in pairs)
        for pair in select_pairs_to_show(pairs, self.pair_settings.mode):
            label = f"{pair.distance:.1f}m" + ("?" if pair.unreliable else "")
            visualizer.draw_pair_distance(frame, centers[pair.id_a], centers[pair.id_b], label)

class FrameSeriesObjectTracker(ObjectTracker):
    def __init__(self, model_path: str | Path, output_path: str | Path | None = None, output_table_path: str | Path | None = None, enable_recording: bool = False, enable_table_writing: bool = False, object_classes: list | None = None, confidence_coef: float | None = None, distance_meter: ObjectDistanceMeter | None = None, pair_settings: PairSettings | None = None, plot_dir: str | Path | None = None):
        super().__init__(model_path, output_path, output_table_path, enable_recording, enable_table_writing, object_classes, confidence_coef, distance_meter, pair_settings)

        if plot_dir is not None and distance_meter is None:
            raise ValueError("Для побудови графіків потрібно вказати distance_meter")
        self.plot_dir = plot_dir

        self.tail_length = 50
        self.window_name = "Video tracking (Press Esc or Q to exit)"
        self.end_message = "<end_message>"

    @abstractmethod
    def _open_capture(self) -> cv2.VideoCapture:
        pass

    @abstractmethod
    def _get_frame_size(self, cap: cv2.VideoCapture) -> tuple:
        pass

    @abstractmethod
    def _get_fps(self, cap: cv2.VideoCapture) -> float:
        pass

    @abstractmethod
    def _get_open_error_message(self) -> str:
        pass

    @abstractmethod
    def _get_frame_time(self, frame_id: int, fps: float, start_time: float) -> float:
        pass

    def _get_measured_fps(self, fps: float) -> float:
        return fps

    def _save_plots(self, fps: float):
        from ..output.plotting import PlotSettings, plot_tracking_tables, report_plots

        settings = PlotSettings(self._get_measured_fps(fps), self.frame_times,
                                self.pair_settings.max_distance if self.pair_settings is not None else None)
        paths = plot_tracking_tables(self._build_tables(), self.plot_dir, settings)
        report_plots(paths, self.plot_dir)

    def _draw_active_tails(self, frame: np.ndarray, curr_ids: list, visualizer: Visualizer):
        for obj_id in curr_ids:
            obj = self.objects.get(obj_id)
            if obj and len(obj.positions) > 1:
                visible_points = min(len(obj.positions), self.tail_length)

                points = np.array(
                    [[(pos.rectangle[0] + pos.rectangle[2]) // 2,
                      (pos.rectangle[1] + pos.rectangle[3]) // 2]
                     for pos in obj.positions[-visible_points:]],
                    dtype=np.int32
                )
                visualizer.draw_trajectory(frame, points, obj.bg_color)

    def run(self):
        self._get_user_inputs()

        cap = self._open_capture()
        if not cap.isOpened():
            print(self._get_open_error_message())
            return

        video_width, video_height = self._get_frame_size(cap)
        fps = self._get_fps(cap)

        scale_factor = self._get_preview_scale(video_width, video_height)
        visualizer = Visualizer.from_frame_size(video_width, video_height)

        if self.enable_recording:
            self._ensure_parent_dir(self.output_path)
            async_writer = AsyncVideoWriter(self.output_path, fps=fps)

        self.frame_times = {}
        start_time = time.monotonic()
        frame_id = -1
        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                print(self.end_message)
                break
            frame_id += 1
            self.frame_times[frame_id] = self._get_frame_time(frame_id, fps, start_time)

            results = self._track(frame)

            annotated_frame = frame.copy()
            curr_ids = self._process_predictions(annotated_frame, frame_id, results, visualizer)
            self._draw_active_tails(annotated_frame, curr_ids, visualizer)

            if self.enable_recording:
                rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                async_writer.write(rgb_frame)

            cv2.imshow(self.window_name, self._make_preview(annotated_frame, scale_factor))
            if is_exit_requested(self.window_name):
                print("Користувач перервав роботу.")
                break

        cap.release()
        if self.enable_recording:
            async_writer.close()
        cv2.destroyAllWindows()
        if self.enable_table_writing:
            self._write_objects_to_excel()
        if self.plot_dir is not None:
            self._save_plots(fps)

class VideoObjectTracker(FrameSeriesObjectTracker):
    def __init__(self, model_path: str | Path, video_path: str | Path, output_path: str | Path | None = None, output_table_path: str | Path | None = None, enable_recording: bool = False, enable_table_writing: bool = False, object_classes: list | None = None, confidence_coef: float | None = None, distance_meter: ObjectDistanceMeter | None = None, pair_settings: PairSettings | None = None, plot_dir: str | Path | None = None):
        super().__init__(model_path, output_path, output_table_path, enable_recording, enable_table_writing, object_classes, confidence_coef, distance_meter, pair_settings, plot_dir)
        self.video_path = video_path
        self.end_message = "Відео завершилось."

    def _open_capture(self) -> cv2.VideoCapture:
        return cv2.VideoCapture(str(self.video_path))

    def _get_frame_size(self, cap: cv2.VideoCapture) -> tuple:
        return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def _get_fps(self, cap: cv2.VideoCapture) -> float:
        return cap.get(cv2.CAP_PROP_FPS)

    def _get_open_error_message(self) -> str:
        return f"Помилка: Не вдалося відкрити відео за шляхом {self.video_path}"

    def _get_frame_time(self, frame_id: int, fps: float, start_time: float) -> float:
        return frame_id / fps if fps > 0 else float(frame_id)

class StreamObjectTracker(FrameSeriesObjectTracker):
    def __init__(self, model_path: str | Path, webcam_index: int = 0, output_path: str | Path | None = None, output_table_path: str | Path | None = None, enable_recording: bool = False, enable_table_writing: bool = False, object_classes: list | None = None, confidence_coef: float | None = None, distance_meter: ObjectDistanceMeter | None = None, pair_settings: PairSettings | None = None, plot_dir: str | Path | None = None, frame_width: int = 640, frame_height: int = 480, fps: float = 30):
        super().__init__(model_path, output_path, output_table_path, enable_recording, enable_table_writing, object_classes, confidence_coef, distance_meter, pair_settings, plot_dir)
        self.webcam_index = webcam_index
        self.end_message = "Не вдалося отримати кадр з вебкамери."
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.fps = fps

    def _open_capture(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.webcam_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        return cap

    def _get_frame_size(self, cap: cv2.VideoCapture) -> tuple:
        return self.frame_width, self.frame_height

    def _get_fps(self, cap: cv2.VideoCapture) -> float:
        return self.fps

    def _get_open_error_message(self) -> str:
        return f"Помилка: Не вдалося отримати стрим за вебкамерою ID: {self.webcam_index}"

    def _get_frame_time(self, frame_id: int, fps: float, start_time: float) -> float:
        return time.monotonic() - start_time

    def _get_measured_fps(self, fps: float) -> float:
        if len(self.frame_times) < 2:
            return fps
        duration = max(self.frame_times.values()) - min(self.frame_times.values())
        return (len(self.frame_times) - 1) / duration if duration > 0 else fps

class ImageObjectTracker(ObjectTracker):
    def __init__(self, model_path: str | Path, image_path: str | Path, output_path: str | Path | None = None, output_table_path: str | Path | None = None, enable_recording: bool = False, enable_table_writing: bool = False, object_classes: list | None = None, confidence_coef: float | None = None, distance_meter: ObjectDistanceMeter | None = None, pair_settings: PairSettings | None = None):
        super().__init__(model_path, output_path, output_table_path, enable_recording, enable_table_writing, object_classes, confidence_coef, distance_meter, pair_settings)
        self.image_path = image_path
        self.window_name = "Result (Press any key or close the window to exit)"

    def run(self):
        image = cv2.imread(str(self.image_path))
        if image is None:
            print(f"Помилка: Не вдалося відкрити зображення за шляхом {self.image_path}")
            return

        self._get_user_inputs()

        image_height, image_width = image.shape[:2]
        visualizer = Visualizer.from_frame_size(image_width, image_height)

        results = self._track(image)

        annotated_image = image.copy()
        self._process_predictions(annotated_image, 0, results, visualizer)

        if self.enable_recording:
            self._ensure_parent_dir(self.output_path)
            cv2.imwrite(str(self.output_path), annotated_image)
        if self.enable_table_writing:
            self._write_objects_to_excel()

        scale_factor = self._get_preview_scale(image_width, image_height)
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        cv2.imshow(self.window_name, self._make_preview(annotated_image, scale_factor))
        while cv2.waitKey(100) == -1 and not is_window_closed(self.window_name):
            pass
        cv2.destroyAllWindows()
