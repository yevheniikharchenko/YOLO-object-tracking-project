import numpy as np
import cv2
from ultralytics import YOLO
import tkinter as tk
import re
import os

from visualizer import Visualizer, is_exit_requested
from async_video_writer import AsyncVideoWriter
from video_object import VideoObject
from table_writing import write_objects_to_excel

class VideoObjectTracker:
    def __init__(self, model_path: str, video_path: str, output_video_path: str, output_table_path: str):
        self.model = YOLO(model_path)
        self.video_path = video_path
        self.output_video_path = output_video_path
        self.output_table_path = output_table_path

        self.objects = {}
        self.object_classes = []
        self.confidence_coef = 0.5
        self.tail_length = 50
        self.window_name = "Video tracking (Press Esc or Q to exit)"

        root = tk.Tk()
        self.screen_width = root.winfo_screenwidth()
        self.screen_height = root.winfo_screenheight()
        root.destroy()

    def _get_user_inputs(self):
        raw_classes = input("Введіть коди класів об'єктів для ідентифікації через пробіл / кому:\n"
                            "(0 - люди, 2 - автомобілі, 24 - рюкзаки, 39 - пляшки, 63 - ноутбуки)\n")
        self.object_classes = list(map(int, re.split(r'[ ,\s\n]+', raw_classes)))
        self.confidence_coef = float(input("Введіть коєфіцієнт впевненості моделі (напр. 0.25):\n"))

    def _write_objects_to_excel(self):
        write_objects_to_excel(self.output_table_path, self.objects, self.model.names)

    def _process_predictions(self, frame: np.ndarray, frame_id: int, results, video_visualizer: Visualizer) -> list:
        curr_object_ids = []

        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            classes = results[0].boxes.cls.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().tolist()
            curr_object_ids = results[0].boxes.id.int().cpu().tolist()

            for box, cls, conf, obj_id in zip(boxes, classes, confs, curr_object_ids):
                if obj_id not in self.objects:
                    self.objects[obj_id] = VideoObject(obj_id, cls)
                curr_obj = self.objects[obj_id]

                x1, y1, x2, y2 = map(int, box)
                curr_obj.append_position(frame_id, x1, y1, x2, y2)

                # Візуалізація об'єкта
                class_name = self.model.names[cls]
                label = f"{obj_id} {class_name} {conf:.2f}"

                video_visualizer.draw_object_bbox(frame, x1, y1, x2, y2, curr_obj.bg_color)
                video_visualizer.draw_object_label(frame, x1, y1, label, curr_obj.bg_color, curr_obj.text_color)

        return curr_object_ids

    def _draw_active_tails(self, frame: np.ndarray, frame_id: int, curr_ids: list, video_visualizer: Visualizer):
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
                video_visualizer.draw_trajectory(frame, points, obj.bg_color)


    def run(self):
        self._get_user_inputs()

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print(f"Помилка: Не вдалося відкрити відео за шляхом {self.video_path}")
            return

        video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        scale_factor = min(self.screen_width / video_width, self.screen_height / video_height) / 1.5
        font_scale = round(max(video_width, video_height) / 2000.0)
        thickness = max(int(font_scale * 2), 2)
        pad = int(font_scale * 10)
        video_visualizer = Visualizer(font_scale=font_scale, thickness=thickness, pad=pad)

        async_writer = AsyncVideoWriter(self.output_video_path, fps=fps)

        while cap.isOpened():
            frame_id = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            ret, frame = cap.read()

            if not ret:
                print("Відео завершилось.")
                break

            results = self.model.track(
                source=frame,
                classes=self.object_classes,
                conf=self.confidence_coef,
                tracker="botsort.yaml",
                persist=True,
                verbose=False
            )

            annotated_frame = frame.copy()

            curr_ids = self._process_predictions(annotated_frame, frame_id, results, video_visualizer)
            self._draw_active_tails(annotated_frame, frame_id, curr_ids, video_visualizer)

            rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            async_writer.write(rgb_frame)

            preview_frame = cv2.resize(annotated_frame, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_AREA)
            cv2.imshow(self.window_name, preview_frame)
            if is_exit_requested(self.window_name):
                print("Користувач перервав роботу.")
                break

        cap.release()
        async_writer.close()
        cv2.destroyAllWindows()
        self._write_objects_to_excel()

class StreamObjectTracker:
    def __init__(self, model_path: str, webcam_index: int, output_video_path: str, output_table_path: str, enable_video_writing: bool = False, enable_table_writing: bool = False):
        self.model = YOLO(model_path)
        self.webcam_index = webcam_index
        self.output_video_path = output_video_path
        self.output_table_path = output_table_path

        self.fps = 30
        self.objects = {}
        self.object_classes = []
        self.confidence_coef = 0.5
        self.tail_length = 50
        self.window_name = "Video tracking (Press Esc or Q to exit)"
        self.enable_video_writing = enable_video_writing
        self.enable_table_writing = enable_table_writing

        root = tk.Tk()
        self.screen_width = root.winfo_screenwidth()
        self.screen_height = root.winfo_screenheight()
        root.destroy()

    def _get_user_inputs(self):
        raw_classes = input("Введіть коди класів об'єктів для ідентифікації через пробіл / кому:\n"
                            "(0 - люди, 2 - автомобілі, 24 - рюкзаки, 39 - пляшки, 63 - ноутбуки)\n")
        self.object_classes = list(map(int, re.split(r'[ ,\s\n]+', raw_classes)))
        self.confidence_coef = float(input("Введіть коєфіцієнт впевненості моделі (напр. 0.25):\n"))

    def _write_objects_to_excel(self):
        write_objects_to_excel(self.output_table_path, self.objects, self.model.names)

    def _process_predictions(self, frame: np.ndarray, frame_id: int, results, video_visualizer: Visualizer) -> list:
        curr_object_ids = []

        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            classes = results[0].boxes.cls.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().tolist()
            curr_object_ids = results[0].boxes.id.int().cpu().tolist()

            for box, cls, conf, obj_id in zip(boxes, classes, confs, curr_object_ids):
                if obj_id not in self.objects:
                    self.objects[obj_id] = VideoObject(obj_id, cls)
                curr_obj = self.objects[obj_id]

                x1, y1, x2, y2 = map(int, box)
                curr_obj.append_position(frame_id, x1, y1, x2, y2)

                class_name = self.model.names[cls]
                label = f"{obj_id} {class_name} {conf:.2f}"

                video_visualizer.draw_object_bbox(frame, x1, y1, x2, y2, curr_obj.bg_color)
                video_visualizer.draw_object_label(frame, x1, y1, label, curr_obj.bg_color, curr_obj.text_color)

        return curr_object_ids

    def _draw_active_tails(self, frame: np.ndarray, frame_id: int, curr_ids: list, video_visualizer: Visualizer):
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
                video_visualizer.draw_trajectory(frame, points, obj.bg_color)


    def run(self):
        self._get_user_inputs()

        cap = cv2.VideoCapture(self.webcam_index)
        if not cap.isOpened():
            print(f"Помилка: Не вдалося отримати стрим за вебкамерою ID: {self.webcam_index}")
            return

        video_width = 640
        video_height = 480
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        scale_factor = min(self.screen_width / video_width, self.screen_height / video_height) / 1.5
        video_visualizer = Visualizer.from_frame_size(video_width, video_height)
        # Створюємо папки для результатів лише тоді, коли щось буде записано
        if self.enable_video_writing:
            os.makedirs(os.path.dirname(self.output_video_path), exist_ok=True)
        if self.enable_table_writing:
            os.makedirs(os.path.dirname(self.output_table_path), exist_ok=True)

        if self.enable_video_writing:
            async_writer = AsyncVideoWriter(self.output_video_path, fps=self.fps)

        # Для вебкамери CAP_PROP_POS_FRAMES не підтримується (повертає 0 або -1),
        # тому номер кадру рахуємо самостійно
        frame_id = -1
        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                print("Не вдалося отримати кадр з вебкамери.")
                break
            frame_id += 1

            results = self.model.track(
                source=frame,
                classes=self.object_classes,
                conf=self.confidence_coef,
                tracker="botsort.yaml",
                persist=True,
                verbose=False
            )

            annotated_frame = frame.copy()

            curr_ids = self._process_predictions(annotated_frame, frame_id, results, video_visualizer)
            self._draw_active_tails(annotated_frame, frame_id, curr_ids, video_visualizer)

            rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

            if self.enable_video_writing:
                async_writer.write(rgb_frame)

            preview_frame = cv2.resize(annotated_frame, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_AREA)
            cv2.imshow(self.window_name, preview_frame)
            if is_exit_requested(self.window_name):
                print("Користувач перервав роботу.")
                break

        cap.release()
        if self.enable_video_writing:
            async_writer.close()
        cv2.destroyAllWindows()
        if self.enable_table_writing:
            self._write_objects_to_excel()