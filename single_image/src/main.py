import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import re
import tkinter as tk
from ultralytics import YOLO

from lib.video_object import VideoObject
from lib.visualizer import Visualizer, is_window_closed

def main():
    root = tk.Tk()
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    root.destroy()

    model_name = "yolo11n.pt"
    model_dir_path = "../models/"
    model_path = model_dir_path + model_name
    model = YOLO(model_path)

    image_name = "people_crowd.jpg"
    image_dir_path = "../materials/"
    image_path = image_dir_path + image_name
    image = cv2.imread(image_path)

    object_classes = list(map(int, re.split(r'[ ,\s\n]+', input('''Введіть коди класів об'єктів для ідентифікації через пробіл / кому:
     (0\t - люди,
     2\t - автомобілі,
     24\t - рюкзаки,
     39\t - пляшки,
     63\t - ноутбуки)
    ''').strip())))
    confidence_coef = float(input('''Введіть коєфіцієнт впевненості моделі:
    '''))

    results = model.track(
        source=image,
        classes=object_classes,
        conf=confidence_coef,
        tracker="botsort.yaml",
        persist=True
    )

    objects = {}

    scale_factor = min(screen_width / image.shape[1], screen_height / image.shape[0]) / 1.5

    annotated_image = results[0].plot(labels=False, conf=False, boxes=False)

    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        classes = results[0].boxes.cls.int().cpu().tolist()
        confs = results[0].boxes.conf.cpu().tolist()
        curr_object_ids = results[0].boxes.id.int().cpu().tolist()

        img_h, img_w = image.shape[:2]
        visualizer = Visualizer.from_frame_size(img_w, img_h)

        for box, cls, conf, obj_id in zip(boxes, classes, confs, curr_object_ids):
            if obj_id not in objects:
                objects[obj_id] = VideoObject(obj_id, cls)
            curr_obj = objects[obj_id]

            x1, y1, x2, y2 = map(int, box)
            class_name = model.names[cls]
            label = f"{obj_id} {class_name} {conf:.2f}"

            visualizer.draw_object_bbox(annotated_image, x1, y1, x2, y2, curr_obj.bg_color)
            visualizer.draw_object_label(annotated_image, x1, y1, label, curr_obj.bg_color, curr_obj.text_color)

    resized_image = cv2.resize(annotated_image, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_AREA)

    window_name = "Result (Press any key or close the window to exit)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    cv2.imwrite("../materials/result_" + image_name, resized_image)
    cv2.imshow(window_name, resized_image)

    while cv2.waitKey(100) == -1 and not is_window_closed(window_name):
        pass
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()