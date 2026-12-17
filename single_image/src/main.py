import cv2
import re
import tkinter as tk
from color_generator import ColorPairGenerator
from ultralytics import YOLO

class Object:
    def __init__(self, obj_id : int, class_id : int, color_pair : tuple = None):
        self.track_id = obj_id
        self.class_id = class_id

        if color_pair is None:
            color_pair = ColorPairGenerator.get_readable_pair()

        self.bg_color = color_pair[0]
        self.text_color = color_pair[1]

    def generate_colors(self):
        self.bg_color, self.text_color = ColorPairGenerator.get_readable_pair()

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

    objects = []

    scale_factor = min(screen_width / image.shape[1], screen_height / image.shape[0]) / 1.5

    annotated_image = results[0].plot(labels=False, conf=False, boxes=False)

    if results[0].boxes is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        classes = results[0].boxes.cls.int().cpu().tolist()
        confs = results[0].boxes.conf.cpu().tolist()
        curr_object_ids = results[0].boxes.id.int().cpu().tolist()

        img_h, img_w = image.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(img_w, img_h) / 2000.0
        thickness = max(int(font_scale * 2), 2)
        pad = int(font_scale * 10)

        for box, cls, conf, obj_id in zip(boxes, classes, confs, curr_object_ids):
            if not (obj_id in [obj.track_id for obj in objects]):
                objects.append(Object(obj_id, cls))
                curr_obj = objects[-1]
            else:
                for idx, obj in enumerate(objects):
                    if obj_id == obj.track_id:
                        curr_obj = obj
                        break

            x1, y1, x2, y2 = map(int, box)
            class_name = model.names[cls]
            bg_color = curr_obj.bg_color
            text_color = curr_obj.text_color

            label = f"{obj_id} {class_name} {conf:.2f}"

            (w, h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

            if y1 - h - pad * 2 < 0:
                label_bg_top_left = (x1, y1)
                label_bg_bottom_right = (x1 + w + pad, y1 + h + pad * 2)
                label_text_org = (x1 + pad // 2, y1 + h + pad)
            else:
                label_bg_top_left = (x1, y1 - h - pad * 2)
                label_bg_bottom_right = (x1 + w + pad, y1)
                label_text_org = (x1 + pad // 2, y1 - pad)

            cv2.rectangle(annotated_image, label_bg_top_left, label_bg_bottom_right, bg_color, -1)
            cv2.putText(
                img=annotated_image,
                text=label,
                org=label_text_org,
                fontFace=font,
                fontScale=font_scale,
                color=text_color,
                thickness=thickness
            )

            object_bg_top_left = (x1, y1)
            object_bg_bottom_right = (x2, y2)
            cv2.rectangle(annotated_image, object_bg_top_left, object_bg_bottom_right, bg_color,
                          thickness=thickness * 3)

    resized_image = cv2.resize(annotated_image, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_AREA)

    window_name = "Result (Press any key or close the window to exit)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    cv2.imwrite("../materials/result_" + image_name, resized_image)
    cv2.imshow(window_name, resized_image)

    # waitKey(0) не помічає закриття вікна хрестиком і зависає, тому чекаємо короткими кроками:
    # будь-яка клавіша (не залежить від розкладки) або закрите вікно завершують роботу
    while cv2.waitKey(100) == -1:
        try:
            # Win32 / GTK: закрите вікно невидиме (0) або вже не існує (-1)
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            # Qt: закрите вікно знищується повністю, і запит його властивості кидає помилку
            break
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()