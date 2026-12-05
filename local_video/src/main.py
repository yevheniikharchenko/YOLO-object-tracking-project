import cv2
import re
import tkinter as tk
from color_generator import ColorPairGenerator
from ultralytics import YOLO

class Object:
    def __init__(self, obj_id: int, class_id: int, color_pair: tuple = None):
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

    video_name = "cars_driving_video.mp4"
    video_dir_path = "../materials/"
    video_path = video_dir_path + video_name
    cap = cv2.VideoCapture(video_path)

    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    output_path = video_dir_path + "result_" + video_name
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    output_writer = cv2.VideoWriter(output_path, fourcc, fps, (video_width, video_height))

    scale_factor = min(screen_width / video_width, screen_height / video_height) / 1.5
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(video_width, video_height) / 2000.0
    thickness = max(int(font_scale * 2), 2)
    pad = int(font_scale * 10)
    bg_color = (255, 0, 0)
    text_color = (255, 255, 255)

    objects = []

    object_classes = list(map(int,
                              re.split(r'[ ,\s\n]+',
                                       input("Введіть коди класів об'єктів для ідентифікації через пробіл / кому:\n"
                                             "(0 - люди, 2 - автомобілі, 24 - рюкзаки, 39 - пляшки, 63 - ноутбуки)\n")
                                       )
                              ))
    confidence_coef = float(input("Введіть коєфіцієнт впевненості моделі:\n"))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Video ended.")
            break

        results = model.track(
            source=frame,
            classes=object_classes,
            conf=confidence_coef,
            tracker="botsort.yaml",
            persist=True,
            verbose=False
        )

        annotated_frame = results[0].plot(labels=False, conf=False, boxes=False)

        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            classes = results[0].boxes.cls.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().tolist()
            curr_object_ids = results[0].boxes.id.int().cpu().tolist()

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

                cv2.rectangle(annotated_frame, label_bg_top_left, label_bg_bottom_right, bg_color, -1)
                cv2.putText(
                    img=annotated_frame,
                    text=label,
                    org=label_text_org,
                    fontFace=font,
                    fontScale=font_scale,
                    color=text_color,
                    thickness=thickness
                )

                object_bg_top_left = (x1, y1)
                object_bg_bottom_right = (x2, y2)
                cv2.rectangle(annotated_frame, object_bg_top_left, object_bg_bottom_right, bg_color,
                              thickness=thickness * 3)

        output_writer.write(annotated_frame)

        preview_frame = cv2.resize(
            annotated_frame,
            None,
            fx=scale_factor,
            fy=scale_factor,
            interpolation=cv2.INTER_AREA
        )
        cv2.imshow("Video tracking (Press Q to exit)", preview_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("User quit.")
            break

    cap.release()
    output_writer.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()