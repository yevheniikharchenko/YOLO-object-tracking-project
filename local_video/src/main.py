import numpy as np
import cv2
import re
import tkinter as tk
from ultralytics import YOLO

from video_object import VideoObject
from async_video_writer import AsyncVideoWriter
from table_writing import write_objects_to_excel

def main():
    root = tk.Tk()
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    root.destroy()

    model_name = "yolo11n.pt"
    model_dir_path = "../models/"
    model_path = model_dir_path + model_name
    model = YOLO(model_path)

    video_name = "marathon_video"
    input_video_format = ".mp4"
    output_video_format = ".mp4"
    table_format = ".xlsx"

    video_dir_path = "../materials/" + video_name + '/'
    video_path = video_dir_path + video_name + input_video_format
    output_video_path = video_dir_path + "result_" + video_name + output_video_format
    output_table_path = video_dir_path + "result_table_" + video_name + table_format

    cap = cv2.VideoCapture(video_path)

    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    async_writer = AsyncVideoWriter(
        output_video_path,
        fps=fps,
        codec='libx264',
        pixelformat='yuv420p',
        macro_block_size=1
    )

    scale_factor = min(screen_width / video_width, screen_height / video_height) / 1.5
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale : int = round(max(video_width, video_height) / 2000.0)
    thickness = max(int(font_scale * 2), 2)
    pad = int(font_scale * 10)

    objects = {}

    object_classes = list(map(int,
                              re.split(r'[ ,\s\n]+',
                                       input("Введіть коди класів об'єктів для ідентифікації через пробіл / кому:\n"
                                             "(0 - люди, 2 - автомобілі, 24 - рюкзаки, 39 - пляшки, 63 - ноутбуки)\n")
                                       )
                              ))
    confidence_coef = float(input("Введіть коєфіцієнт впевненості моделі:\n"))

    while cap.isOpened():
        frame_id = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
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

        annotated_frame = frame.copy()

        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            classes = results[0].boxes.cls.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().tolist()
            curr_object_ids = results[0].boxes.id.int().cpu().tolist()

            for box, cls, conf, obj_id in zip(boxes, classes, confs, curr_object_ids):
                if not (obj_id in objects):
                    objects[obj_id] = VideoObject(obj_id, cls)
                curr_obj = objects[obj_id]

                x1, y1, x2, y2 = map(int, box)

                curr_obj.append_position(frame_id, x1, y1, x2, y2)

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

        tail_length = 50
        for obj in objects.values():
            if len(obj.positions) > 1:
                frames_missing = frame_id - obj.positions[-1].frame_id
                if frames_missing >= tail_length:
                    continue

                visible_points = tail_length - frames_missing

                if visible_points > 1:
                    points = np.array(
                        [[(pos.rectangle[0] + pos.rectangle[2]) // 2,
                          (pos.rectangle[1] + pos.rectangle[3]) // 2]
                         for pos in obj.positions[-visible_points:]],
                        dtype=np.int32
                    )
                    cv2.polylines(
                        annotated_frame,
                        [points],
                        isClosed=False,
                        color=obj.bg_color,
                        thickness=thickness,
                        lineType=cv2.LINE_AA
                    )

        rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        async_writer.write(rgb_frame)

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

    write_objects_to_excel(output_table_path, objects, model)

    cap.release()
    async_writer.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()