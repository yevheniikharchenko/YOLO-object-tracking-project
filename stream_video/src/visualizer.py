import cv2

class Visualizer:
    def __init__(self, font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=1.0, thickness=2, pad=10):
        self.font = font
        self.font_scale = font_scale
        self.thickness = thickness
        self.pad = pad

    def draw_object_bbox(self, frame, x1, y1, x2, y2, color):
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness=self.thickness * 3)

    def draw_object_label(self, frame, x1, y1, label, bg_color, text_color):
        (w, h), _ = cv2.getTextSize(label, self.font, self.font_scale, self.thickness)

        if y1 - h - self.pad * 2 < 0:
            bg_top_left = (x1, y1)
            bg_bottom_right = (x1 + w + self.pad, y1 + h + self.pad * 2)
            text_org = (x1 + self.pad // 2, y1 + h + self.pad)
        else:
            bg_top_left = (x1, y1 - h - self.pad * 2)
            bg_bottom_right = (x1 + w + self.pad, y1)
            text_org = (x1 + self.pad // 2, y1 - self.pad)

        cv2.rectangle(frame, bg_top_left, bg_bottom_right, bg_color, -1)
        cv2.putText(frame, label, text_org, self.font, self.font_scale, text_color, self.thickness)

    def draw_trajectory(self, frame, points, color):
        cv2.polylines(frame, [points], isClosed=False, color=color, thickness=self.thickness, lineType=cv2.LINE_AA)
