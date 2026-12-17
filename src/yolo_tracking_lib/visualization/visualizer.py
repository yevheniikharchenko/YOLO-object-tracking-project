import cv2

EXIT_KEYS = (27, ord('q'), ord('Q'))


def is_exit_requested(window_name: str, delay: int = 1) -> bool:
    key = cv2.waitKey(delay) & 0xFF
    if key in EXIT_KEYS:
        return True
    return is_window_closed(window_name)


def is_window_closed(window_name: str) -> bool:
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


class Visualizer:
    def __init__(self, font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=1.0, thickness=2, pad=10):
        self.font = font
        self.font_scale = font_scale
        self.thickness = thickness
        self.pad = pad

    @classmethod
    def from_frame_size(cls, frame_width: int, frame_height: int, font=cv2.FONT_HERSHEY_SIMPLEX):
        font_scale = max(max(frame_width, frame_height) / 2000.0, 0.5)
        thickness = max(int(font_scale * 2), 2)
        pad = max(int(font_scale * 10), 5)
        return cls(font=font, font_scale=font_scale, thickness=thickness, pad=pad)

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

    def draw_pair_distance(self, frame, point_a, point_b, label, line_color=(255, 255, 255),
                           bg_color=(0, 0, 0), text_color=(255, 255, 255)):
        cv2.line(frame, point_a, point_b, line_color, thickness=self.thickness, lineType=cv2.LINE_AA)

        (w, h), _ = cv2.getTextSize(label, self.font, self.font_scale, self.thickness)
        center_x, center_y = (point_a[0] + point_b[0]) // 2, (point_a[1] + point_b[1]) // 2
        top_left = (center_x - w // 2 - self.pad // 2, center_y - h // 2 - self.pad // 2)
        bottom_right = (center_x + w // 2 + self.pad // 2, center_y + h // 2 + self.pad // 2)
        cv2.rectangle(frame, top_left, bottom_right, bg_color, -1)
        cv2.putText(frame, label, (center_x - w // 2, center_y + h // 2), self.font, self.font_scale,
                    text_color, self.thickness)

    def draw_trajectory(self, frame, points, color):
        cv2.polylines(frame, [points], isClosed=False, color=color, thickness=self.thickness, lineType=cv2.LINE_AA)
