import cv2

EXIT_KEYS = (27, ord('q'), ord('Q'))  # Esc працює на будь-якій розкладці; q/Q - лише на англійській


def is_exit_requested(window_name: str, delay: int = 1) -> bool:
    """Чекає на клавішу delay мс і повертає True, якщо користувач хоче закрити вікно:
    натиснув Esc / Q або закрив вікно хрестиком."""
    key = cv2.waitKey(delay) & 0xFF
    if key in EXIT_KEYS:
        return True
    return is_window_closed(window_name)


def is_window_closed(window_name: str) -> bool:
    """Перевіряє, чи закрив користувач вікно хрестиком."""
    try:
        # Win32 / GTK: закрите вікно невидиме (0) або вже не існує (-1)
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        # Qt: закрите вікно знищується повністю, і запит його властивості кидає помилку
        return True


class Visualizer:
    def __init__(self, font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=1.0, thickness=2, pad=10):
        self.font = font
        self.font_scale = font_scale
        self.thickness = thickness
        self.pad = pad

    @classmethod
    def from_frame_size(cls, frame_width: int, frame_height: int, font=cv2.FONT_HERSHEY_SIMPLEX):
        # Масштаб тексту пропорційний розміру кадру, але не менший за 0.5:
        # інакше для малих кадрів (напр. вебкамера 640x480) він стає 0 і підписи зникають.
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

    def draw_trajectory(self, frame, points, color):
        cv2.polylines(frame, [points], isClosed=False, color=color, thickness=self.thickness, lineType=cv2.LINE_AA)
