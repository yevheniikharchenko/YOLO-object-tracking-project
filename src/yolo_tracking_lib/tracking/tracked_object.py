from ..visualization.color_generator import ColorPairGenerator
from ..distance.meter import DistanceMeasurement

class FramePosition:
    def __init__(self, frame_id : int, x1 : int, y1 : int, x2 : int, y2 : int, distance: DistanceMeasurement | None = None):
        self.frame_id = frame_id
        self.rectangle = (x1, y1, x2, y2)
        self.distance = distance

class TrackedObject:
    def __init__(self, obj_id: int, class_id: int, color_pair: tuple = None):
        self.track_id = obj_id
        self.class_id = class_id

        if color_pair is None:
            color_pair = ColorPairGenerator.get_readable_pair()

        self.bg_color = color_pair[0]
        self.text_color = color_pair[1]

        self.positions = []

    def generate_colors(self):
        self.bg_color, self.text_color = ColorPairGenerator.get_readable_pair()

    def append_position(self, frame_id : int, x1 : int, y1 : int, x2 : int, y2 : int, distance: DistanceMeasurement | None = None):
        self.positions.append(FramePosition(frame_id, x1, y1, x2, y2, distance))

if __name__ == "__main__":
    pass