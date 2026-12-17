import pandas as pd
from pathlib import Path

DISTANCE_HEADER = ["X_m", "Y_m", "Z_m", "Distance_m", "Raw_Z_m", "Raw_Distance_m", "Dimension", "Truncated"]


def _distance_columns(distance) -> dict:
    if distance is None:
        return {}
    smoothed, raw = distance.smoothed, distance.raw
    x, y, z = (round(coordinate, 3) for coordinate in smoothed.position)
    return {"X_m": x, "Y_m": y, "Z_m": z, "Distance_m": round(smoothed.distance, 3),
            "Raw_Z_m": round(raw.depth, 3), "Raw_Distance_m": round(raw.distance, 3),
            "Dimension": raw.dimension, "Truncated": raw.truncated}


def write_objects_to_excel(filepath : str | Path, objects : dict, class_names, include_distance: bool = False):
    with pd.ExcelWriter(filepath, mode='w', engine='openpyxl') as writer:
        name_header = ["ID", "Class"]
        frame_header = ["Frame_ID", "X1", "Y1", "X2", "Y2"] + (DISTANCE_HEADER if include_distance else [])

        for obj in objects.values():
            class_name = class_names[obj.class_id]
            sheet_name = f"{obj.track_id} {class_name}"
            df_name = pd.DataFrame([{"ID" : obj.track_id, "Class" : class_name}, {}], columns=name_header)
            df_name.to_excel(writer, sheet_name=sheet_name, index=False, header=name_header)

            frames_row = writer.sheets[sheet_name].max_row
            rows = []
            for position in obj.positions:
                x1, y1, x2, y2 = position.rectangle
                row = {"Frame_ID" : position.frame_id, "X1" : x1, "Y1" : y1, "X2" : x2, "Y2" : y2}
                if include_distance:
                    row |= _distance_columns(position.distance)
                rows.append(row)
            df_frames = pd.DataFrame(rows, columns=frame_header)
            df_frames.to_excel(writer, sheet_name=sheet_name, index=False, header=frame_header, startrow=frames_row)
