import pandas as pd
from pathlib import Path

EXCEL_MAX_DATA_ROWS = 1_048_575
PAIRS_HEADER = ["Frame_ID", "ID_A", "Class_A", "ID_B", "Class_B", "Distance_m", "Raw_Distance_m", "Unreliable"]
PAIRS_SUMMARY_HEADER = ["ID_A", "Class_A", "ID_B", "Class_B", "Frames", "Reliable_Frames",
                        "Min_Distance_m", "Mean_Distance_m", "Max_Distance_m", "Min_Distance_Frame_ID"]
DISTANCE_HEADER = ["X_m", "Y_m", "Z_m", "Distance_m", "Raw_Z_m", "Raw_Distance_m", "Dimension", "Truncated"]


def _distance_columns(distance) -> dict:
    if distance is None:
        return {}
    smoothed, raw = distance.smoothed, distance.raw
    x, y, z = (round(coordinate, 3) for coordinate in smoothed.position)
    return {"X_m": x, "Y_m": y, "Z_m": z, "Distance_m": round(smoothed.distance, 3),
            "Raw_Z_m": round(raw.depth, 3), "Raw_Distance_m": round(raw.distance, 3),
            "Dimension": raw.dimension, "Truncated": raw.truncated}


def _pairs_frame(pair_records: list, class_names) -> pd.DataFrame:
    rows = [{"Frame_ID": frame_id, "ID_A": pair.id_a, "Class_A": class_names[pair.class_id_a],
             "ID_B": pair.id_b, "Class_B": class_names[pair.class_id_b],
             "Distance_m": round(pair.distance, 3), "Raw_Distance_m": round(pair.raw_distance, 3),
             "Unreliable": pair.unreliable}
            for frame_id, pair in pair_records]
    return pd.DataFrame(rows, columns=PAIRS_HEADER)


def _pairs_summary_frame(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (id_a, class_a, id_b, class_b), group in pairs.groupby(["ID_A", "Class_A", "ID_B", "Class_B"], sort=True):
        reliable = group[~group["Unreliable"].astype(bool)]
        row = {"ID_A": id_a, "Class_A": class_a, "ID_B": id_b, "Class_B": class_b,
               "Frames": len(group), "Reliable_Frames": len(reliable)}
        if len(reliable):
            closest = reliable.loc[reliable["Distance_m"].idxmin()]
            row |= {"Min_Distance_m": closest["Distance_m"],
                    "Mean_Distance_m": round(reliable["Distance_m"].mean(), 3),
                    "Max_Distance_m": reliable["Distance_m"].max(),
                    "Min_Distance_Frame_ID": closest["Frame_ID"]}
        rows.append(row)
    summary = pd.DataFrame(rows, columns=PAIRS_SUMMARY_HEADER)
    summary["Min_Distance_Frame_ID"] = summary["Min_Distance_Frame_ID"].astype("Int64")
    return summary


def write_objects_to_excel(filepath : str | Path, objects : dict, class_names, include_distance: bool = False,
                           pair_records: list | None = None):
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

        if pair_records is not None:
            pairs = _pairs_frame(pair_records, class_names)
            for part, start in enumerate(range(0, max(len(pairs), 1), EXCEL_MAX_DATA_ROWS), start=1):
                sheet_name = "Pairs" if part == 1 else f"Pairs_{part}"
                pairs.iloc[start:start + EXCEL_MAX_DATA_ROWS].to_excel(writer, sheet_name=sheet_name, index=False)
            _pairs_summary_frame(pairs).to_excel(writer, sheet_name="Pairs_summary", index=False)
