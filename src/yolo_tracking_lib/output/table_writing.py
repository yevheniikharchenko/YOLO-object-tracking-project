from dataclasses import dataclass
from pathlib import Path

import pandas as pd

EXCEL_MAX_DATA_ROWS = 1_048_575
PAIRS_SHEET = "Pairs"
PAIRS_SUMMARY_SHEET = "Pairs_summary"
PAIRS_HEADER = ["Frame_ID", "ID_A", "Class_A", "ID_B", "Class_B", "Distance_m", "Raw_Distance_m", "Unreliable"]
PAIRS_SUMMARY_HEADER = ["ID_A", "Class_A", "ID_B", "Class_B", "Frames", "Reliable_Frames",
                        "Min_Distance_m", "Mean_Distance_m", "Max_Distance_m", "Min_Distance_Frame_ID"]
POSITION_HEADER = ["Frame_ID", "X1", "Y1", "X2", "Y2"]
DISTANCE_HEADER = ["X_m", "Y_m", "Z_m", "Distance_m", "Raw_Z_m", "Raw_Distance_m", "Dimension", "Truncated"]
NAME_HEADER = ["ID", "Class"]
FRAMES_START_ROW = 3


@dataclass
class ObjectTable:
    track_id: int
    class_name: str
    frames: pd.DataFrame


@dataclass
class TrackingTables:
    objects: list[ObjectTable]
    pairs: pd.DataFrame | None = None


def _with_time(header: list, frame_times: dict | None) -> list:
    return header[:1] + ["Time_s"] + header[1:] if frame_times is not None else list(header)


def _time_column(frame_id: int, frame_times: dict | None) -> dict:
    if frame_times is None:
        return {}
    time = frame_times.get(frame_id)
    return {"Time_s": None if time is None else round(time, 3)}


def _distance_columns(distance) -> dict:
    if distance is None:
        return {}
    smoothed, raw = distance.smoothed, distance.raw
    x, y, z = (round(coordinate, 3) for coordinate in smoothed.position)
    return {"X_m": x, "Y_m": y, "Z_m": z, "Distance_m": round(smoothed.distance, 3),
            "Raw_Z_m": round(raw.depth, 3), "Raw_Distance_m": round(raw.distance, 3),
            "Dimension": raw.dimension, "Truncated": raw.truncated}


def object_frame(obj, include_distance: bool = False, frame_times: dict | None = None) -> pd.DataFrame:
    header = _with_time(POSITION_HEADER, frame_times) + (DISTANCE_HEADER if include_distance else [])
    rows = []
    for position in obj.positions:
        x1, y1, x2, y2 = position.rectangle
        row = {"Frame_ID": position.frame_id, "X1": x1, "Y1": y1, "X2": x2, "Y2": y2}
        row |= _time_column(position.frame_id, frame_times)
        if include_distance:
            row |= _distance_columns(position.distance)
        rows.append(row)
    return pd.DataFrame(rows, columns=header)


def object_tables(objects: dict, class_names, include_distance: bool = False,
                  frame_times: dict | None = None) -> list[ObjectTable]:
    return [ObjectTable(obj.track_id, class_names[obj.class_id], object_frame(obj, include_distance, frame_times))
            for obj in objects.values()]


def pairs_frame(pair_records: list, class_names, frame_times: dict | None = None) -> pd.DataFrame:
    rows = []
    for frame_id, pair in pair_records:
        row = {"Frame_ID": frame_id, "ID_A": pair.id_a, "Class_A": class_names[pair.class_id_a],
               "ID_B": pair.id_b, "Class_B": class_names[pair.class_id_b],
               "Distance_m": round(pair.distance, 3), "Raw_Distance_m": round(pair.raw_distance, 3),
               "Unreliable": pair.unreliable}
        rows.append(row | _time_column(frame_id, frame_times))
    return pd.DataFrame(rows, columns=_with_time(PAIRS_HEADER, frame_times))


def pairs_summary_frame(pairs: pd.DataFrame) -> pd.DataFrame:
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


def build_tracking_tables(objects: dict, class_names, include_distance: bool = False,
                          pair_records: list | None = None, frame_times: dict | None = None) -> TrackingTables:
    pairs = None if pair_records is None else pairs_frame(pair_records, class_names, frame_times)
    return TrackingTables(object_tables(objects, class_names, include_distance, frame_times), pairs)


def write_tables_to_excel(filepath: str | Path, tables: TrackingTables):
    with pd.ExcelWriter(filepath, mode='w', engine='openpyxl') as writer:
        for table in tables.objects:
            sheet_name = f"{table.track_id} {table.class_name}"
            df_name = pd.DataFrame([{"ID": table.track_id, "Class": table.class_name}, {}], columns=NAME_HEADER)
            df_name.to_excel(writer, sheet_name=sheet_name, index=False, header=NAME_HEADER)
            table.frames.to_excel(writer, sheet_name=sheet_name, index=False, startrow=FRAMES_START_ROW)

        if tables.pairs is not None:
            pairs = tables.pairs
            for part, start in enumerate(range(0, max(len(pairs), 1), EXCEL_MAX_DATA_ROWS), start=1):
                sheet_name = PAIRS_SHEET if part == 1 else f"{PAIRS_SHEET}_{part}"
                pairs.iloc[start:start + EXCEL_MAX_DATA_ROWS].to_excel(writer, sheet_name=sheet_name, index=False)
            pairs_summary_frame(pairs).to_excel(writer, sheet_name=PAIRS_SUMMARY_SHEET, index=False)


def write_objects_to_excel(filepath: str | Path, objects: dict, class_names, include_distance: bool = False,
                           pair_records: list | None = None, frame_times: dict | None = None):
    write_tables_to_excel(filepath, build_tracking_tables(objects, class_names, include_distance,
                                                          pair_records, frame_times))


def _is_pairs_sheet(sheet_name: str) -> bool:
    return sheet_name == PAIRS_SHEET or (sheet_name.startswith(f"{PAIRS_SHEET}_")
                                         and sheet_name[len(PAIRS_SHEET) + 1:].isdigit())


def read_tables_from_excel(filepath: str | Path) -> TrackingTables:
    try:
        sheets = pd.read_excel(filepath, sheet_name=None, header=None)
    except (ValueError, OSError) as error:
        raise ValueError(f"Не вдалося прочитати таблицю {filepath}: {error}") from None

    objects, pair_parts = [], []
    for sheet_name, sheet in sheets.items():
        if sheet_name == PAIRS_SUMMARY_SHEET:
            continue
        if _is_pairs_sheet(sheet_name):
            part = sheet.iloc[1:].reset_index(drop=True)
            part.columns = list(sheet.iloc[0])
            pair_parts.append(part)
            continue
        if len(sheet) <= FRAMES_START_ROW or list(sheet.iloc[0, :2]) != NAME_HEADER:
            raise ValueError(f"Аркуш '{sheet_name}' у таблиці {filepath} має невідому структуру")
        frames = sheet.iloc[FRAMES_START_ROW + 1:].reset_index(drop=True)
        frames.columns = list(sheet.iloc[FRAMES_START_ROW])
        frames = frames.loc[:, [column for column in frames.columns if isinstance(column, str)]]
        objects.append(ObjectTable(int(sheet.iloc[1, 0]), str(sheet.iloc[1, 1]), frames.infer_objects()))

    pairs = pd.concat(pair_parts, ignore_index=True).infer_objects() if pair_parts else None
    return TrackingTables(objects, pairs)
