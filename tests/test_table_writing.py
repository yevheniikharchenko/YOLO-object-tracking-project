import pandas as pd
import pytest

from yolo_tracking_lib.distance.pairs import PairDistance
from yolo_tracking_lib.output import table_writing
from yolo_tracking_lib.output.table_writing import write_objects_to_excel

CLASS_NAMES = {0: "person", 2: "car"}


def pair(id_a, id_b, distance, unreliable=False, class_b=0):
    return PairDistance(id_a, 0, id_b, class_b, distance, distance + 0.1, unreliable)


def test_pairs_and_summary_sheets(tmp_path):
    records = [
        (0, pair(1, 2, 3.0)),
        (0, pair(1, 5, 4.0, class_b=2)),
        (1, pair(1, 2, 2.0)),
        (2, pair(1, 2, 1.0, unreliable=True)),
        (2, pair(1, 5, 6.0, unreliable=True, class_b=2)),
    ]
    path = tmp_path / "table.xlsx"
    write_objects_to_excel(path, {}, CLASS_NAMES, include_distance=True, pair_records=records)

    pairs = pd.read_excel(path, sheet_name="Pairs")
    assert list(pairs.columns) == table_writing.PAIRS_HEADER
    assert len(pairs) == 5
    assert pairs.iloc[1].to_dict() == {"Frame_ID": 0, "ID_A": 1, "Class_A": "person", "ID_B": 5, "Class_B": "car",
                                       "Distance_m": 4.0, "Raw_Distance_m": 4.1, "Unreliable": False}

    summary = pd.read_excel(path, sheet_name="Pairs_summary").set_index(["ID_A", "ID_B"])
    first = summary.loc[(1, 2)]
    assert (first["Frames"], first["Reliable_Frames"]) == (3, 2)
    assert first["Min_Distance_m"] == pytest.approx(2.0)
    assert first["Mean_Distance_m"] == pytest.approx(2.5)
    assert first["Max_Distance_m"] == pytest.approx(3.0)
    assert first["Min_Distance_Frame_ID"] == 1
    second = summary.loc[(1, 5)]
    assert (second["Class_B"], second["Frames"], second["Reliable_Frames"]) == ("car", 2, 1)
    assert second["Min_Distance_m"] == pytest.approx(4.0)


def test_pair_without_reliable_frames_has_empty_statistics(tmp_path):
    path = tmp_path / "table.xlsx"
    write_objects_to_excel(path, {}, CLASS_NAMES, pair_records=[(0, pair(1, 2, 1.0, unreliable=True))])
    summary = pd.read_excel(path, sheet_name="Pairs_summary")
    assert summary.loc[0, "Reliable_Frames"] == 0
    assert pd.isna(summary.loc[0, "Min_Distance_m"])


def test_empty_pairs_still_create_sheets(tmp_path):
    path = tmp_path / "table.xlsx"
    write_objects_to_excel(path, {}, CLASS_NAMES, pair_records=[])
    sheets = pd.read_excel(path, sheet_name=None)
    assert list(sheets["Pairs"].columns) == table_writing.PAIRS_HEADER
    assert list(sheets["Pairs_summary"].columns) == table_writing.PAIRS_SUMMARY_HEADER


def test_large_pairs_table_is_split(tmp_path, monkeypatch):
    monkeypatch.setattr(table_writing, "EXCEL_MAX_DATA_ROWS", 2)
    path = tmp_path / "table.xlsx"
    write_objects_to_excel(path, {}, CLASS_NAMES, pair_records=[(frame_id, pair(1, 2, 1.0)) for frame_id in range(5)])
    sheets = pd.read_excel(path, sheet_name=None)
    assert [len(sheets[name]) for name in ("Pairs", "Pairs_2", "Pairs_3")] == [2, 2, 1]
    assert sheets["Pairs_summary"].loc[0, "Frames"] == 5
