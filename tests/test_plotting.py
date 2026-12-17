import numpy as np
import pandas as pd
import pytest

from yolo_tracking_lib.cli import main
from yolo_tracking_lib.distance.pairs import PairDistance
from yolo_tracking_lib.output import plotting
from yolo_tracking_lib.output.plotting import (
    PlotSettings,
    TimeAxis,
    estimate_fps,
    frame_tick_step,
    plot_tracking_tables,
)
from yolo_tracking_lib.output.table_writing import (
    ObjectTable,
    TrackingTables,
    pairs_frame,
    read_tables_from_excel,
    write_tables_to_excel,
)


def object_table(track_id, frames, fps=30.0, truncated=(), class_name="person", with_time=True):
    frames = np.asarray(frames)
    data = {"Frame_ID": frames}
    if with_time:
        data["Time_s"] = frames / fps
    data |= {"X1": 0, "Y1": 0, "X2": 10, "Y2": 10, "Distance_m": 3.0 + frames / 100,
             "Raw_Distance_m": 3.0 + frames / 100, "Truncated": np.isin(frames, list(truncated))}
    return ObjectTable(track_id, class_name, pd.DataFrame(data))


def pairs_table(records, fps=30.0):
    frame_times = {frame_id: frame_id / fps for frame_id, _ in records}
    return pairs_frame(records, {0: "person"}, frame_times)


def pair(id_a, id_b, distance, unreliable=False):
    return PairDistance(id_a, 0, id_b, 0, distance, distance, unreliable)


def minor_ticks(axes):
    return getattr(axes.xaxis.get_minor_locator(), "locs", [])


def png_names(paths, output_dir):
    return sorted(str(path.relative_to(output_dir)) for path in paths)


@pytest.mark.parametrize("fps, step", [(10, 10), (25, 10), (30, 10), (30.5, 20), (60, 20)])
def test_frame_tick_step(fps, step):
    assert frame_tick_step(fps) == step


def test_estimate_fps():
    tables = TrackingTables([object_table(1, range(0, 90), fps=25.0)])
    assert estimate_fps(tables) == pytest.approx(25.0)


def test_estimate_fps_without_time_column():
    tables = TrackingTables([object_table(1, range(0, 90), with_time=False)])
    assert estimate_fps(tables) is None


def test_frame_ticks_follow_fps():
    axis = TimeAxis(PlotSettings(fps=30.0))
    figure = plotting.Figure()
    axes = figure.add_subplot()
    axis.apply(axes, 5, 61)
    assert list(minor_ticks(axes)) == pytest.approx([10 / 30, 20 / 30, 30 / 30, 40 / 30, 50 / 30, 60 / 30])

    axis = TimeAxis(PlotSettings(fps=60.0))
    axes = plotting.Figure().add_subplot()
    axis.apply(axes, 0, 100)
    assert list(minor_ticks(axes)) == pytest.approx([0, 20 / 60, 40 / 60, 60 / 60, 80 / 60, 100 / 60])


def test_frame_ticks_are_labeled():
    axes = plotting.Figure().add_subplot()
    TimeAxis(PlotSettings(fps=30.0)).apply(axes, 0, 300)
    assert axes.get_xlabel() == "Час, с (насічки - кожен 10-й кадр)"


@pytest.mark.parametrize("seconds, has_ticks", [(59, True), (60, True), (61, False), (600, False)])
def test_no_frame_ticks_for_videos_longer_than_a_minute(seconds, has_ticks):
    frame_times = {frame_id: frame_id / 30 for frame_id in range(seconds * 30 + 1)}
    axes = plotting.Figure().add_subplot()
    axes.set_xlabel("Час, с")
    TimeAxis(PlotSettings(fps=30.0, frame_times=frame_times)).apply(axes, 0, 300)
    assert bool(len(minor_ticks(axes))) == has_ticks
    assert ("насічки" in axes.get_xlabel()) == has_ticks


def test_video_duration_decides_even_for_short_tracks():
    frame_times = {frame_id: frame_id / 30 for frame_id in range(0, 90 * 30)}
    axes = plotting.Figure().add_subplot()
    TimeAxis(PlotSettings(fps=30.0, frame_times=frame_times)).apply(axes, 100, 160)
    assert len(minor_ticks(axes)) == 0


def test_duration_from_plotted_range_without_frame_times():
    axes = plotting.Figure().add_subplot()
    TimeAxis(PlotSettings(fps=30.0)).apply(axes, 0, 61 * 30)
    assert len(minor_ticks(axes)) == 0


def test_frame_ticks_use_real_frame_times():
    axis = TimeAxis(PlotSettings(fps=10.0, frame_times={0: 0.0, 10: 1.5, 20: 2.0}))
    assert list(axis.to_axis([0, 5, 10, 20, 30])) == pytest.approx([0.0, 0.75, 1.5, 2.0, 3.0])


def test_axis_without_fps_uses_frames():
    axis = TimeAxis(PlotSettings())
    assert axis.label == "Кадр"
    assert list(axis.to_axis([0, 15])) == [0, 15]


def test_plots_for_objects_and_pairs(tmp_path):
    tables = TrackingTables(
        [object_table(1, range(0, 60)), object_table(2, range(0, 40), truncated=range(10, 20)),
         object_table(3, range(0, 10))],
        pairs_table([(frame_id, pair(1, 2, 1.5)) for frame_id in range(0, 40)]
                    + [(frame_id, pair(1, 3, 2.0)) for frame_id in range(0, 10)]),
    )
    paths = plot_tracking_tables(tables, tmp_path, PlotSettings(fps=30.0, max_pair_distance=2.5))
    assert png_names(paths, tmp_path) == [
        "objects/1_person.png", "objects/2_person.png", "objects_distance.png",
        "pairs/1_person__2_person.png", "pairs_distance.png",
    ]
    assert all(path.stat().st_size > 0 for path in paths)


def test_overview_shows_longest_series_up_to_limit(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(plotting.Figure, "savefig", lambda figure, path: saved.append((figure, path)))
    tables = TrackingTables([object_table(track_id, range(0, 30 + track_id)) for track_id in range(1, 13)]
                            + [object_table(50, range(0, 20))])
    plot_tracking_tables(tables, tmp_path, PlotSettings(fps=30.0))
    overview = next(figure for figure, path in saved if path.name == "objects_distance.png")
    labels = [line.get_label() for line in overview.axes[0].get_lines()]
    assert len(labels) == plotting.MAX_OVERVIEW_SERIES
    assert labels[:3] == ["12 person", "11 person", "10 person"]
    assert "50 person" not in labels


def test_objects_without_distance_are_skipped(tmp_path):
    table = ObjectTable(1, "kite", pd.DataFrame({"Frame_ID": range(60), "X1": 0, "Y1": 0, "X2": 1, "Y2": 1}))
    assert plot_tracking_tables(TrackingTables([table]), tmp_path, PlotSettings(fps=30.0)) == []


def test_tables_round_trip_through_excel(tmp_path):
    tables = TrackingTables(
        [object_table(1, range(0, 40), truncated=[5]), object_table(7, range(10, 50), class_name="car")],
        pairs_table([(frame_id, pair(1, 7, 2.0, frame_id == 12)) for frame_id in range(10, 40)]),
    )
    path = tmp_path / "table.xlsx"
    write_tables_to_excel(path, tables)
    loaded = read_tables_from_excel(path)
    assert [(table.track_id, table.class_name) for table in loaded.objects] == [(1, "person"), (7, "car")]
    assert list(loaded.objects[0].frames.columns) == list(tables.objects[0].frames.columns)
    assert loaded.objects[0].frames["Distance_m"].tolist() == pytest.approx(tables.objects[0].frames["Distance_m"])
    assert len(loaded.pairs) == 30
    assert loaded.pairs["Unreliable"].tolist() == [frame_id == 12 for frame_id in range(10, 40)]


def test_split_pairs_sheets_are_joined(tmp_path, monkeypatch):
    from yolo_tracking_lib.output import table_writing

    monkeypatch.setattr(table_writing, "EXCEL_MAX_DATA_ROWS", 4)
    tables = TrackingTables([], pairs_table([(frame_id, pair(1, 2, 1.0)) for frame_id in range(10)]))
    path = tmp_path / "table.xlsx"
    write_tables_to_excel(path, tables)
    assert read_tables_from_excel(path).pairs["Frame_ID"].tolist() == list(range(10))


def test_plot_command(tmp_path, capsys):
    tables = TrackingTables([object_table(1, range(0, 60))])
    path = tmp_path / "result_table.xlsx"
    write_tables_to_excel(path, tables)

    main(["plot", str(path)])
    assert (tmp_path / "plots" / "objects_distance.png").is_file()

    main(["plot", str(path), "--output-dir", str(tmp_path / "custom")])
    assert (tmp_path / "custom" / "objects" / "1_person.png").is_file()
    assert "Збережено графіків: 2" in capsys.readouterr().out


def test_plot_command_without_distances(tmp_path, capsys):
    table = ObjectTable(1, "person", pd.DataFrame({"Frame_ID": range(60), "X1": 0, "Y1": 0, "X2": 1, "Y2": 1}))
    path = tmp_path / "result_table.xlsx"
    write_tables_to_excel(path, TrackingTables([table]))
    with pytest.raises(SystemExit):
        main(["plot", str(path)])
    assert "немає відстаней" in capsys.readouterr().err


def test_plot_command_missing_file(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["plot", str(tmp_path / "missing.xlsx")])
    assert "не знайдено" in capsys.readouterr().err
