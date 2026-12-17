import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .table_writing import ObjectTable, TrackingTables

SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
RAW_COLOR = "#84b9f3"
UNRELIABLE_COLOR = "#9c9c9c"
TEXT_COLOR = "#191919"
SECONDARY_TEXT_COLOR = "#666666"
GRID_COLOR = "#e6e6e6"
MAX_OVERVIEW_SERIES = len(SERIES_COLORS)
MIN_DETAIL_SECONDS = 1.0
MAX_FRAME_TICKS_DURATION = 60.0
DEFAULT_FPS = 30.0
FIGURE_SIZE = (12, 5)
DPI = 150


@dataclass
class PlotSettings:
    fps: float | None = None
    frame_times: dict = field(default_factory=dict)
    max_pair_distance: float | None = None


@dataclass
class Series:
    title: str
    frame: pd.DataFrame
    reliable_count: int
    min_distance: float


def frame_tick_step(fps: float) -> int:
    return 10 if fps <= 30 else 20


def estimate_fps(tables: TrackingTables) -> float | None:
    parts = [table.frames[["Frame_ID", "Time_s"]] for table in tables.objects if "Time_s" in table.frames]
    if tables.pairs is not None and "Time_s" in tables.pairs:
        parts.append(tables.pairs[["Frame_ID", "Time_s"]])
    if not parts:
        return None
    times = pd.concat(parts).dropna().astype(float).drop_duplicates("Frame_ID")
    if len(times) < 2 or times["Time_s"].max() <= times["Time_s"].min():
        return None
    slope = np.polyfit(times["Time_s"], times["Frame_ID"], 1)[0]
    return float(slope) if slope > 0 else None


def collect_frame_times(tables: TrackingTables) -> dict:
    frame_times = {}
    frames = [table.frames for table in tables.objects]
    if tables.pairs is not None:
        frames.append(tables.pairs)
    for frame in frames:
        if "Time_s" in frame:
            for frame_id, time in frame[["Frame_ID", "Time_s"]].dropna().itertuples(index=False):
                frame_times[int(frame_id)] = float(time)
    return frame_times


def _unreliable(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame[column].map(lambda value: value is True or value == 1 or str(value).lower() == "true")


def _prepare(frame: pd.DataFrame, unreliable_column: str) -> pd.DataFrame:
    frame = frame.loc[frame["Distance_m"].notna(), :].copy()
    frame["Frame_ID"] = frame["Frame_ID"].astype(int)
    frame["Distance_m"] = frame["Distance_m"].astype(float)
    frame["Raw_Distance_m"] = frame["Raw_Distance_m"].astype(float)
    frame["Unreliable"] = _unreliable(frame, unreliable_column)
    return frame.sort_values("Frame_ID").reset_index(drop=True)


def _series(title: str, frame: pd.DataFrame) -> Series | None:
    if frame.empty:
        return None
    reliable = frame.loc[~frame["Unreliable"], "Distance_m"]
    return Series(title, frame, len(reliable), float(reliable.min()) if len(reliable) else float("inf"))


def object_series(table: ObjectTable) -> Series | None:
    if "Distance_m" not in table.frames:
        return None
    return _series(f"{table.track_id} {table.class_name}", _prepare(table.frames, "Truncated"))


def pair_series(pairs: pd.DataFrame | None) -> list[Series]:
    if pairs is None or pairs.empty:
        return []
    result = []
    for (id_a, class_a, id_b, class_b), group in pairs.groupby(["ID_A", "Class_A", "ID_B", "Class_B"], sort=True):
        series = _series(f"{id_a} {class_a} - {id_b} {class_b}", _prepare(group, "Unreliable"))
        if series is not None:
            result.append(series)
    return result


class TimeAxis:
    def __init__(self, settings: PlotSettings):
        self.fps = settings.fps
        self.frame_times = settings.frame_times
        self.in_seconds = self.fps is not None and self.fps > 0
        if self.in_seconds and self.frame_times:
            known = sorted(self.frame_times.items())
            self._known_frames = np.array([frame_id for frame_id, _ in known], dtype=float)
            self._known_times = np.array([time for _, time in known], dtype=float)
        else:
            self._known_frames = None
        times = list(self.frame_times.values())
        self.duration = max(times) - min(times) if len(times) >= 2 else None

    @property
    def label(self) -> str:
        return "Час, с" if self.in_seconds else "Кадр"

    @property
    def min_detail_frames(self) -> float:
        return MIN_DETAIL_SECONDS * (self.fps if self.in_seconds else DEFAULT_FPS)

    def to_axis(self, frame_ids) -> np.ndarray:
        frame_ids = np.asarray(frame_ids, dtype=float)
        if not self.in_seconds:
            return frame_ids
        if self._known_frames is None or len(self._known_frames) < 2:
            return frame_ids / self.fps
        times = np.interp(frame_ids, self._known_frames, self._known_times)
        before = frame_ids < self._known_frames[0]
        after = frame_ids > self._known_frames[-1]
        times[before] = self._known_times[0] - (self._known_frames[0] - frame_ids[before]) / self.fps
        times[after] = self._known_times[-1] + (frame_ids[after] - self._known_frames[-1]) / self.fps
        return times

    def apply(self, axes, first_frame: int, last_frame: int):
        if not self.in_seconds:
            return
        duration = self.duration
        if duration is None:
            first_time, last_time = self.to_axis([first_frame, last_frame])
            duration = last_time - first_time
        if duration > MAX_FRAME_TICKS_DURATION:
            return
        step = frame_tick_step(self.fps)
        ticks = np.arange(-(-first_frame // step) * step, last_frame + 1, step)
        axes.set_xticks(self.to_axis(ticks), minor=True)
        axes.tick_params(axis="x", which="minor", length=3, width=0.6, color=SECONDARY_TEXT_COLOR)
        axes.set_xlabel(f"{self.label} (насічки - кожен {step}-й кадр)", color=SECONDARY_TEXT_COLOR)


def _with_gaps(frame: pd.DataFrame, column: str, mask: pd.Series | None = None) -> tuple[np.ndarray, np.ndarray]:
    frame_ids = frame["Frame_ID"].to_numpy()
    values = frame[column].to_numpy(dtype=float).copy()
    if mask is not None:
        values[~mask.to_numpy()] = np.nan
    breaks = np.nonzero(np.diff(frame_ids) > 1)[0] + 1
    frame_ids = np.insert(frame_ids.astype(float), breaks, np.nan)
    values = np.insert(values, breaks, np.nan)
    return frame_ids, values


def _new_figure(title: str, time_axis: TimeAxis):
    figure = Figure(figsize=FIGURE_SIZE, dpi=DPI, layout="constrained")
    axes = figure.add_subplot()
    axes.set_title(title, color=TEXT_COLOR, loc="left")
    axes.set_xlabel(time_axis.label, color=SECONDARY_TEXT_COLOR)
    axes.set_ylabel("Відстань, м", color=SECONDARY_TEXT_COLOR)
    axes.grid(True, which="major", color=GRID_COLOR, linewidth=0.75)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(GRID_COLOR)
    axes.tick_params(colors=SECONDARY_TEXT_COLOR, which="both")
    return figure, axes


def _finish(figure, axes, time_axis: TimeAxis, frames: list[pd.DataFrame], threshold: float | None, path: Path):
    all_frames = pd.concat([frame["Frame_ID"] for frame in frames])
    time_axis.apply(axes, int(all_frames.min()), int(all_frames.max()))
    if threshold is not None:
        axes.axhline(threshold, color=SECONDARY_TEXT_COLOR, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1.5)
        axes.annotate(f"поріг {threshold:g} м", xy=(1, threshold), xycoords=("axes fraction", "data"),
                      xytext=(-4, 4), textcoords="offset points", ha="right", va="bottom",
                      color=SECONDARY_TEXT_COLOR, fontsize=9)
    top = max(frame[column].max() for frame in frames for column in ("Distance_m", "Raw_Distance_m"))
    if threshold is not None:
        top = max(top, threshold)
    axes.set_ylim(0, top * 1.08)
    handles, labels = axes.get_legend_handles_labels()
    if len(handles) > 1:
        axes.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, labelcolor=TEXT_COLOR)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    return path


def plot_overview(series: list[Series], title: str, time_axis: TimeAxis, path: Path,
                  threshold: float | None = None) -> Path | None:
    shown = [item for item in series
             if item.reliable_count > 0 and len(item.frame) >= time_axis.min_detail_frames][:MAX_OVERVIEW_SERIES]
    if not shown:
        return None
    figure, axes = _new_figure(title, time_axis)
    for color, item in zip(SERIES_COLORS, shown):
        frame_ids, values = _with_gaps(item.frame, "Distance_m", ~item.frame["Unreliable"])
        axes.plot(time_axis.to_axis(frame_ids), values, color=color, linewidth=1.5,
                  solid_joinstyle="round", solid_capstyle="round", label=item.title)
    return _finish(figure, axes, time_axis, [item.frame for item in shown], threshold, path)


def plot_detail(item: Series, title: str, time_axis: TimeAxis, path: Path, threshold: float | None = None) -> Path:
    figure, axes = _new_figure(title, time_axis)
    frame = item.frame
    reliable = frame.loc[~frame["Unreliable"]]
    unreliable = frame.loc[frame["Unreliable"]]
    if not reliable.empty:
        axes.scatter(time_axis.to_axis(reliable["Frame_ID"]), reliable["Raw_Distance_m"], s=9, color=RAW_COLOR,
                     linewidths=0, label="без згладжування", zorder=2)
        frame_ids, values = _with_gaps(frame, "Distance_m", ~frame["Unreliable"])
        axes.plot(time_axis.to_axis(frame_ids), values, color=SERIES_COLORS[0], linewidth=1.5,
                  solid_joinstyle="round", solid_capstyle="round", label="згладжена", zorder=3)
    if not unreliable.empty:
        axes.scatter(time_axis.to_axis(unreliable["Frame_ID"]), unreliable["Raw_Distance_m"], s=14, marker="x",
                     color=UNRELIABLE_COLOR, linewidths=1, label="ненадійна (рамку обрізано)", zorder=2)
    return _finish(figure, axes, time_axis, [frame], threshold, path)


def _file_name(title: str) -> str:
    return re.sub(r"[^\w\-]+", "_", title.replace(" - ", "__")).strip("_") + ".png"


def plot_tracking_tables(tables: TrackingTables, output_dir: str | Path, settings: PlotSettings | None = None) -> list[Path]:
    settings = settings or PlotSettings()
    if settings.fps is None:
        settings = PlotSettings(estimate_fps(tables), settings.frame_times or collect_frame_times(tables),
                                settings.max_pair_distance)
    elif not settings.frame_times:
        settings = PlotSettings(settings.fps, collect_frame_times(tables), settings.max_pair_distance)
    time_axis = TimeAxis(settings)
    output_dir = Path(output_dir)
    paths = []

    objects = [item for item in (object_series(table) for table in tables.objects) if item is not None]
    objects.sort(key=lambda item: -item.reliable_count)
    overview = plot_overview(objects, "Відстань до об'єктів", time_axis, output_dir / "objects_distance.png")
    if overview:
        paths.append(overview)
    for item in objects:
        if len(item.frame) >= time_axis.min_detail_frames:
            paths.append(plot_detail(item, f"Відстань до об'єкта {item.title}", time_axis,
                                     output_dir / "objects" / _file_name(item.title)))

    pairs = pair_series(tables.pairs)
    pairs.sort(key=lambda item: item.min_distance)
    overview = plot_overview(pairs, "Відстані між найближчими парами об'єктів", time_axis,
                             output_dir / "pairs_distance.png", settings.max_pair_distance)
    if overview:
        paths.append(overview)
    for item in pairs:
        if len(item.frame) >= time_axis.min_detail_frames:
            paths.append(plot_detail(item, f"Відстань між об'єктами {item.title}", time_axis,
                                     output_dir / "pairs" / _file_name(item.title), settings.max_pair_distance))
    return paths


def report_plots(paths: list[Path], output_dir: str | Path):
    if paths:
        print(f"Збережено графіків: {len(paths)} у {output_dir}")
    else:
        print(f"Графіки не побудовано: немає об'єктів з відстанню, видимих щонайменше {MIN_DETAIL_SECONDS:g} с")
