"""FolderWriter: one takeover = one folder. Plain files, no extra tools needed to read them.

    <root>/01/episode.json          what happened, and why
              steps.npz             one row per robot step: ``numpy.load(...)["joints"]`` etc.
              during_<camera>.mp4   what the cameras saw while the human had the robot
              before.mp4, after.mp4 main camera only, if the robot saves pictures by itself
              workflow.json         the harness's graph, if there is one
              ai/questions.json     what an AI was asked, saw and answered

Column `picture` in steps.npz = the frame number in the video of that row's `phase`, -1 = none yet.
LIBERO's own cameras are one step (0.05 s) late, so a frame of `during` can show the step before.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from intervention.recorder.base import AFTER, BEFORE, Episode, EpisodeWriter

FORMAT = 1
DURING_FPS = 10                       # playing speed only: the real times are in steps.npz
AROUND_FPS = 5
PICTURE_FILE = "picture_file"         # a step's key: a picture file that the robot made by itself


class FolderWriter(EpisodeWriter):
    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)
        self._folders: dict[int, Path] = {}
        self._videos: dict[int, dict[str, Any]] = {}

    def open(self, episode: Episode) -> Path:
        self._root.mkdir(parents=True, exist_ok=True)
        number = episode.number
        while True:                                    # never write into the folder of an older run
            folder = self._root / f"{number:02d}"
            try:
                folder.mkdir()
                break
            except FileExistsError:
                number += 1
        self._folders[episode.number] = folder
        self._videos[episode.number] = {}
        return folder

    def add_picture(self, episode: Episode, images: dict[str, Any]) -> None:
        videos = self._videos[episode.number]
        for camera, image in images.items():
            if camera not in videos:
                videos[camera] = _video(self._folders[episode.number] / f"during_{camera}.mp4", DURING_FPS)
            videos[camera].append_data(np.ascontiguousarray(image))

    def save(self, episode: Episode, final: bool) -> None:
        folder = self._folders[episode.number]
        steps = episode.steps
        try:
            if final:
                self._save_pictures(episode, folder, steps)
        finally:                                       # the numbers matter most
            self._save_numbers(episode, folder, steps, final)

    def _save_pictures(self, episode: Episode, folder: Path, steps: list[dict[str, Any]]) -> None:
        for video in self._videos.pop(episode.number, {}).values():
            video.close()
        for phase in (BEFORE, AFTER):
            _save_robot_pictures(folder / f"{phase}.mp4", [s for s in steps if s["phase"] == phase])
        if episode.questions:
            save_questions(episode.questions, folder / "ai")

    def _save_numbers(self, episode: Episode, folder: Path, steps: list[dict[str, Any]], final: bool) -> None:
        for step in steps:
            step.pop(PICTURE_FILE, None)
        info = {"format": FORMAT, "complete": final, **episode.info}
        graph = info.get("run", {}).get("graph")
        if graph and (Path(graph) / "workflow.json").is_file():
            (folder / "workflow.json").write_bytes((Path(graph) / "workflow.json").read_bytes())
        with _replacing(folder / "steps.npz") as f:
            np.savez_compressed(f, **columns(steps))
        with _replacing(folder / "episode.json") as f:
            f.write(json.dumps(_plain(info), indent=2, allow_nan=False).encode())


def save_questions(log: list[dict[str, Any]], folder: Path) -> None:
    """What the AI was asked, with the pictures it saw, and what it answered."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, entry in enumerate(list(log), 1):
        names = [f"{i}_picture{k}.png" for k in range(1, len(entry["pictures"]) + 1)]
        for name, picture in zip(names, entry["pictures"]):
            Image.fromarray(picture).save(folder / name)
        entries.append({**entry, "pictures": names})
    (folder / "questions.json").write_text(json.dumps(entries, indent=2))


def columns(steps: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Rows -> one array per name. A value that a row does not have becomes NaN, or "" for text."""
    names = dict.fromkeys(name for step in steps for name in step)
    return {name: _column([step.get(name) for step in steps]) for name in names}


def _column(values: list[Any]) -> np.ndarray:
    known = [v for v in values if v is not None]
    if any(isinstance(v, str) for v in known):
        return np.array(["" if v is None else v for v in values])
    if len(known) == len(values) and len({np.shape(v) for v in known}) == 1:
        return np.array(values)
    # not every row has it, or not with the same length (robots can be driven in several ways)
    width = max((np.size(v) for v in known), default=0)
    out = np.full((len(values), width), math.nan)
    for row, v in zip(out, values):
        if v is not None:
            row[:np.size(v)] = np.ravel(v)
    return out[:, 0] if all(np.ndim(v) == 0 for v in known) and width else out


def _save_robot_pictures(path: Path, steps: list[dict[str, Any]]) -> None:
    """Make a video of the files, and write each step's frame number into it."""
    import imageio.v3 as iio

    video, number = None, -1
    try:
        for step in steps:
            file = step.get(PICTURE_FILE)
            if file and os.path.isfile(file):
                picture = iio.imread(file)
                video = video or _video(path, AROUND_FPS)
                video.append_data(np.asarray(picture))
                number += 1
            step["picture"] = number
    finally:
        if video is not None:
            video.close()


def _video(path: Path, fps: int) -> Any:
    import imageio.v2 as iio

    # 2 threads: this machine is also running the robot
    return iio.get_writer(path, fps=fps, codec="libx264", macro_block_size=2,
                          ffmpeg_params=["-preset", "veryfast", "-threads", "2"])


class _replacing:
    """Write to a new file, then swap it in: a reader or a crash never finds half a file."""

    def __init__(self, path: Path) -> None:
        self._path, self._new = path, path.with_name(path.name + ".new")

    def __enter__(self) -> Any:
        self._file = open(self._new, "wb")
        return self._file

    def __exit__(self, error: Any, *_: Any) -> None:
        self._file.close()
        if error is None:
            os.replace(self._new, self._path)


def _plain(value: Any) -> Any:
    """Only what JSON knows. NaN is not JSON."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, Iterable):
        return [_plain(v) for v in value]
    return repr(value)
