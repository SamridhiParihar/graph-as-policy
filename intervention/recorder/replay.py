"""Look at a saved takeover again.

    uv run --frozen python -m intervention.recorder.replay <run>/takeovers/01            # what happened
    uv run --frozen python -m intervention.recorder.replay <run>/takeovers/01 --redraw   # and new videos

``--redraw`` puts the simulator back into every saved moment and draws it, from any
camera: also the seconds before and after, where the robot itself saved few pictures.
It does not move the robot again: contacts would not come out exactly the same.
Works for steps with ``sim_qpos`` (GaP's LIBERO), not for a real robot.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from intervention.recorder.base import AFTER, BEFORE, DURING

NAMES = {BEFORE: "before (GaP drives)", DURING: "human", AFTER: "after (GaP drives)"}


def load(folder: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """(episode.json, the columns of steps.npz)"""
    folder = Path(folder)
    with np.load(folder / "steps.npz") as f:
        steps = {name: f[name] for name in f.files}
    return json.loads((folder / "episode.json").read_text()), steps


def describe(info: dict[str, Any], steps: dict[str, np.ndarray]) -> str:
    run, harness = info["run"], info.get("harness", {})
    phases = Counter(steps["phase"].tolist())
    driven = int((~np.isnan(steps["human_move"]).all(axis=1)).sum()) if steps["human_move"].size else 0
    lines = [f"takeover {info['number']} of {run.get('task', '?')}, seed {run.get('seed', '?')}, graph {run.get('graph', '?')}"]
    if not info["complete"]:
        lines.append("  the run did not end normally: the time after the hand-back is missing")
    lines.append(f"  stopped at: {harness.get('stopped_at') or '?'} (by: {(info['stopped'] or {}).get('by', '?')})")
    lines.append(f"  steps: {phases[BEFORE]} before, {phases[DURING]} during ({driven} driven by hand), {phases[AFTER]} after")
    if went := info["went_on"]:
        lines.append(f"  went on with: {went['choice']['label']} (chosen by: {went['who']}, out of {len(went['choices'])})")
        if went["choice"]["warning"]:
            lines.append(f"    in spite of the warning: {went['choice']['warning']}")
        if s := went.get("suggestion"):
            lines.append(f"    AI: {s['label'] or 'no suggestion'} ({s['reason']})" if not s["thinking"]
                         else "    AI: had not answered yet")
    if after := [e["node_id"] for e in info["events"] if e["type"] == "NODE_STARTED"
                 and info["handed_back"] and e["t"] >= info["handed_back"]]:
        lines.append(f"  then: {', '.join(after)}")
    result = info["result"]
    lines.append(f"  run: reward {result.get('reward', '?')}, graph {result.get('exit_status', '?')}"
                 + ("; the human drove again later" if info["human_drove_again_later"] else ""))
    lines += [f"  check failed: {c['name']}" for c in result.get("checkpoints", []) if not c["passed"]]
    return "\n".join(lines)


def redraw_all(env: Any, steps: dict[str, np.ndarray], folder: Path, cameras: list[str], every: int = 1) -> list[Path]:
    """One video per camera, with the phase and the human's move written into it."""
    import cv2

    from intervention.recorder.folder import _video
    from intervention.robot.libero import redraw

    paths = []
    for camera in cameras:
        path = folder / f"redrawn_{camera}.mp4"
        video = _video(path, max(1, round(20 / every)))
        try:
            for i in range(0, len(steps["t"]), every):
                image = np.ascontiguousarray(redraw(env, steps["sim_qpos"][i], steps["sim_qvel"][i], camera))
                text = f"{NAMES[str(steps['phase'][i])]}  {steps['t'][i] - steps['t'][0]:.1f} s"
                if steps["human_move"].size and not np.isnan(steps["human_move"][i]).all():
                    right, away, up, turn, _ = steps["human_move"][i]
                    text += f"  right {right:+.1f} away {away:+.1f} up {up:+.1f} turn {turn:+.1f}"
                for color, thick in (((0, 0, 0), 4), ((255, 255, 255), 1)):
                    cv2.putText(image, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thick, cv2.LINE_AA)
                video.append_data(image)
        finally:
            video.close()
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Look at a saved takeover again.")
    ap.add_argument("folder", type=Path, help="<run>/takeovers/<number>")
    ap.add_argument("--redraw", action="store_true", help="draw every saved moment again, from each camera")
    ap.add_argument("--camera", nargs="+", help="only these cameras")
    ap.add_argument("--every", type=int, default=1, metavar="N", help="draw only every N-th step (faster)")
    args = ap.parse_args(argv)
    info, steps = load(args.folder)
    print(describe(info, steps), flush=True)
    if not args.redraw:
        return
    if "sim_qpos" not in steps:
        ap.error("this takeover has no simulator states: it cannot be drawn again")
    import gap.connector

    connector = gap.connector.sim("libero", task=info["run"]["task"], seed=info["run"]["seed"])
    try:
        connector.reset()
        cameras = args.camera or info["run"]["robot"]["cameras"]
        for path in redraw_all(connector.env, steps, args.folder, cameras, max(1, args.every)):
            print(f"drawn: {path}", flush=True)
    finally:
        connector.close()


if __name__ == "__main__":
    main()
