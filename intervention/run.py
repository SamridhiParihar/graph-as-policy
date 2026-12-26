"""Run a GaP graph on chosen sim layouts, with optional pause / human takeover.

    uv run --frozen python -m intervention.run <graph> <suite/task> <out_prefix> --seed 1 2

Seed N -> layout (N-1) % 50. Each seed writes <out_prefix>_seed<N>/ (trace,
run_video.mp4, pauses.json) and one line in <out_prefix>_summary.txt.
Keys while running: p = pause, t = take over, h = hand back, r = resume.
``--view web`` shows the robot's cameras on a small web page. ``--teleop web``
does that too, and lets you drive the arm there. ``--bus zmq`` lets a gamepad on
another machine join, see ``intervention/remote.py``. ``--no-takeover`` runs plain GaP.

After you drove and handed back, ``--resume`` says where GaP goes on:
ask = you choose from a list (default), next = with the move after the one you
stopped (so finish that move yourself), restart = the same step from its beginning.
With next and restart you are asked too if that looks wrong for what the gripper holds.
vlm = a vision AI looks at the scene and suggests one of the choices, and you pick.
Add ``--resume-auto`` and it goes on by itself; you are asked only if it has no
answer, or if its choice looks wrong for what the gripper holds. The camera
pictures go to the AI service that GaP's ``vlm`` tool is set up for.

Each takeover is saved in <out_prefix>_seed<N>/takeovers/ (``--no-record``: not). Look at
one again with ``python -m intervention.recorder.replay <that folder>``.
"""
from __future__ import annotations

import argparse
import json
import signal
import threading
import time
from pathlib import Path
from typing import Any

from intervention.bus import DEFAULT_PORT, KINDS, make_bus
from intervention.contracts.modes import Mode
from intervention.harness import GaPAdapter
from intervention.panel import ScriptedPanel, TerminalPanel
from intervention.recorder import FolderWriter, Recorder, save_questions
from intervention.resume import DEFAULT_POLICY, POLICIES, AskVlm, ResumePolicy
from intervention.resume.vlm import TIMEOUT_S
from intervention.robot import HoldProbe, LiberoRobotAdapter
from intervention.switch import SimpleSwitch
from intervention.switch.simple import MOVE_FRESH_S
from intervention.teleop import WebTeleop
from intervention.view import WebView


def make_policy(args: argparse.Namespace) -> ResumePolicy:
    if args.resume == AskVlm.name:
        return AskVlm(automatic=args.resume_auto, timeout_s=args.vlm_timeout)
    return POLICIES[args.resume]()


class Takeover:
    """All intervention parts for one run, plugged into one connector."""

    def __init__(self, connector: Any, args: argparse.Namespace, seed: int, trace_dir: Path) -> None:
        self.bus = make_bus("zmq", host=True, port=args.bus_port) if args.bus == "zmq" else make_bus(args.bus)
        self.policy = make_policy(args)
        self.switch = SimpleSwitch(self.bus, move_fresh_s=args.max_move_age, resume=self.policy)
        robot = LiberoRobotAdapter(connector.env, self.switch)
        self.probe = HoldProbe(robot)
        self.switch.attach_robot(self.probe)
        connector.env = robot                       # the harness now moves through the gate
        self.harness = GaPAdapter(self.bus, self.switch)
        if isinstance(self.policy, AskVlm):
            self.policy.ask = self.harness.ask_vlm
            self.harness.uses_vlm = True
        self.recorder: Recorder | None = None
        if args.record:
            run = {"graph": str(Path(args.graph).resolve()), "task": args.task, "seed": seed,
                   "started": time.time(), "resume": self.policy.name, "resume_auto": args.resume_auto}
            self.recorder = Recorder(self.bus, robot, FolderWriter(trace_dir / "takeovers"), run=run,
                                     story=self.harness.story, questions=lambda: getattr(self.policy, "log", []))
        self.view: WebView | None = None
        addresses = []                              # may hold secret keys
        if args.bus == "zmq":
            addresses.append(f"bus: ports {self.bus.port} and {self.bus.port + 1}, key {self.bus.key}")
        if args.view == "web" or args.teleop == "web":
            teleop = WebTeleop(self.bus, self.switch.state) if args.teleop == "web" else None
            try:
                self.view = WebView(robot, self.bus, port=args.view_port, teleop=teleop)
                addresses.append(f"live view: {self.view.address}")
            except OSError as exc:
                print(f"no live view, port {args.view_port}: {exc}", flush=True)
        self.panels: list[Any] = []
        if args.pause_at_node:
            self.panels.append(ScriptedPanel(self.bus, self.switch, args.pause_at_node, args.pause_for))
        if args.panel == "terminal":
            try:
                panel = TerminalPanel(self.bus)
                self.panels.append(panel)
                while addresses:                    # also when the output goes to a log file
                    panel.tell(addresses.pop(0))
            except OSError as exc:
                print(f"no terminal for the panel ({exc}); running without keys", flush=True)

        for address in addresses:
            print(address, flush=True)

    def tell(self, text: str) -> None:
        """Show the human a line, also when the output goes to a log file."""
        print(text, flush=True)
        for panel in self.panels:
            if isinstance(panel, TerminalPanel):
                panel.tell(text)

    def interrupt(self, signum: int, frame: Any) -> None:
        # Ctrl+C while paused: free waiting harness threads first, or the exit
        # would wait for them. From a thread, as a signal handler must not take locks.
        threading.Thread(target=self.switch.set_mode, args=(Mode.AUTO, "Ctrl+C"), daemon=True).start()
        raise KeyboardInterrupt

    def close(self) -> None:
        if self.view is not None:
            self.view.close()
        for panel in self.panels:
            panel.close()
        self.switch.close()
        self.harness.close()
        if self.recorder is not None:
            self.recorder.close()
        self.bus.close()


def _outcome(result: Any, metric: Any) -> str:
    reward = f"{metric[1]:.1f}" if metric else "?"
    graph_ok = "graph OK" if result.success else f"graph FAIL ({result.exit_status}: {result.error})"
    return f"reward {reward} | {graph_ok}"


def _facts(result: Any, metric: Any) -> dict[str, Any]:
    """How the run ended, for the saved takeovers."""
    return {"reward": metric[1] if metric else None, "task_completed": metric[0] if metric else None,
            "graph_ok": result.success, "exit_status": result.exit_status,
            "error": str(result.error) if result.error else None, "duration_s": result.duration_s,
            "checkpoints": [c.to_dict() for c in result.checkpoint_results]}


def run_one(args: argparse.Namespace, seed: int) -> str:
    import gap.connector
    from gap.runtime.execute import execute

    trace_dir = Path(f"{args.out_prefix}_seed{seed}")
    connector = gap.connector.sim("libero", task=args.task, seed=seed, record_video=True)
    takeover: Takeover | None = None
    old_handler = signal.getsignal(signal.SIGINT)
    metric = None
    t0 = time.time()
    try:
        if not args.no_takeover:
            takeover = Takeover(connector, args, seed, trace_dir)
            signal.signal(signal.SIGINT, takeover.interrupt)
        connector.reset()                           # applies the seed, starts the video
        result = execute(args.graph, connector, trace_dir=trace_dir,
                         intervention=takeover.harness if takeover else None)
        try:
            metric = connector.check_success()
        except Exception as exc:  # noqa: BLE001
            print(f"check_success failed: {exc!r}", flush=True)
        if takeover is not None and takeover.recorder is not None:
            takeover.recorder.finish(_facts(result, metric))
        if takeover is not None:                    # the video can take longer than half a minute
            takeover.tell(f"finished: {_outcome(result, metric)}. Saving the video, please wait ...")
    finally:
        signal.signal(signal.SIGINT, old_handler)
        try:
            if takeover is not None:
                takeover.close()
            connector.save_video(str(trace_dir / "run_video.mp4"))
        finally:
            connector.close()

    line = (f"seed {seed}: {_outcome(result, metric)} | {result.duration_s:.0f} s "
            f"(wall {time.time() - t0:.0f} s) | {trace_dir}")
    if takeover is not None:
        pauses = takeover.probe.pauses
        trace_dir.mkdir(parents=True, exist_ok=True)
        (trace_dir / "pauses.json").write_text(json.dumps(pauses, indent=2))
        for p in pauses:
            drift = "?" if p["max_drift_rad"] is None else f"{p['max_drift_rad']:.5f}"
            what = "held after driving" if p["after_driving"] else "pause"
            line += f"\n  {what} at sim step {p['sim_step']}: {p['ticks']} hold ticks, max joint drift {drift} rad"
        if takeover.probe.drive_ticks:
            line += f"\n  driven by hand: {takeover.probe.drive_ticks} ticks"
        for c in takeover.switch.continued:
            line += f"\n  went on with: {c['label']} (chosen by: {c['who']})"
            if s := c.get("suggestion"):
                line += (f"\n    AI: {s['label'] or 'no suggestion'} ({s['reason']})" if not s["thinking"]
                         else "\n    AI: had not answered yet")
        if takeover.recorder is not None:
            line += "".join(f"\n  {text}" for text in takeover.recorder.summary())
        elif isinstance(takeover.policy, AskVlm) and takeover.policy.log:
            save_questions(takeover.policy.log, trace_dir / "vlm")
        ages = sorted(takeover.switch.move_ages)
        if ages or takeover.switch.dropped_moves:
            line += f"\n  moves: {len(ages)} taken, {takeover.switch.dropped_moves} dropped as too old"
        if ages:
            line += f", age {ages[len(ages) // 2] * 1000:.0f} ms median, {ages[-1] * 1000:.0f} ms oldest taken"
        if not pauses:
            line += "\n  no pause"
    return line


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run a GaP graph with optional pause / human takeover.")
    ap.add_argument("graph", help="graph folder (holds workflow.json)")
    ap.add_argument("task", help="suite/task_id, e.g. libero_90/35")
    ap.add_argument("out_prefix", help="output path prefix")
    ap.add_argument("--seed", type=int, nargs="+", default=[1], help="seed N -> layout (N-1) %% 50")
    ap.add_argument("--no-takeover", action="store_true", help="plain GaP run, nothing plugged in")
    ap.add_argument("--panel", choices=["terminal", "none"], default="terminal")
    ap.add_argument("--view", choices=["none", "web"], default="none",
                    help="show the robot's cameras live on a web page")
    ap.add_argument("--teleop", choices=["none", "web"], default="none",
                    help="web: drive the arm with the keyboard on the live-view page")
    ap.add_argument("--view-port", type=int, default=8009, metavar="PORT")
    ap.add_argument("--bus", choices=KINDS, default="inproc",
                    help="how the parts talk; zmq: parts in other programs can join")
    ap.add_argument("--bus-port", type=int, default=DEFAULT_PORT, metavar="PORT",
                    help="for --bus zmq: uses this port and the next one")
    ap.add_argument("--max-move-age", type=float, default=MOVE_FRESH_S, metavar="S",
                    help="an older Move does not drive the arm, and it stops this long after the connection is lost")
    ap.add_argument("--resume", choices=list(POLICIES), default=DEFAULT_POLICY,
                    help="where GaP goes on after you drove: ask you (default), next move, restart the step, "
                         "or let a vision AI suggest")
    ap.add_argument("--resume-auto", action="store_true",
                    help="with --resume vlm: the AI goes on by itself instead of only suggesting")
    ap.add_argument("--vlm-timeout", type=float, default=TIMEOUT_S, metavar="S",
                    help="with --resume vlm: seconds to wait for the AI's answer")
    ap.add_argument("--no-record", dest="record", action="store_false", help="do not save the takeovers")
    ap.add_argument("--pause-at-node", metavar="TEXT",
                    help="pause by itself when a node whose id contains TEXT starts")
    ap.add_argument("--pause-for", type=float, default=10.0, metavar="S",
                    help="seconds to hold with --pause-at-node")
    args = ap.parse_args(argv)
    if args.no_takeover and (args.view != "none" or args.teleop != "none"):
        ap.error("--view and --teleop do not work with --no-takeover")
    if args.resume_auto and args.resume != AskVlm.name:
        ap.error("--resume-auto needs --resume vlm")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = Path(f"{args.out_prefix}_summary.txt")
    summary.parent.mkdir(parents=True, exist_ok=True)
    for seed in args.seed:
        try:
            line = run_one(args, seed)
        except Exception as exc:  # noqa: BLE001 - keep going with the next seed
            line = f"seed {seed}: CRASHED {type(exc).__name__}: {exc}"
        print(line, flush=True)
        with summary.open("a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
