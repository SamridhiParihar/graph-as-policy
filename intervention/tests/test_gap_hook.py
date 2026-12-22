"""GaP's executor reports nodes, and a real (stub-tool) graph pauses/resumes."""
import json
import threading
import time

from gap_core.tools import ToolRegistry

from gap.runtime.execute import execute
from intervention.bus import InProcBus
from intervention.contracts.channels import NODE_FINISHED, NODE_STARTED, STATUS
from intervention.harness import GaPAdapter
from intervention.panel import ScriptedPanel
from intervention.robot import HoldProbe, LiberoRobotAdapter
from intervention.switch import SimpleSwitch
from intervention.tests.fakes import FakeEnv


class Conn:
    def __init__(self, **tools):
        self.tool_registry = ToolRegistry()
        for name, fn in tools.items():
            self.tool_registry.register_callable(f"t.{name}", fn, summary=name)


def _graph(tmp_path, *tools):
    nodes = {f"n_{t}": {"type": "tool", "tool": f"t.{t}", "inputs": {}} for t in tools}
    names = [*nodes, "done"]
    nodes["done"] = {"type": "end", "status": "success"}
    wf = {"version": 3, "meta": {}, "nodes": nodes,
          "edges": [list(e) for e in zip(["START", *names], names)]}
    (tmp_path / "workflow.json").write_text(json.dumps(wf))
    return tmp_path


class Log:
    def __init__(self):
        self.events = []

    def node_started(self, node_id):
        self.events.append(("start", node_id))

    def node_finished(self, node_id, success, error):
        self.events.append(("end", node_id, success, error))


def test_nodes_are_reported(tmp_path):
    log = Log()
    r = execute(_graph(tmp_path, "a", "b"), Conn(a=lambda: {}, b=lambda: {}), intervention=log)
    assert r.success, r.error
    assert log.events == [("start", "n_a"), ("end", "n_a", True, None),
                          ("start", "n_b"), ("end", "n_b", True, None)]


def test_failure_is_reported_with_reason(tmp_path):
    def boom():
        raise ValueError("no bowl found")

    log = Log()
    r = execute(_graph(tmp_path, "boom"), Conn(boom=boom), intervention=log)
    assert not r.success
    kind, node, ok, why = log.events[-1]
    assert (kind, node, ok) == ("end", "n_boom", False) and "no bowl found" in why


def test_broken_adapter_does_not_break_the_run(tmp_path):
    r = execute(_graph(tmp_path, "a"), Conn(a=lambda: {}), intervention=object())
    assert r.success, r.error


def test_graph_pauses_holds_and_resumes(tmp_path):
    env = FakeEnv()
    bus = InProcBus()
    sw = SimpleSwitch(bus, hold_hz=200)
    robot = LiberoRobotAdapter(env, sw)
    probe = HoldProbe(robot)
    sw.attach_robot(probe)
    seen = []
    bus.subscribe(STATUS, lambda m: seen.append(m.type))
    panel = ScriptedPanel(bus, sw, node="n_move", hold_s=0.3)

    def move():
        time.sleep(0.1)                 # "planning": the pause lands before the move
        robot.step([0])
        return {}

    t0 = time.time()
    r = execute(_graph(tmp_path, "move"), Conn(move=move), intervention=GaPAdapter(bus))
    took = time.time() - t0
    panel.close()
    sw.close()
    bus.close()
    assert r.success, r.error
    assert took >= 0.35
    assert len(probe.pauses) == 1 and probe.pauses[0]["ticks"] >= 5
    assert env.calls[-1] == "step"                                      # move ran after the hold
    assert env.threads["sim_step"] == threading.get_ident()           # hold ran in GaP's thread
    assert env._sim_step_count == 1                                     # pause used no budget
    assert NODE_STARTED in seen and NODE_FINISHED in seen
