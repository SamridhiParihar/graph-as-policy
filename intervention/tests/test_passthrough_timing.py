"""AUTO mode must add (almost) no time to a harness move."""
import time

from intervention.robot import LiberoRobotAdapter
from intervention.switch import SimpleSwitch
from intervention.tests.fakes import NoopEnv

N = 200_000
# A LIBERO sim step takes well over 1 ms; < 1 % of that = 10 us per call.
BUDGET_S = 10e-6


def _best_of(fn, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(N):
            fn(0)
        best = min(best, time.perf_counter() - t0)
    return best / N


def test_gate_overhead_is_negligible():
    env = NoopEnv()
    sw = SimpleSwitch(hold_hz=0)
    robot = LiberoRobotAdapter(env, sw)
    direct = _best_of(env.step)
    gated = _best_of(robot.step)
    extra = gated - direct
    print(f"\ndirect {direct*1e6:.3f} us/call | gated {gated*1e6:.3f} us/call | extra {extra*1e6:.3f} us/call")
    sw.close()
    assert extra < BUDGET_S
