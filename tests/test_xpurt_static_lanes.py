"""S8 priority lanes in pipeline/xpurt_static_program.build (k3-ctrl-jitter, 2026-11-27)."""
from types import SimpleNamespace as E

import pytest

from modelblaster.pipeline import xpurt_static_program as sp


def _e(i, net, inst, hart, start, deps=(), harts=None, kind="a100"):
    return E(entry_id=i, network=net, instance=inst, job_name=f"{net}{inst}", hart=hart,
             harts=list(harts or [hart]), core_kind=kind, impl=kind, deps_entry_ids=list(deps),
             time_dep_entry_id=-1, start_time_ms=start, duration_ms=0.5)


def _table():
    # hart 8: perception p0 (0..0.5), p1 (0.5..1.0); control c0 root at 0.6 then c1 on hart 9
    return [_e(0, "perc", 0, 8, 0.0), _e(1, "perc", 0, 8, 0.5, deps=[0]),
            _e(2, "ctrl", 0, 8, 0.6), _e(3, "ctrl", 0, 9, 1.1, deps=[2])]


def test_without_lanes_control_shares_the_hart_list():
    prog = sp.build(_table())
    w8 = [w for w in prog["workers"] if w["hart"] == 8]
    assert len(w8) == 1 and [i["entry"] for i in w8[0]["items"]] == [0, 1, 2]
    assert all(w["lane"] == 0 for w in prog["workers"])


def test_lane_gets_its_own_worker_per_hart():
    prog = sp.build(_table(), lanes={"ctrl": 2})
    by = {(w["hart"], w["lane"]): [i["entry"] for i in w["items"]] for w in prog["workers"]}
    assert by == {(8, 0): [0, 1], (8, 2): [2], (9, 2): [3]}
    assert prog["stats"]["lane_workers"] == 2
    lane9 = [w for w in prog["workers"] if (w["hart"], w["lane"]) == (9, 2)][0]
    assert lane9["items"][0]["wait"] and lane9["items"][0]["wait"][0]["pos"] == 0   # waits on the hart-8 lane


def test_lane_refuses_composite_entries_and_bad_boost():
    t = _table(); t[2] = _e(2, "ctrl", 0, 8, 0.6, harts=[8, 9])
    with pytest.raises(ValueError):
        sp.build(t, lanes={"ctrl": 1})
    with pytest.raises(ValueError):
        sp.build(_table(), lanes={"ctrl": 0})


def test_uniform_lane_placement_copies_the_fastest_instance():
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class X:
        entry_id: int; network: str; instance: int; dispatch_id: int; core_kind: str; impl: str
        hart: int; harts: tuple; core_name: str; start_time_ms: float; duration_ms: float

    t = [X(0, "ctrl", 0, 0, "x100", "x100", 0, (0,), "p0", 0.0, 0.01),
         X(1, "ctrl", 0, 1, "a100", "a100", 12, (12,), "e4", 0.27, 0.01),    # instance 0: last op far away
         X(2, "ctrl", 1, 0, "x100", "x100", 0, (0,), "p0", 10.0, 0.01),
         X(3, "ctrl", 1, 1, "x100", "x100", 0, (0,), "p0", 10.01, 0.01),
         X(4, "perc", 0, 0, "a100", "a100", 12, (12,), "e4", 0.0, 1.0)]
    out, rep = sp.uniform_lane_placement(t, ["ctrl"])
    assert rep["ctrl"]["reference_instance"] == 1 and rep["ctrl"]["moved_dispatches"] == 1
    assert (out[1].core_kind, out[1].hart, out[1].start_time_ms) == ("x100", 0, 0.27)
    assert out[4] == t[4]


def test_single_hart_lane_placement_moves_everything_to_the_majority_hart():
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class X:
        entry_id: int; network: str; instance: int; dispatch_id: int; core_kind: str; impl: str
        hart: int; harts: tuple; core_name: str; start_time_ms: float; duration_ms: float

    t = [X(0, "ctrl", 0, 0, "a100", "a100", 8, (8,), "e0", 0.0, 0.01),
         X(1, "ctrl", 0, 1, "x100", "x100", 0, (0,), "p0", 0.01, 0.01),
         X(2, "ctrl", 0, 2, "x100", "x100", 0, (0,), "p0", 0.02, 0.01),
         X(3, "perc", 0, 0, "a100", "a100", 8, (8,), "e0", 0.0, 1.0)]
    out, rep = sp.single_hart_lane_placement(t, ["ctrl"])
    assert rep["ctrl"] == dict(kind="x100", hart=0, impl="x100", moved_dispatches=1, of=3)
    assert (out[0].core_kind, out[0].impl, out[0].hart, out[0].harts) == ("x100", "x100", 0, (0,))
    assert out[3] == t[3]
