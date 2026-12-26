"""Small cross-study diagnostic for the historical free-base friction row lookup."""
import argparse
import inspect
from pathlib import Path

import mujoco as mj
import numpy as np

from common import ARMS, FAMILIES, LOADS, ROOT, TILES, bank, physics, save
from integrate import Bench


class Monitor:
    def __init__(self, robot, corrected):
        self.robot = robot
        self.original = robot.motor.update
        src = inspect.getsource(self.original)
        if src.count("self.joint_indexes") != 1 or "[self.joint_indexes]," not in src:
            raise RuntimeError("Unexpected BAM controller version")
        self.corrected = corrected
        self.errors = []
        robot.motor.update = self.update

    def update(self):
        ctrl, d, m = self.robot.motor, self.robot.d, self.robot.m
        joints, dofs = ctrl.joint_indexes, ctrl.dof_indexes
        assert ctrl.mujoco_data is d and np.array_equal(m.jnt_dofadr[joints], dofs)
        mask = d.efc_type == mj.mjtConstraint.mjCNSTR_FRICTION_DOF.value
        force = np.zeros(m.nv)
        if np.any(mask):
            mj.mj_mulJacTVec(m, d, force, np.where(mask, d.efc_force, 0.))
        rows = np.bincount(d.efc_id[mask], weights=d.efc_force[mask], minlength=m.nv)
        assert np.max(np.abs(rows[dofs] - force[dofs])) <= 1e-12
        self.errors.append(np.max(np.abs(rows[joints] - force[dofs])))
        if self.corrected:
            ctrl.joint_indexes = dofs
        try:
            self.original()
        finally:
            ctrl.joint_indexes = joints


def audit(assets):
    archive = bank(ROOT / "bank")
    simulations = [Bench(assets), Bench(assets)]
    monitors = [Monitor(sim, bool(i)) for i, sim in enumerate(simulations)]
    for family in (320, 351):
        _, _, distance, voltage = physics(family)
        for draw, base in enumerate((62130000, 72130000)):
            seed = base + 100 * family + 14
            states = [sim.reset(seed, LOADS[1] / 1000, distance, voltage) for sim in simulations]
            for sim in simulations:
                sim.initial()
            for tile in (0, len(TILES) - 1):
                for arm, cmd in enumerate(ARMS):
                    values = []
                    for sim, monitor, state in zip(simulations, monitors, states, strict=True):
                        sim.tile(TILES[tile])
                        sim.restore(state)
                        monitor.errors.clear()
                        up, _, packet = sim.advance(cmd, 60, True)
                        after, _, _ = sim.advance(cmd, 20)
                        assert len(monitor.errors) == 320
                        values.append((sim.end(), np.asarray(packet, np.float32), min(up, after)))
                    ix = (FAMILIES.index(family), 1, draw, tile)
                    (a, p, u), (b, q, v) = values
                    np.testing.assert_array_equal(a.astype(np.float32), archive["xy"][ix + (cmd,)])
                    np.testing.assert_array_equal(p, archive["bit_input"][ix + (arm,)])
                    assert np.float32(u) == archive["upright"][ix + (cmd,)]
                    yield dict(family=family, draw=draw, tile=tile, command=cmd, updates=320,
                               mismatch_updates=sum(x > 1e-12 for x in monitors[0].errors),
                               peak_error_Nm=max(monitors[0].errors), packet_changed=int(np.any(p != q)),
                               xy_changed=int(np.any(a.astype(np.float32) != b.astype(np.float32))),
                               xy_distance_mm=1000 * np.linalg.norm(a-b),
                               archive_alignment=u, adjusted_alignment=v)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    save(args.out, audit(args.assets))
