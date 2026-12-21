"""Render real MuJoCo states only. The visual control always sees the same gray tile."""

from argparse import ArgumentParser
from pathlib import Path

import mujoco as mj
import numpy as np
from bank import INDEX, SIZE, TARGET, settings
from PIL import Image
from simulator import PAD, Duck


def camera():
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [-0.055, 0, 0.123]
    cam.distance = 0.56
    cam.azimuth = 127.0
    cam.elevation = -15.0
    return cam


def frame(robot, renderer, cam, qpos):
    mj.mj_resetData(robot.m, robot.d)
    robot.d.qpos[:] = qpos
    mj.mj_forward(robot.m, robot.d)
    option = mj.MjvOption()
    option.geomgroup[3:] = 0
    renderer.update_scene(robot.d, camera=cam, scene_option=option)
    return renderer.render()


def example(robot, bank, out, f, action):
    out.mkdir(exist_ok=True, parents=True)
    cam = camera()
    cam.distance = 0.59
    with (
        np.load(bank / f"{f:04d}.npz") as raw,
        mj.Renderer(robot.m, height=540, width=680) as renderer,
    ):
        for i, w in [(0, -1), (1, -1), (2, 1), (TARGET, 1), (TARGET, 0)]:
            j = INDEX[i, w, action]
            robot.floor(*(PAD[w] if w >= 0 else settings(f)[1][1]))
            for t in (0, 3, 5, 7):
                pix = frame(robot, renderer, cam, raw["state"][j, t])
                Image.fromarray(pix).save(out / f"frame-{i}-{w}-{t}.jpg", quality=94, subsampling=0)


def visual(robot, bank, out, start, stop):
    # Observed A edges only, with the far tile colour fixed across all settings.
    out.mkdir(exist_ok=True, parents=True)
    robot.m.geom_rgba[robot.pad, :3] = [0.45, 0.49, 0.52]
    cam = camera()
    with mj.Renderer(robot.m, height=36, width=48) as renderer:
        for f in range(start, stop):
            path = out / f"{f:04d}.npy"
            if path.exists():
                continue
            with np.load(bank / f"{f:04d}.npz") as raw:
                gray = []
                for i, w in [(0, -1), (1, -1), (2, 0), (2, 1)]:
                    pose = raw["state"][INDEX[i, w, 2], -1]
                    x = frame(robot, renderer, cam, pose)
                    gray.append(x.astype(float).mean(2).round().astype(np.uint8))
                np.save(path, np.stack(gray))
            if (f + 1) % 32 == 0:
                print(f + 1, flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--example", type=int)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=SIZE)
    a = p.parse_args()
    rob = Duck(a.assets)
    if a.example is not None:
        example(rob, a.bank, a.out, a.example, 2)
    else:
        visual(rob, a.bank, a.out, a.start, a.stop)
