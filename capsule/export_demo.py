"""Export the first fitted model and example messages. No outcomes in the bundle."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

import demo
from codec import calibrated
from panels_capsule import DONOR, N
from experiment import source
from seal_forecasts import neural
from learner import load_model


def run(models, directory):
    torch.set_num_threads(1)
    net, reader = load_model(models, "interventions", 1801)
    represent, predict, x, grad = neural(net, reader)
    body = calibrated(x[:, 0], grad[:, 0])["response", 32]
    support = calibrated(x[:, 1:].reshape(-1, 64),
                         grad[:, 1:].reshape(-1, 3, 64))["response", 32]
    bundle = {k: v.numpy() for k, v in net.state_dict().items() if not k.startswith("teacher.")}
    for role, codec in (("body", body), ("support", support)):
        for key in ("mean", "axes", "sd", "widths"):
            bundle[role+"_"+key] = getattr(codec, key)
    bundle["intercept"] = reader(np.zeros((1, 32)))[0]
    bundle["reader"] = reader(np.eye(32))-bundle["intercept"]
    directory.mkdir(exist_ok=True, parents=True)
    np.savez(directory/"shared.npz", **bundle)
    h = source("mixed", 0)
    z = represent(h)
    bodies = body.seal(z[:, 0])
    plates = support.seal(z[:, 1:].reshape(-1, 64))
    messages = {"bodies": [bodies[i].tobytes().hex() for i in (0, DONOR[0])],
                "supports": [p.tobytes().hex() for p in plates[:2]]}
    (directory/"messages.json").write_text(json.dumps(messages, indent=2)+"\n")
    params, packet = demo.load(directory)
    expected = predict(np.concatenate((body.open(bodies)[:, None],
                                       support.open(plates).reshape(N, 2, 64)), axis=1))
    # Independently re-encode and decode the portable example in NumPy.
    for index, code in zip((0, DONOR[0]), packet["bodies"], strict=True):
        if demo.seal(params, "body", h[index, 0]) != code:
            raise ValueError("Body export mismatch")
        for j, plate in enumerate(packet["supports"]):
            if demo.seal(params, "support", h[0, j+1]) != plate:
                raise ValueError("Support export mismatch")
            pair = np.stack([body.open(bodies)[index], *support.open(plates[:2])])
            ref = predict(np.tile(pair[None], (N, 1, 1)))[0, j]
            actual = [demo.decode(params, code, plate, v) for v in demo.SPEEDS]
            np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-4)
            if index == 0:
                np.testing.assert_allclose(actual, expected[0, j], rtol=0, atol=1e-4)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models", type=Path)
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    run(args.models, args.directory)
