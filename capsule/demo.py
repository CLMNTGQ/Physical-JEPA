"""Read two four-byte capsules with NumPy. No training data or simulator required."""
import argparse
import json
from pathlib import Path
import numpy as np

from codec import Codec

HERE = Path(__file__).resolve().parent
SPEEDS = (.24, .42, .60)


def layer(x, params, prefix):
    return x @ params[prefix+".weight"].T + params[prefix+".bias"]


def silu(x):
    return x/(1+np.exp(-x))


def codec(params, role):
    return Codec(32, *(params[role+"_"+key] for key in ("mean", "axes", "sd", "widths")))


def seal(params, role, traces):
    """Two 25-sample displacement traces in mm, slow reference first."""
    traces = np.asarray(traces, dtype=float)
    if traces.shape != (2, 25) or not np.isfinite(traces).all():
        raise ValueError("Supply two complete reference traces")
    x = (traces/20.).astype(np.float32)
    hidden = silu(layer(x, params, "encoder.net.0"))
    features = layer(hidden, params, "encoder.net.2").reshape(1, 64)
    return codec(params, role).seal(features).tobytes().hex()


def decode(params, body, support, speed):
    """One support at a time. Return 25 displacements in mm, starting at 20 ms."""
    def restore(role, hex_message):
        msg = np.frombuffer(bytes.fromhex(hex_message), dtype=np.uint8)[None]
        return codec(params, role).open(msg)[0]
    x = np.concatenate((restore("body", body), restore("support", support),
                        [params["speeds"][SPEEDS.index(speed)]])).astype(np.float32)
    h = silu(layer(x, params, "predictor.0"))
    h = silu(layer(h, params, "predictor.2"))
    z = layer(h, params, "predictor.4")
    return z.astype(float) @ params["reader"] + params["intercept"]


def load(directory=HERE):
    with np.load(directory/"shared.npz", allow_pickle=False) as archive:
        params = dict(archive)
    return params, json.loads((directory/"messages.json").read_text())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--speed", choices=SPEEDS, type=float, help="Query just one speed in m/s")
    args = cli.parse_args()
    params, messages = load()
    a, b = messages["supports"]
    print(f"Support A {a}    Support B {b}")
    print("Body       Speed (m/s)    D at 200 ms (mm)")
    for body in messages["bodies"]:
        for v in SPEEDS if args.speed is None else [args.speed]:
            d = decode(params, body, a, v)-decode(params, body, b, v)
            print(f"{body}       {v:.2f}             {d[9]:+.4f}")
