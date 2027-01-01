"""Seal all four possible selections as well as all prospective methods."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from panel import ROOT, key
from freeze import digest, frozen
from protect import METHODS, PANELS, SELECT, compile_all, evidence


def files():
    return dict(frozen(), **{f:sha256((ROOT/f).read_bytes()).hexdigest() for f in
                            ("PARTITION.md", "protect.py", "protect_freeze.py", "evaluate.py")})


def run(out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=False, parents=True)
    records, source = {}, files()
    for job in PANELS:
        data = compile_all(evidence(job), job[0])
        records[key(job)] = digest(data)
        np.savez(out/(key(job)+".npz"), **data)
        print(key(job), flush=True)
    if files() != source:
        raise ValueError("training changed")
    meta = dict(files=source, records=records, methods=METHODS, selectors=SELECT)
    (out/"gate_forecasts.json").write_text(json.dumps(meta, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    run(cli.parse_args().out)
