"""Finite response functions encoded before a partner or speed is chosen."""
from dataclasses import dataclass
import numpy as np
from mass import reference, transfer

KNOTS = np.linspace(.5, 1.5, 17)
P = np.eye(len(KNOTS))-np.ones((len(KNOTS), len(KNOTS)))/len(KNOTS)


def responses(traces):
    """At 200 ms the causal convolution uses only the first ten displacement samples."""
    h = reference(traces[..., :10], None, "linear")
    h = np.broadcast_to(h, (*h.shape[:-2], len(KNOTS), 10))
    return transfer(h, KNOTS)[..., -1]*1000.


def weighting(training, weighted):
    centered = training-training.mean(axis=0)
    if weighted:
        variation = np.sum((centered@P)**2)
        if variation == 0:
            raise ValueError("Constant response to partner changes")
        gamma = np.sum(centered**2)/variation
    else:
        gamma = 0.
    return np.eye(len(KNOTS))+(np.sqrt(1.+gamma)-1.)*P, gamma


def query(curves, ratio, speeds):
    coordinate = np.asarray(ratio)
    if not np.all(np.isfinite(coordinate)) or np.any((coordinate < .5) | (coordinate > 1.5)):
        raise ValueError("Ratio outside the shared interval")
    t = (coordinate-.5)*(len(KNOTS)-1)
    left = np.minimum(np.floor(t).astype(int), len(KNOTS)-2)
    fraction = (t-left)[..., None]
    low = np.take_along_axis(curves, left[..., None, None], axis=-1)[..., 0]
    high = np.take_along_axis(curves, (left+1)[..., None, None], axis=-1)[..., 0]
    return (low+(high-low)*fraction)[..., None]*speeds


@dataclass(frozen=True)
class FunctionalCodec:
    transform: np.ndarray
    inverse: np.ndarray
    codec: object

    def seal(self, responses):
        return self.codec.seal(responses @ self.transform)

    def open(self, packet):
        return self.codec.open(packet) @ self.inverse
