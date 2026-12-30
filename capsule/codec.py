"""Fixed-rate object messages. All calibration belongs to the training split."""
from dataclasses import dataclass

import numpy as np

RATES = (4, 8, 16, 32, 64, 128)
ALLOCATIONS = ("variance", "response")


def pack(fields, widths, bits):
    """One row per message. Put any zero padding at the end of each row."""
    fields = np.asarray(fields)
    if fields.ndim != 2 or fields.shape[1] != len(widths) or fields.dtype.kind not in "ui":
        raise ValueError("Expected integer fields")
    if sum(widths) > bits or bits not in RATES:
        raise ValueError("Invalid budget")
    raw = np.zeros((len(fields), bits), dtype=np.uint8)
    start = 0
    for value, width in zip(fields.T, widths, strict=True):
        if not 0 < width <= 24 or np.any(value < 0) or np.any(value >= 1 << int(width)):
            raise ValueError("Out-of-range field")
        raw[:, start:start+width] = (value[:, None] >> np.arange(width)) & 1
        start += width
    packet = np.packbits(raw, axis=1, bitorder="little")
    packet.setflags(write=False)
    return packet


def unpack(packet, widths, bits):
    if (bits not in RATES or packet.ndim != 2 or packet.dtype != np.uint8
            or packet.shape[1] != (bits+7)//8 or sum(widths) > bits):
        raise ValueError("Invalid packet")
    raw = np.unpackbits(packet, axis=1, bitorder="little")
    if raw[:, sum(widths):].any():
        raise ValueError("Nonzero padding")
    fields, start = [], 0
    for width in widths:
        fields.append(raw[:, start:start+width] @ (1 << np.arange(width)))
        start += width
    return np.column_stack(fields)


def quantize(x, widths):
    """Input is normalized to [0,1]. Return bin indices with saturating edges."""
    if not np.isfinite(x).all():
        raise ValueError("Non-finite measurement")
    bins = 1 << np.asarray(widths)
    return np.clip(np.floor(x*bins), 0, bins-1).astype(np.int64)


def centers(fields, widths):
    return (fields+.5) / (1 << np.asarray(widths))


@dataclass(frozen=True)
class Codec:
    bits: int
    mean: np.ndarray
    axes: np.ndarray
    sd: np.ndarray
    widths: np.ndarray

    def seal(self, x):
        """One body OR one support per row. No batch statistics at inference."""
        coordinate = ((x-self.mean) @ self.axes.T) / self.sd
        index = quantize(.5 + np.arcsinh(coordinate)/6., self.widths)
        return pack(index, self.widths, self.bits)

    def open(self, packet):
        index = unpack(packet, self.widths, self.bits)
        point = np.sinh(6.*(centers(index, self.widths)-.5))
        return self.mean + (point*self.sd) @ self.axes


def calibrated(samples, gradient):
    """Return all codecs for one role. Gradient shape is record x speed x feature."""
    x = np.asarray(samples, dtype=float)
    grad = np.asarray(gradient, dtype=float)
    if x.ndim != 2 or grad.shape != (len(x), 3, x.shape[-1]):
        raise ValueError("Mismatched training data")
    mean = x.mean(axis=0)
    _, values, axes = np.linalg.svd(x-mean, full_matrices=False)
    sd = np.maximum(values/np.sqrt(len(x)), 1.e-12)
    sensitivity = np.square(grad @ axes.T).mean(axis=(0, 1))
    result = {}
    for kind, weight in zip(ALLOCATIONS, (np.ones_like(sd), sensitivity), strict=True):
        priority = sd**2 * weight
        if not np.isfinite(priority).all():
            raise ValueError("Invalid priority")
        widths = np.zeros(len(sd), dtype=int)
        for b in range(1, max(RATES)+1):
            # One extra bit divides the local squared quantization step by four.
            i = np.argmax(np.where(widths < 16, priority, -1.))
            priority[i] /= 4.
            widths[i] += 1
            if b in RATES:
                keep = widths > 0
                result[kind, b] = Codec(b, mean, axes[keep], sd[keep], widths[keep])
    return result


# The solver knows the admissible equations and parameter bounds. Only the
# estimated support law is transmitted. No true labels are needed to decode.
def mechanical_widths(body, bits):
    return [min(bits, 24)] if body else [2] + [min((bits-2)//2, 24)]*2


def seal_parameters(values, body, bits):
    widths = mechanical_widths(body, bits)
    if body:
        fields = quantize((values-.55)/.90, widths)
    else:
        normalized = (values[:, 1:] - [100., .04]) / [240., .24]
        fields = np.column_stack((values[:, 0].astype(int), quantize(normalized, widths[1:])))
    return pack(fields, widths, bits)


def open_parameters(packet, body, bits):
    widths = mechanical_widths(body, bits)
    fields = unpack(packet, widths, bits)
    if body:
        return .55 + .90*centers(fields, widths)
    estimates = [100., .04] + [240., .24]*centers(fields[:, 1:], widths[1:])
    return np.column_stack((fields[:, 0], estimates))
