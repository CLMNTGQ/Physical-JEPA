"""Fixed role switches in the PyTorch Capsule-JEPA writer.

Fit the selectors on training profiles and freeze them. They are buffers.
This module is a wiring prototype. The five-bit comparisons use the existing
six-sign pilot grid. No mask transfer to learned sensor axes is assumed.
"""
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import CapsuleJEPA


class SelectBit(nn.Module):
    """Emit B logits from B+1. Four retained signs select between two more."""
    def __init__(self, mask):
        super().__init__()
        if not isinstance(mask, int) or not 0 <= mask < 65536:
            raise ValueError("expected one unsigned 16-bit selector")
        self.register_buffer("packed", torch.tensor([mask & 255, mask >> 8], dtype=torch.uint8))

    def forward(self, logits):
        if logits.ndim != 2 or logits.shape[1] < 6:
            raise ValueError("expected at least six logits per object")
        prefix = (logits[:, :4] >= 0).long()
        index = prefix @ prefix.new_tensor([8, 4, 2, 1])
        mode = (self.packed[index >> 3].long() >> (index & 7)) & 1
        chosen = logits.gather(1, (4 + mode)[:, None])
        # model.pack places coordinate zero in the low bit. Use the same byte
        # layout as writers.write. Extra signs above bit four pass through.
        return torch.cat((chosen, logits[:, :4].flip(1), logits[:, 6:]), dim=1)


class ConditionalCapsule(CapsuleJEPA):
    def __init__(self, *, masks, bits=16, latent=16, **kwargs):
        if bits < 5 or set(masks) != {"body", "support"}:
            raise ValueError("need at least five output bits and two role policies")
        super().__init__(bits=bits, latent=latent, **kwargs)
        self.heads = nn.ModuleDict({role: nn.Sequential(
            nn.Linear(latent*2, bits+1), SelectBit(masks[role]))
            for role in ("body", "support")})
