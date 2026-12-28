"""Model ablation for synthetic checks only. The development pilot is closed."""
import torch
from torch.nn.functional import cosine_similarity


def centred(z):
    # family, launch, light/heavy, fast/slow, command, feature
    if z.ndim!=6 or z.shape[1:5]!=(2,2,2,8) or not torch.isfinite(z).all():
        raise ValueError('Expected finite paired rectangles')
    effect = z[:,:,:,0] - z[:,:,:,1]
    gamma = effect[:,:,1] - effect[:,:,0]
    return gamma - gamma.mean(2, keepdim=True)


def alignment(online, target):
    if target.shape!=online.shape:
        raise ValueError('Mismatched targets')
    x = centred(online).transpose(0,1).flatten(1)
    y = centred(target.detach()).flip(1).transpose(0,1).flatten(1)
    return 1-cosine_similarity(x,y,dim=1,eps=1e-8).mean()
