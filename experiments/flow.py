"""Post hoc ideal flow control. Does not fit a network."""
import numpy as np
from scipy.linalg import expm
from finite import LAW, MASS, F, CUT, cross


def matrix(t):
    norm = np.sqrt(MASS)
    # Restrict to the same centered, whitened, 23-dimensional space.
    Q = np.linalg.qr(norm[:, None], mode='complete')[0][:, 1:]
    W = Q/norm[:, None]
    return W.T@(LAW.T@LAW/len(LAW)+13*cross(t))@W, W


def advance(G, z, time):
    w = expm(2*time*G)@z
    return w/np.linalg.norm(w)


def audit():
    G0, _ = matrix(0.)
    G1, _ = matrix(1.)
    z = np.arange(1., 24.)
    z /= np.linalg.norm(z)
    assert np.linalg.norm(G0@G1-G1@G0) < 1e-12
    a = advance(G1, advance(G0, z, .1), .2)
    b = advance(G0, advance(G1, z, .2), .1)
    assert np.linalg.norm(a-b) < 1e-12
    for t in (0., .5, .85, CUT, .88, 1.):
        G, W = matrix(t)
        assert np.linalg.norm(G@G0-G0@G) < 1e-12
        assert np.linalg.norm(G@G1-G1@G) < 1e-12
        f = W.T@(MASS*F)
        assert np.isclose(f@G@f, 3.5)
        eig = np.linalg.eigvalsh(G)
        # Compare full matrix flow to the closed-form physical/triple ratio.
        from finite import OBS
        triple = W.T@(MASS*OBS[:, 1:].prod(1))
        gap = (2968559-4605822*t**3)/1e6
        assert abs(f@G@f - triple@G@triple - gap) < 1e-12
        assert abs(eig[-1]-max(3.5, 3.5-gap)) < 1e-12
        moved = advance(G, f+triple, .4)
        assert np.allclose((moved@f/(moved@triple))**2, np.exp(4*.4*gap))
    print("Centered operators commute and reproduce the scalar flow and score gap.")


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    audit()
