"""oscillator-1. Prescribed initial velocities in m/s. Observed displacement in mm."""
import numpy as np


def rhs(state,m,k,tau,level):
    x,v,r,y,w=state
    link=np.where(level==3,95*(x-y)+(v-w),0.)
    memory=np.where(level>=1,80*(x-r),0.)
    extra=np.where(level>=2,260*np.maximum(0.,x-.010),0.)
    return np.stack((v,(-k*x-3*v-memory-extra-link)/m,(x-r)/tau,
                     w,(link-140*y-1.2*w)/.45))


def simulate(m,k,tau,speed,level,dt=.002):
    """Broadcast all inputs. Last axis is the 25 post-launch 20 ms samples."""
    m,k,tau,speed,level=np.broadcast_arrays(*[np.asarray(a,float) for a in (m,k,tau,speed,level)])
    if not all(np.isfinite(a).all() for a in (m,k,tau,speed,level)):
        raise ValueError('Non-finite inputs')
    if (m<=0).any() or (k<=0).any() or (tau<=0).any() or not np.isin(level,[0,1,2,3]).all():
        raise ValueError('Invalid mass, stiffness, time constant or level')
    if dt<=0 or abs(round(.02/dt)*dt-.02)>1e-12:
        raise ValueError('Step must divide 20 ms')
    a=np.zeros((5,)+m.shape)
    a[1]=speed
    traces=[]
    for _ in range(25):
        for _ in range(round(.02/dt)):
            p=rhs(a,m,k,tau,level)
            q=rhs(a+.5*dt*p,m,k,tau,level)
            u=rhs(a+.5*dt*q,m,k,tau,level)
            v=rhs(a+dt*u,m,k,tau,level)
            a=a+(dt/6)*(p+2*q+2*u+v)
        traces.append(a[0]*1000.)
    return np.stack(traces,-1)
