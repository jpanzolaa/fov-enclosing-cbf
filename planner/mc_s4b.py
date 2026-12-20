#!/usr/bin/env python3
"""S4b: anillos con N par girados medio paso (ningún robot justo delante del objetivo)."""
import math, csv, os, numpy as np
from multiprocessing import Pool
import mc_study as ms, mc_core as mc
def job(a):
    s,N,b,st=a
    th0=np.array([ms.fp.wrap(np.pi+2*np.pi*(k+0.5*(N%2==0))/N) for k in range(N)])
    m=mc.simulate(ms.get_traj(s),st,th0=th0,beta=math.radians(b),seed=s+7919)
    return dict(scenario="S4b",seed=s,strategy=st,N=N,beta_deg=b,feasible=1,**{k:round(v,4) for k,v in m.items()})
if __name__=="__main__":
    J=[(s,N,b,st) for s in range(1001,1031) for N in (3,4,5,6,8) for b in (20,30,45) for st in ("E","rigid")]
    with Pool(4) as p: R=p.map(job,J)
    ms.write("S4b",R)
