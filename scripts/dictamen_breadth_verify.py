"""Original independent morphology calculation for transfer/placement replay."""
import numpy as np

def morph(x, mask):
    x=np.asarray(x,dtype=np.float64)
    m=np.asarray(mask,dtype=bool)
    good=(np.isfinite(x).all(axis=(1,2)) & np.all((x[:,:,2]>=0) | ~m,axis=1)
          & np.all((np.abs(x[:,:,:2])<=1).all(axis=2) | ~m,axis=1)
          & np.all((x==0).all(axis=2) | m,axis=1) & (np.where(m,x[:,:,2],0.).sum(axis=1)>0))
    eta,phi,p=np.moveaxis(np.where(m[good,:,None],x[good],0.),-1,0)
    w=p/p.sum(axis=1,keepdims=True)
    px,py,pz=[t.sum(axis=1) for t in (p*np.cos(phi),p*np.sin(phi),p*np.sinh(eta))]
    energy=(p*np.cosh(eta)).sum(axis=1)
    mass=np.sqrt(np.maximum(energy**2-px**2-py**2-pz**2,0))
    d_eta=eta-(w*eta).sum(axis=1,keepdims=True)
    center=np.angle((w*np.exp(1j*phi)).sum(axis=1))
    d_phi=np.angle(np.exp(1j*(phi-center[:,None])))
    width=(w*np.hypot(eta,phi)).sum(axis=1)
    moment=(w*(d_eta**2+d_phi**2)).sum(axis=1)
    return good,energy,np.column_stack((mass,np.hypot(px,py),w.max(axis=1),np.linalg.norm(w,axis=1),width,moment))
