"""Independent physical and observable calculations used in paired intervals."""
import numpy as np

def physical(x,m):
    return ((np.isfinite(x).all((1,2))) & (np.where(m,x[...,2],0).sum(1)>0)
            & (np.where(m,x[...,2],0)>=0).all(1)
            & (np.abs(np.where(m[:,:,None],x[:,:,:2],0))<=1).all((1,2))
            & (np.where(m[:,:,None],0,x)==0).all((1,2)))


def observables(x,m):
    eta,phi,pt=np.moveaxis(np.asarray(x,dtype='f8'),-1,0)
    parts=np.stack([pt*np.cos(phi),pt*np.sin(phi),pt*np.sinh(eta)],axis=-1)
    E=np.linalg.norm(parts,axis=-1).sum(1)
    momentum=parts.sum(1)
    mass=np.sqrt(np.maximum(0,(E-np.linalg.norm(momentum,axis=1))*(E+np.linalg.norm(momentum,axis=1))))
    f=pt/pt.sum(1)[:,None]
    centroid=(f*eta).sum(1)
    angle=np.angle(np.sum(f*np.exp(phi*1j),axis=1))
    return (np.column_stack([mass,np.linalg.norm(momentum[:,:2],axis=1),f.max(1),np.linalg.norm(f,axis=1),
            np.sum(f*np.sqrt(eta**2+phi**2),axis=1),
            np.sum(f*((eta-centroid[:,None])**2+np.angle(np.exp(1j*(phi-angle[:,None])))**2),axis=1)]),E)
