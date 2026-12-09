"""Six-observable distances from the original paper implementation."""
import csv
import numpy as np
from scipy import stats
from scipy.spatial import cKDTree
from src.physics.kinematics import jet_observables
FEATURES=["mass","vector_pt","leading_fraction","pt_dispersion","pt_weighted_radius","centered_second_angular_moment"]

def quantities(x, mask):
    """Morphology and a second Cartesian energy check on all physically eligible rows."""
    q=jet_observables(x,mask)
    eta,phi,pt=np.moveaxis(np.asarray(x,float),-1,0)
    frac=pt/pt.sum(1,keepdims=True)
    eta_axis=(frac*eta).sum(1,keepdims=True)
    phi_axis=np.arctan2((frac*np.sin(phi)).sum(1,keepdims=True),(frac*np.cos(phi)).sum(1,keepdims=True))
    dphi=np.arctan2(np.sin(phi-phi_axis),np.cos(phi-phi_axis))
    r=np.hypot(eta,phi)
    d2=(eta-eta_axis)**2+dphi**2
    f=np.column_stack((q['mass'],q['pt'],frac.max(1),np.sqrt((frac**2).sum(1)),(frac*r).sum(1),(frac*d2).sum(1)))
    scalar_energy=np.sqrt((pt*np.cos(phi))**2+(pt*np.sin(phi))**2+(pt*np.sinh(eta))**2).sum(1)
    if not np.isfinite(f).all() or not np.allclose(q['energy'],scalar_energy,rtol=2e-13,atol=2e-13):
        raise ArithmeticError('Feature or independent energy reconstruction mismatch')
    return f,scalar_energy


def sliced_w1(a,b,directions):
    """Exact empirical 1-D W1 integrated over fixed unit directions, unequal row counts."""
    a=np.sort(a@directions.T,axis=0)
    b=np.sort(b@directions.T,axis=0)
    grid=np.union1d(np.arange(len(a)+1)/len(a),np.arange(len(b)+1)/len(b))
    midpoint=(grid[1:]+grid[:-1])/2
    differences=np.abs(a[(midpoint*len(a)).astype(int)]-b[(midpoint*len(b)).astype(int)])
    return float(np.diff(grid)@differences.mean(axis=1))


def metrics(feat,ref,source_target):
    real=ref[source_target]
    if len(feat)<2:
        return dict(n_eval=len(feat),reference_rows=len(real),sw1=None,mass_w1=None,coverage=None,cov_ratio=None)
    a=(feat-ref['center'])/ref['scale']
    b=(real-ref['center'])/ref['scale']
    return dict(n_eval=len(feat),reference_rows=len(real),sw1=sliced_w1(a,b,ref['directions']),
                mass_w1=float(stats.wasserstein_distance(feat[:,0],real[:,0])),
                coverage=float((cKDTree(a).query(b)[0]<=ref['threshold']).mean()),
                cov_ratio=float(a.var(0,ddof=1).sum()/b.var(0,ddof=1).sum()))


def save_csv(path,rows):
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
