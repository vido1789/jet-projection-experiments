"""Training-only scaling and development references for placement intervals."""
import numpy as np
from scipy.spatial import cKDTree
from scripts.transfer_rows import CLASSES,TARGETS


def reference_stats(archive, morph, regimes):
    with np.load(archive/'runs/ps_gain_20261123/cap30/coordinates/train.npz') as d:
        fitted = d['ids'][d['labels']<5]
    with np.load(archive/'data/processed/jetnet30_fiveclass/train.npz') as d:
        take = np.isin(d['ids'], fitted)
        assert take.sum()==len(np.unique(fitted))
        ok,_,train = morph(d['x'][take], d['mask'][take])
        train_labels = d['labels'][take]
        assert ok.all()
    with np.load(archive/'results/dictamen_breadth/validation.npz') as d:
        assert len(np.intersect1d(fitted,d['ids']))==0
        ok,eng,valid = morph(d['x'], d['mask'])
        valid_labels = d['labels'][ok]
    result = {}
    for i, c in enumerate(CLASSES):
        fit = train[train_labels==i]
        center,sd = fit.mean(0), fit.std(0)
        z = (fit-center)/sd
        radius = np.median(cKDTree(z).query(z,k=2)[0][:,1])
        directions = np.random.default_rng([231159,i]).normal(size=(64,6))
        directions /= np.linalg.norm(directions,axis=1,keepdims=True)
        for r in regimes:
            selection = (valid_labels==i)&(np.abs(eng-TARGETS[r])<=.025)
            raw = valid[selection]
            ref_z = (raw-center)/sd
            result[r,c] = (center,sd,directions,ref_z,raw[:,0],radius,np.sort(ref_z@directions.T,axis=0))
    return result
