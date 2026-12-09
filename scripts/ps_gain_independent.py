"""Verify original training partitions before paired uncertainty calculations."""
import json
import numpy as np
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import workspace

from scripts.audit_revision_jet import physical,observables
from src.reproducibility import sha256
STUDY=workspace.path('results/ps_gain_20261123')
WORK=workspace.path('runs/ps_gain_20261123')
PLAN=json.loads((workspace.path('configs/ps_gain_20261123.json')).read_text())


def read_npz(path,keys):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in keys}


def verify_inputs(cap):
    coords=WORK/f'cap{cap}/coordinates'
    roles=['train','validation','real_source','calibration','calibration_audit','tune']
    groups={}
    for role in roles:
        d=read_npz(coords/(role+'.npz'),('ids','labels'))
        if role in ('train','validation'):
            for cl in range(5):
                ordinary=d['ids'][d['labels']==cl]
                conditioned=d['ids'][d['labels']==cl+5]
                if len(np.unique(ordinary))!=len(ordinary) or not np.isin(conditioned,ordinary).all():
                    raise AssertionError('Band label is not a duplicate observation of its class')
        groups[role]=set(d['ids'])
    for k,g in groups.items():
        if any(g & group for key,group in groups.items() if key!=k):
            raise AssertionError('Overlapping training roles')
    ref=workspace.path(PLAN['sources'][str(cap)])/'validation.npz'
    ref_ids=set(read_npz(ref,['ids'])['ids'])
    if any(ref_ids & g for g in groups.values()):
        raise AssertionError('Development rows overlap source or calibration rows')
    oracle=read_npz(coords/'train.npz',['ids','labels'])
    targetids=oracle['ids'][oracle['labels']>=5]
    src=read_npz(workspace.path(PLAN['sources'][str(cap)])/'train.npz',['x','mask','labels','ids'])
    selection=np.isin(src['ids'],targetids)
    if np.count_nonzero(selection)!=len(targetids):
        raise AssertionError('Missing training ID')
    train_x,train_E=observables(src['x'][selection],src['mask'][selection])
    if np.any(abs(train_E-1)>0.025+1e-12):
        raise AssertionError('Incorrect source band')
    train_labels=src['labels'][selection]
    norms={cl:(train_x[train_labels==cl].mean(0),train_x[train_labels==cl].std(0)) for cl in range(5)}
    report={k:len(v) for k,v in groups.items()}
    return ref,norms,report
