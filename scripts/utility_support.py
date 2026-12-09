"""Small I/O, device and paired-AUC helpers used by the paper's classifiers."""
import csv
import subprocess
from time import sleep
import numpy as np
from src.reproducibility import sha256

def read_npz(p,keys=None):
    with np.load(p,allow_pickle=False) as a:
        return {k:a[k] for k in keys or a.files}

def checked(path,expected):
    if sha256(path)!=expected:
        raise ValueError(f'File differs from receipt: {path}')
    return path

def gpu_idle(gpu):
    for i in range(90):
        line = subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=uuid,utilization.gpu,memory.used,name','--format=csv,noheader,nounits'],text=True)
        uuid, usage, memory, name = [s.strip() for s in line.split(',')]
        owners = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
        owners = [s for s in owners.splitlines() if s.split(',')[0].strip()==uuid]
        if not owners and int(usage)<=10 and int(memory)<=256:
            return dict(physical_device=gpu, uuid=uuid, name=name,util_percent=int(usage),memory_mib=int(memory),owners=owners)
        sleep(2)
    raise RuntimeError(f'Physical device {gpu} busy after wait')

def auc_influence(labels, probabilities):
    """Class-stratified AUC gradient per observation; empirical tie credit is one half."""
    nclass=probabilities.shape[1]
    n=len(labels)
    influence=np.zeros(n)
    auc=0.
    for k in range(nclass):
        active=labels==k
        npos=int(active.sum())
        nneg=n-npos
        if npos==0 or nneg==0:
            raise ValueError('Every true class must be represented')
        positive=probabilities[active,k]
        negative=probabilities[~active,k]
        sort_pos,sort_neg=np.sort(positive),np.sort(negative)
        # For each positive, count strictly smaller negatives plus half the ties.
        p=(np.searchsorted(sort_neg,positive,'left')+np.searchsorted(sort_neg,positive,'right'))/(2*nneg)
        q=1-(np.searchsorted(sort_pos,negative,'left')+np.searchsorted(sort_pos,negative,'right'))/(2*npos)
        auc+=p.mean()/nclass
        influence[active]+=p/(npos*nclass)
        influence[~active]+=q/(nneg*nclass)
    # Counts per true class are fixed. The resulting gradient sums to zero in each true stratum.
    for k in range(nclass):
        sel=labels==k
        influence[sel]-=influence[sel].mean()
    return auc,influence

def paired_draws(values,influence,replicates,seed):
    """Resample generator and classifier levels independently; share row and level draws by method."""
    ng,nc,ncontrast=values.shape
    if influence.ndim!=4 or influence.shape[:3]!=values.shape:
        raise ValueError('Expected one row gradient per factor cell and contrast')
    cells=ng*nc*ncontrast
    design=influence.reshape(cells,-1)
    gram=design@design.T
    eig,vec=np.linalg.eigh(gram)
    if eig.min() < -1e-10:
        raise ValueError('Invalid multiplier covariance')
    root=(vec*np.sqrt(np.maximum(eig,0))).T
    rng=np.random.default_rng(seed)
    shock=(rng.standard_normal((replicates,cells))@root).reshape(replicates,ng,nc,ncontrast)
    wg=rng.multinomial(ng,np.full(ng,1/ng),size=replicates)/ng
    wc=rng.multinomial(nc,np.full(nc,1/nc),size=replicates)/nc
    draws=np.einsum('bg,bc,bgck->bk',wg,wc,values[None]+shock,optimize=True)
    return draws,values.mean((0,1))+shock.mean((1,2))

def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
