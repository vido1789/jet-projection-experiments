"""Endpoint-equivalent execution that omits unused projections at exactly zero gain."""
import torch
from src.samplers.names import normalize_family


@torch.no_grad()
def sample_lazy_quarters(network, diffusion, initial, noise, mask, labels, project, family, gains):
    family = normalize_family(family)
    if diffusion.steps != 100 or family not in ('PSA','PSB','RELAX') or len(gains)!=4 or any(not 0 <= x <= 1 for x in gains):
        raise ValueError('Expected the registered four-quarter bounded-gain recurrences')
    coeffs=[a for a in gains for _ in range(25)]
    explorer=torch.where(mask[...,None],initial.double(),0.)
    feasible=project(explorer,99) if family!='RELAX' and coeffs[0]!=0 else None
    calls=int(feasible is not None)
    for k,a in enumerate(coeffs):
        j=99-k
        x=explorer.float()
        t=torch.full((len(x),),(j+1)/100,device=x.device)
        v=network(x,t,mask,labels)
        y=diffusion.reverse_v(x,v,j,noise[k],mask).double()
        if family=='RELAX':
            if a!=0 or j==0:
                feasible=project(y,max(0,j-1))
                calls+=1
            explorer=y+a*(feasible-y) if a!=0 else y
        else:
            explorer=y+a*(feasible-explorer) if a!=0 else y
            if j==0 or coeffs[k+1]!=0:
                feasible=project(y if family=='PSA' else explorer,max(0,j-1))
                calls+=1
    return feasible,calls
