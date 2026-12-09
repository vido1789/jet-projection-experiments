"""Static and coupled fixed-noise image projections with paired JetNet30 inputs."""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import workspace

import numpy as np
import torch

from scripts import dictamen_breadth as transfer
from scripts.improvement_v2_train import configure_backend
from scripts.ps_gain_generation import save_npz
from scripts.revision_jet_train import gpu_receipt
from src.constraints.energy_simplex_chart import decode_energy_amount
from src.data.transforms import MaskedStandardizer
from src.models.diffusion import CosineDDPM, PointDenoiser
from src.reproducibility import atomic_json, sha256
from src.samplers.lazy_quarter_gain import sample_lazy_quarters
from src.samplers.quarter_gain import sample_quarters
from src.samplers.names import normalize_family

OUT = workspace.path("results/dictamen_bridge")
CONFIG = workspace.path("configs/dictamen_bridge.json")
PLAN = json.loads(CONFIG.read_text())


def freeze():
    if sha256(CONFIG) != (OUT/"design.sha256").read_text().split()[0]:
        raise ValueError("Changed bridge protocol")
    primary=transfer.read(transfer.OUT/"freeze.json")
    for name, value in primary["inputs_sha256"].items():
        if sha256(workspace.path(name))!=value:
            raise ValueError("Changed inherited input: " + name)
    files=[CONFIG,Path(__file__),transfer.OUT/"freeze.json",transfer.OUT/"scoring_freeze.json",
           workspace.path("scripts/dictamen_breadth.py"),workspace.path("src/samplers/quarter_gain.py"),
           workspace.path("src/samplers/lazy_quarter_gain.py"),workspace.path("src/models/diffusion.py")]
    record=dict(inputs_sha256={str(workspace.relative(p)):sha256(p) for p in files})
    output=OUT/"freeze.json"
    if output.exists():
        if transfer.read(output)["inputs_sha256"]!=record["inputs_sha256"]:
            raise ValueError("The previous freeze differs")
    else:
        atomic_json(output,dict(record,utc=datetime.now(timezone.utc).isoformat()))


class FixedNoiseProjection:
    def __init__(self, operator, alpha_bar, initial, mask):
        self.operator=operator
        self.xi=torch.where(mask[...,None],initial.double(),0.)
        alpha_bar=alpha_bar.double()
        self.a=torch.sqrt(alpha_bar)
        self.b=torch.sqrt(1-alpha_bar)

    def __call__(self, y, index):
        if index == -1:
            return self.operator(y,0)
        scaled_noise=self.b[index]*self.xi
        return scaled_noise+self.a[index]*self.operator((y-scaled_noise)/self.a[index],index)


@torch.no_grad()
def generate(network, diffusion, initial, innovations, mask, labels, operator, family, gains):
    family = normalize_family(family)
    if len(gains)!=4 or diffusion.steps!=100 or family not in ("PSA","PD","RELAX"):
        raise ValueError("Unsupported registered method or schedule")
    coeff=[gain for gain in gains for _ in range(25)]
    e=torch.where(mask[...,None],initial.double(),0.)
    z=operator(e,99) if family=="PSA" and coeff[0]!=0 else None
    calls=int(z is not None)
    for k,gain in enumerate(coeff):
        j=diffusion.steps-1-k
        xf=e.float()
        t=torch.full((len(xf),),(j+1)/100,device=xf.device)
        velocity=network(xf,t,mask,labels)
        y=diffusion.reverse_v(xf,velocity,j,innovations[k],mask).double()
        if family=="PD":
            z=operator(y,j-1)
            e=z
            calls+=1
        elif family=="PSA":
            e=y+gain*(z-e) if gain else y
            if j==0 or coeff[k+1]:
                z=operator(y,j-1)
                calls+=1
        else:
            if gain or j==0:
                z=operator(y,j-1)
                calls+=1
            e=y+gain*(z-y) if gain else y
    return z,calls


def innovations(seed, labs, device):
    x=[]; z=[]
    for j,cl in enumerate(labs):
        rng=np.random.default_rng([transfer.PLAN["fresh_noise_seed"],seed,int(cl),j//len(transfer.CLASSES),2])
        x.append(rng.standard_normal((30,3)))
        z.append(rng.standard_normal((100,30,3),dtype=np.float32))
    # Keep arrays on host; each batch sends only its shared streams to the GPU.
    return np.stack(x), np.stack(z,axis=1)


def sample(seed, regime, model, ddpm, norm, fit, weights, x_all, eps_all, hardware):
    folder=OUT/f"g{seed}"/regime
    folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/"samples.json"
    original=sha256(OUT/"freeze.json")
    if receipt.exists():
        old=transfer.read(receipt)
        if old["freeze_sha256"]!=original or any(sha256(folder/k)!=v for k,v in old["files"].items()):
            raise ValueError("Partial or changed previous run")
        return
    target=transfer.PLAN["regimes"][regime]
    labels,donors,bank=transfer.prepare_attempts(fit,target,seed)
    mask=fit["mask"][donors]
    rows=len(labels)
    batch=transfer.PLAN["batch_size"]
    names=PLAN["arms"]
    clouds={name:np.empty((rows,30,3)) for name in names}
    timings=[]
    for start in range(0,rows,batch):
        s=slice(start,start+batch)
        m=torch.as_tensor(mask[s],device=ddpm.alpha.device)
        labs=torch.as_tensor(labels[s],device=ddpm.alpha.device)
        x=torch.as_tensor(x_all[s],device=ddpm.alpha.device)
        eps=torch.as_tensor(eps_all[:,s].copy(),device=ddpm.alpha.device)
        order=np.random.default_rng([273671,seed,start]).permutation(len(names))
        for ix in order:
            name=names[ix]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t=perf_counter()
            clean=transfer.TransferProjector(norm,m,target,"uniform")
            if name=="Final":
                state,nproj=sample_quarters(model,ddpm,x,eps,m,labs,clean,"Final",PLAN["quarter_gains"])
            elif name=="PSA_static":
                state,nproj=sample_lazy_quarters(model,ddpm,x,eps,m,labs,clean,"PSA",PLAN["quarter_gains"])
            else:
                op=FixedNoiseProjection(clean,ddpm.abar,x,m)
                state,nproj=generate(model,ddpm,x,eps,m,labs,op,name.split("_")[0],PLAN["quarter_gains"])
            clouds[name][s]=decode_energy_amount(norm.inverse(state.cpu().numpy(),mask[s]),mask[s])
            torch.cuda.synchronize()
            timings.append(dict(arm=name,first_attempt=start,count=len(labs),seconds=perf_counter()-t,projections=nproj,
                                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()))
            del state
    ids=100000*labels+np.arange(rows)//len(transfer.CLASSES)
    files={}
    for name,data in clouds.items():
        path=folder/(name+".npz")
        save_npz(path,x=data,mask=mask,labels=labels,ids=ids,mask_source_ids=fit["ids"][donors])
        files[path.name]=sha256(path)
    atomic_json(receipt,dict(seed=seed,regime=regime,files=files,hardware=hardware,weights=sha256(weights),
                             timings=timings,donor_counts=bank,freeze_sha256=original))


def lane(seeds):
    frozen=transfer.read(OUT/"freeze.json")
    for name,h in frozen["inputs_sha256"].items():
        if sha256(workspace.path(name))!=h:
            raise ValueError("Changed sealed input: "+name)
    hardware=gpu_receipt()
    print(hardware,flush=True)
    fit=transfer.fit_data()
    norm=MaskedStandardizer.from_dict(transfer.read(transfer.COORD/"normalizer.json"))
    for seed in seeds:
        settings,weights,summary=transfer.files_for_fit(seed)
        if sha256(weights)!=transfer.read(summary)["checkpoint_sha256"]:
            raise ValueError("Checkpoint mismatch")
        configure_backend(settings)
        ckpt=torch.load(weights,map_location="cpu",weights_only=False)
        if ckpt["weights_kind"]!="ema":
            raise ValueError("Expected EMA weights")
        model=PointDenoiser(**settings["model"]).eval().cuda()
        model.load_state_dict(ckpt["model"])
        ddpm=CosineDDPM(100,device="cuda")
        labs=np.tile(np.arange(len(transfer.CLASSES)),transfer.PLAN["attempts_per_class"])
        x,z=innovations(seed,labs,ddpm.alpha.device)
        for regime in PLAN["regimes"]:
            sample(seed,regime,model,ddpm,norm,fit,weights,x,z,hardware)
            print(seed,regime,"complete",flush=True)
        del x,z,model
        torch.cuda.empty_cache()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","lane"))
    cli.add_argument("--seeds",nargs="+",type=int,choices=transfer.PLAN["fits"],default=transfer.PLAN["fits"])
    args=cli.parse_args()
    if args.stage=="freeze":
        freeze()
    else:
        lane(args.seeds)
