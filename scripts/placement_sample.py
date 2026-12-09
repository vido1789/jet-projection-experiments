"""Paired placement experiment. Requires the private research checkout and CUDA."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import workspace
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

PAPER = workspace.path("paper_constraints")
DESIGN = workspace.config("placement_design.json")


@torch.no_grad()
def clean_chain(model, kernel, initial, noises, mask, labels, project, mode):
    state = torch.where(mask[..., None], initial.double(), 0.)
    calls = 0
    for step in range(kernel.steps):
        j = kernel.steps - step - 1
        x = state.float()
        t = torch.full((len(x),), (j + 1) / kernel.steps, device=x.device)
        v = model(x, t, mask, labels)
        proposal = kernel.reverse_v(x, v, j, noises[step], mask).double()
        if j == 0:
            return project(proposal, 0), calls + 1
        gain = 1.0 if mode == "CleanFull" else (0.3 if 50 <= step < 75 else 0.)
        if gain:
            abar = kernel.abar[j]
            clean = (abar.sqrt() * x - (1 - abar).sqrt() * v).double()
            mapped = project(clean, j)
            bridge = kernel.beta[j].double() * kernel.abar[j - 1].double().sqrt() / (1 - abar.double())
            proposal = proposal + gain * bridge * (mapped - clean)
            calls += 1
        state = proposal
    raise RuntimeError("Missing terminal projection")


def sample(root, work, seed, regime):
    sys.path.insert(0, str(root))
    from scripts import dictamen_breadth as base
    from src.reproducibility import atomic_json, sha256
    from src.constraints.energy_simplex_chart import decode_energy_amount
    plan = base.read(DESIGN)
    if seed not in plan["training_seeds"] or regime not in plan["targets"]:
        raise ValueError("Unregistered comparison")
    folder = work / f"g{seed}" / regime
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / "receipt.json"
    if receipt.is_file():
        prior = base.read(receipt)
        assert prior["code"] == sha256(Path(__file__)) and prior["design"] == sha256(DESIGN)
        assert prior["clouds"] == sha256(folder/"clouds.npz")
        return
    directory = base.OUT / f"g{seed}" / regime
    old = base.read(directory/"samples.json")
    freeze = base.read(base.OUT/"freeze.json")
    settings, weights, _ = base.files_for_fit(seed)
    assert sha256(weights) == freeze["inputs_sha256"][str(weights.relative_to(workspace.DATA_ROOT))] == old["weights"]
    assert sha256(base.COORD/"normalizer.json") == freeze["inputs_sha256"][str((base.COORD/"normalizer.json").relative_to(workspace.DATA_ROOT))]
    sources = {}
    for method in ("PD", "Final", "RELAX"):
        path = directory / f"uniform_{method}.npz"
        assert sha256(path) == old["files"][path.name]
        with np.load(path) as f:
            sources[method] = {key:f[key] for key in f.files}
    ref = sources["Final"]
    for source in sources.values():
        for key in ("ids","labels","mask","mask_source_ids"):
            np.testing.assert_array_equal(source[key],ref[key])
    gpu = base.gpu_receipt()
    base.configure_backend(settings)
    model = base.PointDenoiser(**settings["model"]).eval().cuda()
    ckpt = torch.load(weights,weights_only=False,map_location="cpu")
    assert ckpt["weights_kind"] == "ema"
    model.load_state_dict(ckpt["model"])
    kernel = base.CosineDDPM(100,device="cuda")
    normalizer = base.MaskedStandardizer.from_dict(base.read(base.COORD/"normalizer.json"))
    arms = plan["arms"]
    new = {name:np.empty_like(ref["x"]) for name in arms if name.startswith("Clean")}
    target = base.PLAN["regimes"][regime]
    labels, masks = ref["labels"], ref["mask"]
    batch = base.PLAN["batch_size"]
    timing = []
    for start in range(0,len(labels),batch):
        sl = slice(start,min(start+batch,len(labels)))
        init, draws = [], []
        for ix in range(sl.start, sl.stop):
            cl = int(labels[ix]); ordinal = int(ref["ids"][ix] - cl*100000)
            rng = np.random.default_rng([base.PLAN["fresh_noise_seed"],seed,cl,ordinal,2])
            init.append(rng.standard_normal((30,3)))
            draws.append(rng.standard_normal((100,30,3),dtype=np.float32))
        initial = torch.as_tensor(np.stack(init), device="cuda")
        noise = torch.as_tensor(np.stack(draws,axis=1), device="cuda")
        mask = torch.as_tensor(masks[sl],device="cuda")
        lab = torch.as_tensor(labels[sl],device="cuda")
        for name in np.random.default_rng([321133,seed,start]).permutation(arms):
            project = base.TransferProjector(normalizer,mask,target,"uniform")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            clock = perf_counter()
            if name in new:
                state,calls = clean_chain(model,kernel,initial,noise,mask,lab,project,name)
            else:
                chain = base.sample_lazy_quarters if name=="RELAX" else base.sample_quarters
                state,calls = chain(model,kernel,initial,noise,mask,lab,project,name,base.PLAN["quarter_gains"])
            cloud = decode_energy_amount(normalizer.inverse(state.cpu().numpy(), masks[sl]),masks[sl])
            torch.cuda.synchronize()
            timing.append(dict(arm=str(name),start=start,count=len(cloud),seconds=perf_counter()-clock,
                               peak_bytes=torch.cuda.max_memory_allocated(), operator_calls=calls))
            if name in new:
                new[name][sl]=cloud
            else:
                np.testing.assert_array_equal(cloud, sources[name]["x"][sl])
            del state
    base.save_npz(folder/"clouds.npz", **new, **{k:ref[k] for k in ("ids","mask","labels","mask_source_ids")})
    atomic_json(receipt,dict(seed=seed,regime=regime,weights=sha256(weights),code=sha256(Path(__file__)),
                design=sha256(DESIGN),clouds=sha256(folder/"clouds.npz"),historical_receipt=sha256(directory/"samples.json"),
                hardware=gpu,timings=timing,bitwise_replayed=len(labels)*len(sources),new_clouds=len(labels)*len(new)))
    print(f"{seed} {regime} paired",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root",type=Path,default=workspace.CODE_ROOT)
    parser.add_argument("--work",type=Path,default=workspace.path("paper_constraints/private/placement"))
    parser.add_argument("--seeds",type=int,nargs="+",required=True)
    ns=parser.parse_args()
    for seed in ns.seeds:
        for regime in json.loads(DESIGN.read_text())["targets"]:
            sample(ns.research_root.resolve(),ns.work.resolve(),seed,regime)
