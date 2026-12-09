"""Registered transfer of shared-proposal feedback across retained-energy targets and a box."""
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

from scripts.improvement_v2_train import configure_backend
from scripts.ps_gain_generation import save_npz
from scripts.revision_jet_train import gpu_receipt
from src.constraints.energy_simplex_chart import decode_energy_amount
from src.constraints.weighted_energy_simplex import TorchWeightedSimplex, weighted_simplex
from src.data.transforms import MaskedStandardizer
from src.models.diffusion import CosineDDPM, PointDenoiser
from src.reproducibility import atomic_json, sha256
from src.samplers.lazy_quarter_gain import sample_lazy_quarters
from src.samplers.quarter_gain import sample_quarters


OUT = workspace.path("results/dictamen_breadth")
CONFIG = workspace.path("configs/dictamen_breadth.json")
PLAN = json.loads(CONFIG.read_text())
COORD = workspace.path("runs/ps_gain_20261123/cap30/coordinates")
DATA = workspace.path("data/processed/jetnet30_fiveclass")
FAMILIES = ("Final", "PD", "PSA", "RELAX")
CLASSES = PLAN["classes"]


def read(path):
    return json.loads(path.read_text())


def files_for_fit(seed):
    old = workspace.path("runs/ps_gain_20261123/cap30") / f"g{seed}"
    newer = workspace.path("results/jetnet30_mass_tradeoff") / f"g{seed}"
    folder = old if old.is_dir() else newer
    settings = read(old / "settings.json") if old.is_dir() else read(newer / "training.json")["settings"]
    return settings, folder / "fit/checkpoints/best.pt", folder / "fit/summary.json"


def fit_data():
    with np.load(COORD / "train.npz", allow_pickle=False) as source:
        all_ids = source["ids"][source["labels"] < 5]
    with np.load(DATA / "train.npz", allow_pickle=False) as source:
        ix = np.flatnonzero(np.isin(source["ids"], all_ids))
        data = {k: source[k][ix] for k in ("x", "mask", "labels", "ids")}
    if len(ix) != len(set(all_ids)) or len(ix) != len(all_ids):
        raise ValueError("Class-token fit ID inventory does not match raw training rows")
    return data


def freeze():
    from src.data.jetnet import inspect_schema, make_splits

    if sha256(CONFIG) != (OUT / "design.sha256").read_text().split()[0]:
        raise ValueError("Experimental design changed")
    manifest = read(DATA / "manifest.json")
    if sha256(DATA / "train.npz") != manifest["derived"]["train"]["file_sha256"]:
        raise ValueError("Native training data changed")
    fit = fit_data()
    rows = {}
    hashes = {}
    for p in [CONFIG, Path(__file__), COORD/"normalizer.json", COORD/"train.npz", DATA/"train.npz",
              workspace.path("src/samplers/lazy_quarter_gain.py"), workspace.path("src/samplers/quarter_gain.py"),
              workspace.path("src/constraints/weighted_energy_simplex.py"), workspace.path("src/models/diffusion.py"),
              workspace.path("scripts/revision_jet_analysis.py")]:
        hashes[str(workspace.relative(p))] = sha256(p)
    for seed in PLAN["fits"]:
        _, weights, history = files_for_fit(seed)
        if read(history)["checkpoint_sha256"] != sha256(weights) or read(history)["status"] != "finished":
            raise ValueError(f"Invalid model for {seed}")
        hashes[str(workspace.relative(weights))] = sha256(weights)
    lo, hi = PLAN["reference_ordinals"]
    for c in CLASSES:
        raw = workspace.path(f"data/raw/jetnet30/{c}.hdf5")
        props = manifest["sources"][raw.name]
        if raw.stat().st_size != props["size_bytes"] or raw.stat().st_mode & 0o222:
            raise ValueError(f"Changed read-only JetNet source for {c}")
        if inspect_schema(raw) != props["schema"]:
            raise ValueError(f"Schema changed for {c}")
        split_path = workspace.path(f"data/processed/splits_seed20261002/{c}_row_indices.npz")
        hashes[str(workspace.relative(split_path))] = sha256(split_path)
        native = make_splits(props["schema"]["particle_features"]["shape"][0], c)
        with np.load(split_path) as ids:
            for k, assignment in native.items():
                np.testing.assert_array_equal(assignment, ids[k])
            selected = ids["validation"][lo:hi]
            if len(selected) != hi-lo or any(np.intersect1d(selected, excluded).size for excluded in
                    (ids["train"], ids["test"], ids["validation"][:lo])):
                raise ValueError("Development slice contains invalid or duplicate identities")
        if set(f"{c}:{n}" for n in selected) & set(fit["ids"]):
            raise ValueError("Development and fitting IDs intersect")
        rows[c] = selected.tolist()
    destination = OUT / "freeze.json"
    dates = read(destination)["time_utc"] if destination.exists() else datetime.now(timezone.utc).isoformat()
    record = dict(time_utc=dates, inputs_sha256=hashes, selected_validation_native_indices=rows,
                  test_features_read=False, development_features_read=False)
    if destination.exists():
        if read(destination) != record:
            raise ValueError("Would replace previous freeze")
    else:
        atomic_json(destination, record)


class TransferProjector(TorchWeightedSimplex):
    """Exact Euclidean projection, or a positive-share rescaling on the specified support."""
    def __init__(self, normalizer, mask, target, geometry):
        super().__init__(normalizer, mask)
        self.target = target
        self.geometry = geometry
        self.fallbacks = torch.zeros((), dtype=torch.int64, device=mask.device)
        if target is not None and (target <= 0 or not np.isfinite(target)):
            raise ValueError("The energy target must be finite and positive")
        if geometry not in ("uniform", "share") or (target is None and geometry != "uniform"):
            raise ValueError("Unknown projector or duplicate box geometry")

    def __call__(self, state, forward_index):
        state = state.double()
        if self.target is not None:
            amounts = state[..., 2] * self.std[2] + self.mean[2]
            euclidean = weighted_simplex(amounts, self.unit, self.mask, target=self.target)
            if self.geometry == "share":
                base = torch.where(self.mask, amounts.clamp_min(0), 0.)
                total = base.sum(-1, keepdim=True)
                positive = total > 0
                share = self.target * base / torch.where(positive, total, 1.)
                energies = torch.where(positive, share, euclidean)
                self.fallbacks += (~positive).sum()
            else:
                energies = euclidean
            state = torch.cat((state[..., :2], ((energies-self.mean[2])/self.std[2])[..., None]), -1)
        return torch.where(self.mask[..., None], torch.clamp(state, min=self.lo, max=self.hi), 0.)


def arms(target):
    geometries = ["uniform"] if target is None else ["uniform", "share"]
    return [("U", "uniform", "U")] + [(f"{geom}_{family}", geom, family)
        for geom in geometries for family in FAMILIES]


def prepare_attempts(fit, target, seed):
    labels = np.tile(np.arange(len(CLASSES)), PLAN["attempts_per_class"])
    energy = (fit["x"][..., 2].astype(float) * np.cosh(fit["x"][..., 0].astype(float)) * fit["mask"]).sum(1)
    eligible = np.ones(len(energy), bool) if target is None else abs(energy-target) <= PLAN["energy_halfwidth"]
    banks = [np.flatnonzero(eligible & (fit["labels"] == i)) for i in range(len(CLASSES))]
    donors = [np.random.default_rng([PLAN["fresh_noise_seed"], seed, int(c), j//len(CLASSES), 1]).choice(banks[c])
              for j,c in enumerate(labels)]
    return labels, np.asarray(donors), [len(b) for b in banks]


def sample(seed, regime):
    freeze_record = read(OUT / "freeze.json")
    path = OUT / f"g{seed}" / regime
    path.mkdir(parents=True, exist_ok=True)
    receipt = path / "samples.json"
    if receipt.exists():
        existing = read(receipt)
        if existing["freeze_sha256"] != sha256(OUT/"freeze.json") or any(sha256(path/k)!=v for k,v in existing["files"].items()):
            raise ValueError("Previous outputs no longer match receipt")
        return
    for key in (str(workspace.relative(CONFIG)), str(workspace.relative(Path(__file__)))):
        if sha256(workspace.path(key)) != freeze_record["inputs_sha256"][key]:
            raise ValueError("Code or protocol differs from freeze")
    target = PLAN["regimes"][regime]
    hardware = gpu_receipt()
    settings, weights, _ = files_for_fit(seed)
    if sha256(weights) != freeze_record["inputs_sha256"][str(workspace.relative(weights))]:
        raise ValueError("Weights differ from freeze")
    configure_backend(settings)
    checkpoint = torch.load(weights, weights_only=False, map_location="cpu")
    if checkpoint["weights_kind"] != "ema":
        raise ValueError("Expected archived EMA weights")
    model = PointDenoiser(**settings["model"]).eval().cuda()
    model.load_state_dict(checkpoint["model"])
    ddpm = CosineDDPM(100, device="cuda")
    norm = MaskedStandardizer.from_dict(read(COORD/"normalizer.json"))
    fit = fit_data()
    labs, donors, donor_counts = prepare_attempts(fit, target, seed)
    mask = fit["mask"][donors]
    modes = arms(target)
    clouds = {name: np.empty((len(labs), 30, 3)) for name, _, _ in modes}
    timings = []
    batch = PLAN["batch_size"]
    for start in range(0, len(labs), batch):
        end = min(start+batch,len(labs))
        selected = slice(start,end)
        initial, noise = [], []
        for j in range(start,end):
            rng = np.random.default_rng([PLAN["fresh_noise_seed"], seed, int(labs[j]), j//len(CLASSES), 2])
            initial.append(rng.standard_normal((30,3)))
            noise.append(rng.standard_normal((100,30,3),dtype=np.float32))
        x = torch.as_tensor(np.stack(initial),device="cuda")
        z = torch.as_tensor(np.stack(noise,axis=1),device="cuda")
        m = torch.as_tensor(mask[selected],device="cuda")
        labels = torch.as_tensor(labs[selected],device="cuda")
        run_order = np.random.default_rng([273083,seed,start]).permutation(len(modes))
        for index in run_order:
            name, geometry, fam = modes[index]
            project = TransferProjector(norm,m,target,geometry)
            routine = sample_lazy_quarters if fam in ("PSA","RELAX") else sample_quarters
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t = perf_counter()
            state, nproj = routine(model, ddpm, x, z, m, labels, project, fam, PLAN["quarter_gains"])
            clouds[name][selected] = decode_energy_amount(norm.inverse(state.cpu().numpy(),mask[selected]),mask[selected])
            torch.cuda.synchronize()
            timings.append(dict(arm=name, first_attempt=start, count=end-start, seconds=perf_counter()-t,
                projections=nproj, share_zero_support=int(project.fallbacks), peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()))
    names = {}
    for name, cloud in clouds.items():
        file = path / (name+".npz")
        save_npz(file,x=cloud,mask=mask,labels=labs,ids=100000*labs+np.arange(len(labs))//len(CLASSES),
                 mask_source_ids=fit["ids"][donors])
        names[file.name] = sha256(file)
    atomic_json(receipt,dict(seed=seed,regime=regime,files=names,timings=timings,hardware=hardware,
        freeze_sha256=sha256(OUT/"freeze.json"),weights=sha256(weights),donor_counts=donor_counts))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["freeze", "sample"])
    cli.add_argument("--seed",type=int, choices=PLAN["fits"])
    cli.add_argument("--regime", choices=PLAN["regimes"])
    args = cli.parse_args()
    if args.stage=="freeze":
        freeze()
    elif args.seed is not None and args.regime is not None:
        sample(args.seed,args.regime)
    else:
        cli.error("sample requires --seed and --regime")
