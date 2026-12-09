"""Select schedules on archived training-side results, fit fresh networks, and assess development sensitivity."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import workspace

from scripts.improvement_v2_train import configure_backend, train
from scripts.ps_gain_generation import save_npz
from scripts.ps_gain_generation_analysis import arrays, reference
from scripts.revision_jet_analysis import metrics, quantities, save_csv
from scripts.revision_jet_train import gpu_receipt
from src.constraints.energy_simplex_chart import decode_energy_amount
from src.constraints.weighted_energy_simplex import TorchWeightedSimplex
from src.data.transforms import MaskedStandardizer
from src.evaluation.improvement_v2 import exact_cloud_duplicates, physical_eligibility
from src.models.diffusion import CosineDDPM, PointDenoiser
from src.reproducibility import atomic_json, sha256
from src.samplers.quarter_gain import sample_quarters

CONFIG = workspace.path("configs/jetnet30_mass_tradeoff.json")
DESIGN = json.loads(CONFIG.read_text())
OUT = workspace.path("results/jetnet30_mass_tradeoff")
HIST = workspace.path("results/ps_gain_20261123/generation")
MODEL = workspace.path(DESIGN["settings_template"])
def coordinates():
    """Load model input paths only when a timing operation is requested."""
    return workspace.path(json.loads(MODEL.read_text())["data"])


def read(path):
    return json.loads(path.read_text())


def choose(rows, schedules, family):
    scores = {}
    for name in schedules:
        group = [r for r in rows if r["method"] == f"{family}_equal_{name}" and r["population"] == "band"]
        if sorted(int(r["seed"]) for r in group) != [241201, 241202, 241203]:
            raise ValueError(f"Missing training fits for {name}")
        eligible = all(int(r["feasible"]) == int(r["attempts"]) and int(r["duplicates"]) == 0 for r in group)
        scores[name] = dict(eligible=eligible, mean_sw=float(np.mean([float(r["sw1"]) for r in group])),
                            worst_mass=max(float(r["mass_w1"]) for r in group))
    eligible = [k for k, v in scores.items() if v["eligible"]]
    limit = DESIGN["within_best_training_sw1"] * min(scores[k]["mean_sw"] for k in eligible)
    contenders = [k for k in eligible if scores[k]["mean_sw"] <= limit]
    winner = min(contenders, key=lambda k: (scores[k]["worst_mass"], scores[k]["mean_sw"], k))
    return dict(schedule=winner, gains=schedules[winner], scores=scores, limit=limit)


def freeze():
    files = {"settings": MODEL, "training_scores": HIST / "tune_by_generator.csv",
             "original_selection": HIST / "selection.json", "adaptive_gains": HIST / "adaptive_design.json",
             "sampling_config": workspace.path("configs/ps_gain_generation_20261123.json")}
    for key, path in files.items():
        if sha256(path) != DESIGN[key + "_sha256"]:
            raise ValueError(f"Unexpected input for {key}")
    with files["training_scores"].open() as stream:
        rows = list(csv.DictReader(stream))
    fixed = read(files["sampling_config"])["initial_schedules"]
    adaptive = read(files["adaptive_gains"])["families"]
    original = read(files["original_selection"])["winners"]
    arms = {"PD": ["PD", [0]*4], "Final": ["Final", [0]*4]}
    choices = {}
    for family in ("PSA", "RELAX"):
        schedules = {**fixed, **adaptive[family + "_equal"]["schedules"]}
        if len(schedules) != 12:
            raise ValueError("Expected twelve candidate schedules")
        choice = choose(rows, schedules, family)
        choices[family] = choice
        arms[family + "_original"] = [family, original[family + "_equal"]["gains"]]
        arms[family + "_mass"] = [family, choice["gains"]]
    partitions = read(workspace.path("results/ps_gain_20261123/training/partitions_30.json"))
    provenance = {p: sha256(coordinates() / p) for p in ("train.npz", "validation.npz", "normalizer.json")}
    for role in ("train", "validation"):
        if provenance[role + ".npz"] != partitions["parts"][role]["sha256"]:
            raise ValueError("Coordinate manifest mismatch")
    if provenance["normalizer.json"] != partitions["normalizer"]:
        raise ValueError("Normalizer manifest mismatch")
    receipt = dict(protocol=sha256(CONFIG), source=sha256(Path(__file__)), choices=choices, arms=arms,
                   coordinates=provenance)
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "selection.json"
    if dest.exists() and read(dest) != receipt:
        raise ValueError("A different selection or implementation already exists")
    if not dest.exists():
        atomic_json(dest, receipt)


def sealed():
    r = read(OUT / "selection.json")
    if r["protocol"] != sha256(CONFIG) or r["source"] != sha256(Path(__file__)):
        raise ValueError("Protocol or implementation differs from frozen selection")
    return r


def fit(seed):
    r = sealed()
    path = OUT / f"g{seed}"
    path.mkdir(parents=True, exist_ok=True)
    if (path / "fit/summary.json").exists():
        summary = read(path / "fit/summary.json")
        if summary["status"] == "finished" and summary["checkpoint_sha256"] == sha256(path / "fit/checkpoints/best.pt"):
            return
    hardware = gpu_receipt()
    settings = dict(read(MODEL), seed=seed)
    if sha256(MODEL) != DESIGN["settings_sha256"] or any(sha256(coordinates() / n) != v for n, v in r["coordinates"].items()):
        raise ValueError("Frozen training data or settings changed")
    atomic_json(path / "training.json", dict(settings=settings, hardware=hardware, selection=sha256(OUT / "selection.json")))
    train(settings, path / "fit", resume=(path / "fit/checkpoints/last.pt").exists())


def sample(seed):
    design = sealed()
    path = OUT / f"g{seed}"
    if (path / "samples.json").exists():
        if any(sha256(path / name) != v for name, v in read(path / "samples.json")["files"].items()):
            raise ValueError("Sample file changed")
        return
    hardware = gpu_receipt()
    settings = read(path / "training.json")["settings"]
    configure_backend(settings)
    checkpoint = path / "fit/checkpoints/best.pt"
    fit_report = read(path / "fit/summary.json")
    if fit_report["status"] != "finished" or fit_report["checkpoint_sha256"] != sha256(checkpoint):
        raise ValueError("Incomplete or invalid checkpoint")
    payload = torch.load(checkpoint, weights_only=False, map_location="cpu")
    if payload["weights_kind"] != "ema" or payload["data_sha256"] != design["coordinates"]:
        raise ValueError("Training identity mismatch")
    model = PointDenoiser(**settings["model"]).eval().cuda()
    model.load_state_dict(payload["model"])
    norm = MaskedStandardizer.from_dict(read(coordinates() / "normalizer.json"))
    train_data = arrays(coordinates() / "train.npz", ("mask", "labels", "ids"))
    banks = [np.flatnonzero(train_data["labels"] == 5 + c) for c in range(5)]
    labels = np.tile(np.arange(5), DESIGN["attempts_per_class"])
    indices = np.arange(len(labels)) // 5
    families = {}
    for name, (family, gains) in design["arms"].items():
        families.setdefault((family, tuple(gains)), []).append(name)
    outputs = {k: np.empty((len(labels), 30, 3)) for k in families}
    donors = np.empty(len(labels), int)
    costs = {k: 0. for k in families}
    ddpm = CosineDDPM(100, device="cuda")
    batch = DESIGN["batch_size"]
    for start in range(0, len(labels), batch):
        sl = slice(start, min(start+batch, len(labels)))
        initial, noise = [], []
        for j in range(sl.start, sl.stop):
            rng = np.random.default_rng([DESIGN["noise_seed"], seed, int(labels[j]), int(indices[j])])
            donors[j] = rng.choice(banks[labels[j]])
            initial.append(rng.standard_normal((30, 3)))
            noise.append(rng.standard_normal((100, 30, 3), dtype=np.float32))
        mask = train_data["mask"][donors[sl]].astype(bool)
        m = torch.as_tensor(mask, device="cuda")
        lab = torch.as_tensor(labels[sl] + 5, device="cuda")
        x = torch.as_tensor(np.stack(initial), device="cuda")
        z = torch.as_tensor(np.stack(noise, axis=1), device="cuda")
        projection = TorchWeightedSimplex(norm, m)
        keys = list(families)
        for idx in np.random.default_rng([seed, start]).permutation(len(keys)):
            key = keys[idx]
            torch.cuda.synchronize()
            clock = perf_counter()
            state, _ = sample_quarters(model, ddpm, x, z, m, lab, projection, key[0], key[1])
            outputs[key][sl] = decode_energy_amount(norm.inverse(state.cpu().numpy(), mask), mask)
            torch.cuda.synchronize()
            costs[key] += perf_counter()-clock
    files, aliases, wall = {}, {}, {}
    for k, names in families.items():
        primary = names[0] + ".npz"
        save_npz(path / primary, x=outputs[k], mask=train_data["mask"][donors], labels=labels,
                 ids=100000*labels + indices, mask_source_ids=train_data["ids"][donors])
        files[primary] = sha256(path / primary)
        for name in names:
            aliases[name], wall[name] = primary, costs[k]
    atomic_json(path / "samples.json", dict(files=files, aliases=aliases, seconds=wall, hardware=hardware,
                checkpoint=sha256(checkpoint), selection=sha256(OUT / "selection.json"),
                raw_attempts_per_arm=len(labels), unique_arms=len(families)))


def analyse():
    sealed()
    refs = reference(30, "development")
    rows, contrasts = [], []
    for seed in DESIGN["seeds"]:
        path = OUT / f"g{seed}"
        rec = read(path / "samples.json")
        common = None
        for name, filename in rec["aliases"].items():
            if sha256(path / filename) != rec["files"][filename]:
                raise ValueError("Sample digest mismatch")
            d = arrays(path / filename, ("x", "mask", "labels", "ids", "mask_source_ids"))
            pair = [d[k] for k in ("mask", "labels", "ids", "mask_source_ids")]
            if common is not None:
                for a,b in zip(common, pair):
                    np.testing.assert_array_equal(a,b)
            common = pair
            for cl in range(5):
                take = d["labels"] == cl
                x, mask = d["x"][take], d["mask"][take].astype(bool)
                ok = physical_eligibility(x,mask)
                feat, energy = quantities(x[ok],mask[ok]) if ok.any() else (np.empty((0,6)),np.array([]))
                rows.append(dict(seed=seed, method=name, jet_class=cl, attempts=len(x), physical=int(ok.sum()),
                                 feasible=int((abs(energy-1)<=2e-8).sum()), duplicates=exact_cloud_duplicates(x,mask),
                                 **metrics(feat, refs[cl], "band")))
        for candidate in ("PSA_original", "PSA_mass"):
            a = [r for r in rows if r["seed"]==seed and r["method"]==candidate]
            for control in rec["aliases"]:
                if candidate==control:
                    continue
                b = [r for r in rows if r["seed"]==seed and r["method"]==control]
                sw = lambda v: np.mean([r["sw1"] for r in v])
                contrasts.append(dict(seed=seed, candidate=candidate, control=control,
                    gain_percent=float(100*(1-sw(a)/sw(b))),
                    winning_classes=sum(x["sw1"]<y["sw1"] for x,y in zip(a,b)),
                    mass_difference=float(np.mean([x["mass_w1"]-y["mass_w1"] for x,y in zip(a,b)])),
                    coverage_difference=float(np.mean([x["coverage"]-y["coverage"] for x,y in zip(a,b)]))))
    save_csv(OUT / "by_class.csv", rows)
    save_csv(OUT / "contrasts.csv", contrasts)
    atomic_json(OUT / "analysis.json", dict(population="reused JetNet30 development energy band",
        reference_sha256=sha256(workspace.path("data/processed/jetnet30_fiveclass/validation.npz")),
        reference_counts=[len(r["band"]) for r in refs], protocol_sha256=sha256(CONFIG),
        selection_sha256=sha256(OUT / "selection.json"), scores_sha256=sha256(OUT / "by_class.csv"),
        contrasts_sha256=sha256(OUT / "contrasts.csv"),
        receipts={s: sha256(OUT / f"g{s}/samples.json") for s in DESIGN["seeds"]}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "fit", "sample", "analyse"])
    p.add_argument("--seed", type=int, choices=DESIGN["seeds"])
    args = p.parse_args()
    if args.stage in ("fit", "sample") and args.seed is None:
        p.error("--seed required")
    if args.stage == "freeze":
        freeze()
    elif args.stage == "fit":
        fit(args.seed)
    elif args.stage == "sample":
        sample(args.seed)
    else:
        analyse()
