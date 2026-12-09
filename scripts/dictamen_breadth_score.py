"""Frozen development scoring, with native-ID checks before particle feature access."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import workspace

import h5py
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from scripts.dictamen_breadth import OUT, CONFIG, DATA, PLAN, CLASSES, arms, fit_data, prepare_attempts, read
from scripts.ps_gain_generation import save_npz
from scripts.revision_jet_analysis import quantities, metrics, save_csv
from src.data.jetnet import make_splits
from src.evaluation.improvement_v2 import exact_cloud_duplicates, physical_eligibility
from src.reproducibility import atomic_json, sha256


def seal_analysis():
    info = {"design":sha256(CONFIG), "scoring_code":sha256(Path(__file__)),
            "sampling_freeze":sha256(OUT/"freeze.json"),
            "other_sources":{str(workspace.relative(p)):sha256(p) for p in [
                workspace.path("scripts/revision_jet_analysis.py"), workspace.path("src/physics/kinematics.py"),
                workspace.path("src/evaluation/improvement_v2.py"), workspace.path("scripts/dictamen_breadth.py")]}}
    path = OUT/"scoring_freeze.json"
    if path.exists():
        record = read(path)
        if {k:record[k] for k in info} != info:
            raise ValueError("Scoring contract differs from frozen version")
    else:
        atomic_json(path,dict(info,utc=datetime.now(timezone.utc).isoformat()))


def materialize_validation():
    seal_analysis()
    archive = OUT/"validation.npz"
    receipt = OUT/"validation.json"
    if receipt.exists():
        record = read(receipt)
        if record["file_sha256"] != sha256(archive) or record["scoring_freeze"] != sha256(OUT/"scoring_freeze.json"):
            raise ValueError("Materialized reference provenance mismatch")
        return
    freeze = read(OUT/"freeze.json")
    manifest = read(DATA/"manifest.json")
    lo, hi = PLAN["reference_ordinals"]
    chunks = []
    for cl,c in enumerate(CLASSES):
        path = workspace.path(f"data/raw/jetnet30/{c}.hdf5")
        meta = manifest["sources"][path.name]
        sizes = meta["schema"]["particle_features"]["shape"]
        native = make_splits(sizes[0], c)
        rows = np.array(freeze["selected_validation_native_indices"][c])
        np.testing.assert_array_equal(rows, native["validation"][lo:hi])
        if np.intersect1d(rows, native["test"]).size or np.intersect1d(rows,native["train"]).size:
            raise ValueError("Non-validation row requested")
        if path.is_symlink() or path.stat().st_mode & 0o222 or path.stat().st_size != meta["size_bytes"]:
            raise ValueError("Raw data identity changed")
        order = np.argsort(rows)
        with h5py.File(path,"r") as raw:
            data = raw["particle_features"][rows[order]][np.argsort(order)]
        if not np.isin(data[...,3], [0,1]).all():
            raise ValueError("Invalid native mask")
        chunks.append(dict(x=data[...,:3], mask=data[...,3].astype(bool), labels=np.full(len(rows),cl),
                           ids=np.array([f"{c}:{r}" for r in rows])))
    collected = {k:np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]}
    if len(np.unique(collected["ids"])) != len(CLASSES)*(hi-lo):
        raise ValueError("Expected a unique ID per evaluation row")
    save_npz(archive, **collected)
    atomic_json(receipt,dict(utc=datetime.now(timezone.utc).isoformat(),file_sha256=sha256(archive),
                             rows=len(collected["ids"]), ordinals=[lo,hi],test_features_read=False,
                             scoring_freeze=sha256(OUT/"scoring_freeze.json")))


def get_references(fit):
    with np.load(OUT/"validation.npz") as raw:
        mask = raw["mask"]
        x = raw["x"]
        ok = physical_eligibility(x, mask)
        features, energy = quantities(x[ok].astype(float), mask[ok])
        labels = raw["labels"][ok]
    train, _ = quantities(fit["x"].astype(float),fit["mask"])
    refs = {}
    for cl in range(len(CLASSES)):
        local = train[fit["labels"] == cl]
        center, scale = local.mean(0), local.std(0)
        z = (local-center)/scale
        radius = np.median(cKDTree(z).query(z,k=2)[0][:,1])
        direction = np.random.default_rng([231159,cl]).normal(size=(64,6))
        direction /= np.linalg.norm(direction,axis=1,keepdims=True)
        for regime,target in PLAN["regimes"].items():
            use = labels == cl
            if target is not None:
                use &= abs(energy-target) <= PLAN["energy_halfwidth"]
            if np.count_nonzero(use) < 2:
                raise ValueError(f"Insufficient matching reference rows for {regime} class {cl}")
            refs[regime,cl] = dict(target=features[use],center=center,scale=scale,
                                  threshold=radius,directions=direction)
    return refs


def score(fit, refs, seed, regime):
    target = PLAN["regimes"][regime]
    folder = OUT/f"g{seed}"/regime
    receipt = read(folder/"samples.json")
    if receipt["freeze_sha256"] != sha256(OUT/"freeze.json"):
        raise ValueError("Incorrect sampling freeze")
    labels, donors, bank = prepare_attempts(fit,target,seed)
    if bank != receipt["donor_counts"]:
        raise ValueError("Donor counts differ from generation")
    class_ids = np.arange(len(labels))//len(CLASSES) + 100000*labels
    rows, rejected = [], []
    for key,geom,family in arms(target):
        f = folder/(key+".npz")
        if sha256(f) != receipt["files"][f.name]:
            raise ValueError("Changed generated clouds")
        with np.load(f) as d:
            cloud, mask = d["x"],d["mask"]
            for k,expected in [("mask",fit["mask"][donors]),("ids",class_ids),("labels",labels),
                               ("mask_source_ids",fit["ids"][donors])]:
                np.testing.assert_array_equal(d[k],expected)
        logs = [r for r in receipt["timings"] if r["arm"]==key]
        if sum(r["count"] for r in logs) != len(labels):
            raise ValueError("Missing runtime")
        nfe = 100
        num_proj = {r["projections"] for r in logs}
        if len(num_proj) != 1:
            raise ValueError("Inconsistent projection counts")
        wall = sum(r["seconds"] for r in logs)
        for c in range(len(CLASSES)):
            active = labels==c
            x,m = cloud[active],mask[active]
            physical = physical_eligibility(x,m)
            if physical.any():
                feat, energy = quantities(x[physical],m[physical])
            else:
                feat, energy = np.empty((0,6)),np.array([])
            feasible = len(energy) if target is None else int((abs(energy-target)<=PLAN["energy_atol"]).sum())
            row = dict(seed=seed,regime=regime,geometry=geom,arm=family,jet_class=CLASSES[c],
                       attempts=len(x),physical=int(physical.sum()),feasible=feasible,
                       duplicates=exact_cloud_duplicates(x,m),
                       maximum_energy_error=float(np.max(abs(energy-target))) if len(energy) and target is not None else None,
                       projections_per_attempt=next(iter(num_proj)),nfe_per_attempt=nfe, seconds_per_attempt=wall/len(labels),
                       peak_allocated_bytes=max(r["peak_cuda_allocated_bytes"] for r in logs))
            ref = refs[regime,c]
            rows.append(dict(row,**metrics(feat,ref,"target")))
            if family=="U" and target is not None:
                kept = abs(energy-target)<=PLAN["energy_halfwidth"]
                rejected.append(dict(row,**metrics(feat[kept],ref,"target")))
    return rows,rejected


def compare(rows):
    keyed = {(r["seed"],r["regime"],r["geometry"],r["arm"],r["jet_class"]):r for r in rows}
    result=[]
    for regime,target in PLAN["regimes"].items():
        for geom in (["uniform"] if target is None else ["uniform","share"]):
            for control in ["PD","Final","RELAX","U"]+(["PSA_uniform"] if geom=="share" else []):
                arm=control if control!="PSA_uniform" else "PSA"
                ctrlgeom="uniform" if control in ("PSA_uniform","U") else geom
                for seed in PLAN["fits"]:
                    a=[keyed[seed,regime,geom,"PSA",c] for c in CLASSES]
                    b=[keyed[seed,regime,ctrlgeom,arm,c] for c in CLASSES]
                    if any(r["sw1"] is None for r in a+b):
                        raise ValueError("Empty primary shape cell")
                    def avg(ensemble, key):
                        return float(np.mean([r[key] for r in ensemble]))
                    result.append(dict(seed=seed,regime=regime,geometry=geom,control=control,
                        sw1_candidate=avg(a,"sw1"),sw1_control=avg(b,"sw1"),
                        gain=100*(1-avg(a,"sw1")/avg(b,"sw1")),
                        wins=sum(x["sw1"]<y["sw1"] for x,y in zip(a,b)),
                        mass_difference=avg(a,"mass_w1")-avg(b,"mass_w1"),
                        coverage_difference=avg(a,"coverage")-avg(b,"coverage"),
                        candidate_feasible=sum(r["feasible"] for r in a),candidate_attempts=sum(r["attempts"] for r in a),
                        candidate_duplicates=sum(r["duplicates"] for r in a),
                        time_ratio=a[0]["seconds_per_attempt"]/b[0]["seconds_per_attempt"]))
    return result


def analyze():
    materialize_validation()
    fit=fit_data()
    refs=get_references(fit)
    rows,rejection=[],[]
    for seed in PLAN["fits"]:
        for regime in PLAN["regimes"]:
            a,b=score(fit,refs,seed,regime)
            rows.extend(a)
            rejection.extend(b)
    paired=compare(rows)
    save_csv(OUT/"by_class.csv",rows)
    save_csv(OUT/"u_rejection.csv",rejection)
    save_csv(OUT/"contrasts.csv",paired)
    gates={}
    for geom in ["uniform","share"]:
        for control in ["PD","Final","RELAX"]:
            matched=[r for r in paired if r["control"]==control and r["geometry"]==("uniform" if r["regime"]=="box" else geom)]
            result={}
            for regime in PLAN["regimes"]:
                rr=[r for r in matched if r["regime"]==regime]
                if len(rr)!=len(PLAN["fits"]):
                    raise ValueError("Missing fit in decision")
                all_valid=all(r["candidate_feasible"]==r["candidate_attempts"] and r["candidate_duplicates"]==0 for r in rr)
                result[regime]=dict(all_valid=all_valid,mean_gain=float(np.mean([r["gain"] for r in rr])),
                    shape=all_valid and all(r["gain"]>0 for r in rr) and float(np.mean([r["gain"] for r in rr]))>=5,
                    mass=all(r["mass_difference"]<0.001 for r in rr),coverage=all(r["coverage_difference"]>=-.05 for r in rr))
            gates[geom+"_"+control]=dict(regimes=result,shape_all=all(r["shape"] for r in result.values()),
                joint_mass_coverage_all=all(r["shape"] and r["mass"] and r["coverage"] for r in result.values()))
    sums={k:sum(r[k] for r in rows) for k in ("attempts","physical","feasible","duplicates")}
    atomic_json(OUT/"analysis.json",dict(sums=sums, energy_tolerance=PLAN["energy_atol"],
        runtime_receipts={f"{seed}/{regime}":sha256(OUT/f"g{seed}"/regime/"samples.json") for seed in PLAN["fits"] for regime in PLAN["regimes"]},
        scores_sha256=sha256(OUT/"by_class.csv"),rejection_sha256=sha256(OUT/"u_rejection.csv"),
        contrasts_sha256=sha256(OUT/"contrasts.csv"),reference_sha256=sha256(OUT/"validation.npz"),
        scoring_freeze=sha256(OUT/"scoring_freeze.json"),gates=gates))
    print(json.dumps(sums))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["freeze","reference","score"])
    args=p.parse_args()
    with threadpool_limits(limits=1):
        if args.action=="freeze": seal_analysis()
        elif args.action=="reference": materialize_validation()
        else: analyze()
