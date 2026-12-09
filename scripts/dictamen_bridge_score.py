"""Compare all registered projection arms on the common fresh development reference."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import workspace

import numpy as np
from threadpoolctl import threadpool_limits

from scripts import dictamen_breadth as transfer
from scripts.dictamen_breadth_score import get_references
from scripts.dictamen_bridge import OUT, CONFIG, PLAN
from scripts.revision_jet_analysis import metrics,quantities,save_csv
from src.evaluation.improvement_v2 import exact_cloud_duplicates,physical_eligibility
from src.reproducibility import atomic_json,sha256

PRIMARY=("PD_bridge","Final","RELAX_bridge","PSA_static")
SECONDARY=("PD_static","RELAX_static")


def seal():
    paths=[CONFIG,OUT/"freeze.json",Path(__file__),workspace.path("scripts/dictamen_breadth_score.py"),
           workspace.path("scripts/revision_jet_analysis.py"),workspace.path("src/evaluation/improvement_v2.py"),transfer.OUT/"validation.json"]
    rec=dict(input_sha256={str(workspace.relative(p)):sha256(p) for p in paths},
             primary=list(PRIMARY),secondary=list(SECONDARY),
             secondary_cost_check="Within the five locally timed arms only, shortest common completed wall-clock budget, whole balanced prefix batches. Same shape estimator. Original four comparative tests stay at 100 NFE. Timing is descriptive.")
    p=OUT/"scoring_freeze.json"
    if p.exists():
        old=transfer.read(p)
        if any(old[k]!=v for k,v in rec.items()):
            raise ValueError("Changed scoring contract")
    else:
        atomic_json(p,dict(rec,utc=datetime.now(timezone.utc).isoformat()))


def per_cell(x,m,target,reference,logs,quota,all_count):
    valid=physical_eligibility(x,m)
    feat,energy=quantities(x[valid],m[valid]) if valid.any() else (np.empty((0,6)),np.array([]))
    feasible=np.ones(len(energy),bool) if target is None else np.abs(energy-target)<=transfer.PLAN["energy_atol"]
    dt=sum(r["seconds"] for r in logs)
    counts={r["projections"] for r in logs}
    if len(counts)!=1 or sum(r["count"] for r in logs)!=all_count:
        raise ValueError("Batch logs do not account for all attempts")
    row=dict(attempts=len(x),physical=int(valid.sum()),feasible=int(feasible.sum()),duplicates=exact_cloud_duplicates(x,m),
             max_energy_residual=float(np.max(np.abs(energy-target))) if target is not None and len(energy) else None,
             seconds_per_attempt=dt/all_count,seconds_per_valid=dt/all_count*len(x)/int(feasible.sum()) if feasible.any() else None,
             peak_bytes=max(r["peak_cuda_allocated_bytes"] for r in logs),nfe=100,projections=next(iter(counts)))
    row.update(metrics(feat,reference,"target"))
    if quota:
        subset=physical_eligibility(x[:quota],m[:quota])
        feats=quantities(x[:quota][subset],m[:quota][subset])[0] if subset.any() else np.empty((0,6))
        row.update(clock_quota=quota,clock_sw1=metrics(feats,reference,"target")["sw1"])
    else:
        row.update(clock_quota=None,clock_sw1=None)
    return row


def arm_data(folder,receipt,filename,expected):
    path=folder/(filename+".npz")
    if sha256(path)!=receipt["files"][path.name]:
        raise ValueError("Changed array "+str(path))
    with np.load(path,allow_pickle=False) as data:
        for key,value in expected.items():
            np.testing.assert_array_equal(data[key],value)
        return data["x"]


def score_fit(seed,regime,fit,refs):
    folder=OUT/f"g{seed}"/regime
    base=transfer.OUT/f"g{seed}"/regime
    original=transfer.read(base/"samples.json")
    receipt=transfer.read(folder/"samples.json")
    if receipt["weights"]!=original["weights"] or receipt["freeze_sha256"]!=sha256(OUT/"freeze.json"):
        raise ValueError("Unmatched fit")
    target=transfer.PLAN["regimes"][regime]
    labels,donors,bank=transfer.prepare_attempts(fit,target,seed)
    if original["donor_counts"]!=bank or receipt["donor_counts"]!=bank:
        raise ValueError("Training donor bank mismatch")
    ids=100000*labels+np.arange(len(labels))//len(transfer.CLASSES)
    mask=fit["mask"][donors]
    expected=dict(labels=labels,ids=ids,mask=mask,mask_source_ids=fit["ids"][donors])
    arms=PLAN["arms"]
    times={a:sorted([r for r in receipt["timings"] if r["arm"]==a],key=lambda r:r["first_attempt"]) for a in arms}
    clock=min(sum(t["seconds"] for t in ts) for ts in times.values())
    rows=[]
    matched=0
    for arm in list(arms)+list(SECONDARY):
        if arm in arms:
            x=arm_data(folder,receipt,arm,expected)
            if arm in ("Final","PSA_static"):
                key="uniform_Final" if arm=="Final" else "uniform_PSA"
                check=arm_data(base,original,key,expected)
                np.testing.assert_array_equal(x,check)
                matched+=len(x)
            records=times[arm]
            cumulative=np.cumsum([t["seconds"] for t in records])
            batches=np.searchsorted(cumulative,clock+1e-9,side="right")
            quota=int(sum(t["count"] for t in records[:batches]))//len(transfer.CLASSES)
            if quota==0:
                raise ValueError("No full balanced batch in common time")
        else:
            key="uniform_"+arm.split("_")[0]
            x=arm_data(base,original,key,expected)
            records=[r for r in original["timings"] if r["arm"]==key]
            quota=None
        for ci,c in enumerate(transfer.CLASSES):
            selected=labels==ci
            row=dict(seed=seed,regime=regime,arm=arm,jet_class=c)
            row.update(per_cell(x[selected],mask[selected],target,refs[regime,ci],records,quota,len(labels)))
            rows.append(row)
    return rows,matched


def contrasts(rows):
    got={(r["seed"],r["regime"],r["arm"],r["jet_class"]):r for r in rows}
    res=[]
    for seed in transfer.PLAN["fits"]:
        for regime in PLAN["regimes"]:
            a=[got[seed,regime,"PSA_bridge",c] for c in transfer.CLASSES]
            for control in PRIMARY+SECONDARY:
                b=[got[seed,regime,control,c] for c in transfer.CLASSES]
                def avg(group,field): return float(np.mean([r[field] for r in group]))
                shape_a,shape_b=avg(a,"sw1"),avg(b,"sw1")
                res.append(dict(seed=seed,regime=regime,control=control,sw1=shape_a,control_sw1=shape_b,
                    gain=100*(1-shape_a/shape_b),class_wins=sum(x["sw1"]<y["sw1"] for x,y in zip(a,b)),
                    mass_delta=avg(a,"mass_w1")-avg(b,"mass_w1"),coverage_delta=avg(a,"coverage")-avg(b,"coverage"),
                    feasible=sum(r["feasible"] for r in a),attempts=sum(r["attempts"] for r in a),
                    duplicates=sum(r["duplicates"] for r in a),time_ratio=a[0]["seconds_per_attempt"]/b[0]["seconds_per_attempt"],
                    common_time_gain=100*(1-avg(a,"clock_sw1")/avg(b,"clock_sw1")) if control in PRIMARY else None))
    return res


def decisions(pairs):
    result={}
    for control in PRIMARY+SECONDARY:
        by={}
        for regime in PLAN["regimes"]:
            rr=[r for r in pairs if r["control"]==control and r["regime"]==regime]
            if len(rr)!=len(transfer.PLAN["fits"]):
                raise ValueError("Missing fit")
            win=np.array([r["gain"] for r in rr])
            mc=np.array([r["mass_delta"] for r in rr])
            cov=np.array([r["coverage_delta"] for r in rr])
            feasible=all(r["feasible"]==r["attempts"] and r["duplicates"]==0 for r in rr)
            by[regime]=dict(mean_gain=float(win.mean()),range_gain=[float(win.min()),float(win.max())],wins_fit=int((win>0).sum()),
                wins_class=sum(r["class_wins"] for r in rr),mean_mass=float(mc.mean()),mean_coverage=float(cov.mean()),
                shape=bool(feasible and (win>0).all() and win.mean()>=5),
                mean_clock_gain=float(np.mean([r["common_time_gain"] for r in rr])) if control in PRIMARY else None,
                margins=bool((mc<=.001).all() and (cov>=-.05).all()), mean_time_ratio=float(np.mean([r["time_ratio"] for r in rr])))
        result[control]=dict(by_regime=by,broad_shape=all(r["shape"] for r in by.values()),
                             broad_joint=all(r["shape"] and r["margins"] for r in by.values()))
    return result


def analyze():
    seal()
    path=OUT/"analysis.json"
    if path.exists(): raise FileExistsError(path)
    if sha256(transfer.OUT/"validation.npz")!=transfer.read(transfer.OUT/"validation.json")["file_sha256"]:
        raise ValueError("Validation file differs from the sealed transfer reference")
    fit=transfer.fit_data()
    refs=get_references(fit)
    rows=[]
    bitwise=0
    receipts={}
    for seed in transfer.PLAN["fits"]:
        for regime in PLAN["regimes"]:
            more,count=score_fit(seed,regime,fit,refs)
            rows+=more
            bitwise+=count
            for campaign in (OUT,transfer.OUT):
                p=campaign/f"g{seed}"/regime/"samples.json"
                receipts[str(workspace.relative(p))]=sha256(p)
    paired=contrasts(rows)
    for p,data in [(OUT/"by_class.csv",rows),(OUT/"contrasts.csv",paired)]:
        if p.exists(): raise FileExistsError(p)
        save_csv(p,data)
    full=[r for r in rows if r["arm"] in PLAN["arms"]]
    cells=[r for r in rows if r["arm"]=="PSA_bridge"]
    atomic_json(path,dict(jobs=receipts,comparators=decisions(paired),
        exact_reproduction_static_and_final=bitwise,study_attempts=sum(r["attempts"] for r in full),
        study_feasible=sum(r["feasible"] for r in full),study_duplicates=sum(r["duplicates"] for r in full),
        bridge_psa_feasible=sum(r["feasible"] for r in cells),bridge_psa_attempts=sum(r["attempts"] for r in cells),
        bridge_psa_duplicates=sum(r["duplicates"] for r in cells),max_energy_residual=max(r["max_energy_residual"] or 0 for r in cells),
        scoring_freeze=sha256(OUT/"scoring_freeze.json"),scores_sha256=sha256(OUT/"by_class.csv"),
        contrasts_sha256=sha256(OUT/"contrasts.csv")))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["freeze","score"])
    args=cli.parse_args()
    with threadpool_limits(limits=1):
        seal() if args.stage=="freeze" else analyze()
