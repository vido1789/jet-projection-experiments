"""Exploratory paired bootstrap of share-preserving PS-A versus PD across three energies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter, process_time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import workspace

import numpy as np
from threadpoolctl import threadpool_limits
from scripts.dictamen_breadth import OUT, PLAN, CLASSES, fit_data
from scripts.dictamen_breadth_score import get_references
from scripts.ps_gain_paired_intervals import transport, integrate
from scripts.revision_jet_analysis import quantities,save_csv
from src.evaluation.improvement_v2 import physical_eligibility
from src.reproducibility import sha256,atomic_json

CONFIG=workspace.path("configs/dictamen_breadth_uncertainty.json")
UNC=json.loads(CONFIG.read_text())
N=UNC["replicates"]
REGIMES=UNC["regimes"]
ARM_NAMES=["PSA","PD"]


def freeze():
    files=[CONFIG,Path(__file__),OUT/"by_class.csv", OUT/"contrasts.csv",OUT/"validation.npz",
           OUT/"analysis.json",OUT/"independent.json",workspace.path("scripts/ps_gain_paired_intervals.py"),
           workspace.path("scripts/dictamen_breadth_score.py"), workspace.path("scripts/revision_jet_analysis.py")]
    sig={str(workspace.relative(f)):sha256(f) for f in files}
    rec=OUT/"uncertainty_freeze.json"
    if rec.exists():
        if json.loads(rec.read_text())["hashes"] != sig:
            raise ValueError("Bootstrap sources or evidence changed")
    else:
        atomic_json(rec,dict(utc=datetime.now(timezone.utc).isoformat(),hashes=sig,design_after_point_estimates=True))


def weights(n, seed):
    if n<1: raise ValueError("Empty bootstrap stratum")
    out=np.empty((N+1,n),dtype=np.int32)
    out[0]=1
    out[1:]=np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=N)
    return out


def ref_draws(ref):
    with np.load(OUT/"validation.npz") as d:
        x,m,l=d["x"],d["mask"],d["labels"]
        ok=physical_eligibility(x,m)
        values,e=quantities(x[ok].astype(float),m[ok])
        l=l[ok]
    zipped={}
    for c in range(5):
        member=np.column_stack([abs(e[l==c]-PLAN["regimes"][k])<=PLAN["energy_halfwidth"] for k in REGIMES])
        signature=member@np.array([1,2,4],dtype=np.int8)
        wc=np.zeros((N+1,len(member)),dtype=np.int32)
        for h in np.unique(signature):
            if h:
                wc[:,signature==h]=weights(np.sum(signature==h),[UNC["seeds"]["reference"],c,int(h)])
        for j,k in enumerate(REGIMES):
            ref_values=values[l==c][member[:,j]]
            np.testing.assert_array_equal(ref_values,ref[k,c]["target"])
            counts=wc[:,member[:,j]]
            if not np.all(counts.sum(1)==len(ref_values)): raise ValueError("Reference weights unbalanced")
            projected=((ref_values-ref[k,c]["center"])/ref[k,c]["scale"])@ref[k,c]["directions"].T
            zipped[k,c]=projected,np.ascontiguousarray(counts)
    return zipped


def calculate():
    freeze()
    clock=perf_counter(); cpu=process_time()
    ref=get_references(fit_data())
    fixed=ref_draws(ref)
    full=np.empty((len(UNC["fits"]),len(REGIMES),len(ARM_NAMES),N+1))
    integrate(np.array([[0,1]]),np.array([[1.]]),np.ones((1,2),np.int32),1)
    def per_fit(entry):
        idx,seed=entry
        generated=[weights(PLAN["attempts_per_class"],[UNC["seeds"]["generated"],seed,c]) for c in range(5)]
        for r,k in enumerate(REGIMES):
            for a,name in enumerate(ARM_NAMES):
                folder=OUT/f"g{seed}"/k
                p=folder/f"share_{name}.npz"
                if sha256(p)!=json.loads((folder/"samples.json").read_text())["files"][p.name]:
                    raise ValueError("Sampling receipt mismatch")
                with np.load(p) as d:
                    x,m,l,ids=[d[v] for v in ("x","mask","labels","ids")]
                if not physical_eligibility(x,m).all():raise ValueError("Physical loss in paired projection arms")
                f,_=quantities(x,m)
                by_class=[]
                for c in range(5):
                    np.testing.assert_array_equal(ids[l==c],100000*c+np.arange(PLAN["attempts_per_class"]))
                    left=((f[l==c]-ref[k,c]["center"])/ref[k,c]["scale"])@ref[k,c]["directions"].T
                    right,rc=fixed[k,c]
                    by_class.append(transport(left,right,generated[c],rc))
                full[idx,r,a]=np.mean(by_class,axis=0)
        return seed
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(per_fit,enumerate(UNC["fits"])))
    fit_gain=100*(1-full[:,:,0]/full[:,:,1])
    wc=weights(len(UNC["fits"]),UNC["seeds"]["fits"]).T/len(UNC["fits"])
    gain=(fit_gain*wc[:,None,:]).sum(axis=0)
    rows=[]
    with (OUT/"contrasts.csv").open() as f:
        point={(row["regime"],int(row["seed"])):float(row["gain"]) for row in csv.DictReader(f)
               if row["geometry"]=="share" and row["control"]=="PD"}
    for ir,k in enumerate(REGIMES):
        np.testing.assert_allclose(fit_gain[:,ir,0],[point[k,seed] for seed in UNC["fits"]],atol=1e-9,rtol=0)
        low,hi=np.quantile(gain[ir,1:],[.05/(2*len(REGIMES)),1-.05/(2*len(REGIMES))])
        ml,mh=np.quantile(gain[ir,1:],[.025,.975])
        rows.append(dict(regime=k,gain=float(gain[ir,0]),nominal_family_low=low,nominal_family_high=hi,
                         marginal_low=ml,marginal_high=mh))
    csv_file=OUT/"uncertainty.csv"
    save_csv(csv_file,rows)
    draws=OUT/"uncertainty_draws.npz"
    np.savez_compressed(draws,by_fit_distance=full,generator_weights=wc,gain_percent=gain,
                        regimes=REGIMES,fits=UNC["fits"],arms=ARM_NAMES)
    atomic_json(OUT/"uncertainty.json",dict(rows=rows,bootstrap_draws=N,workers=5,
        angular_directions=64,wall_seconds=perf_counter()-clock,cpu_seconds=process_time()-cpu,
        peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,sha256_draws=sha256(draws),
        sha256_table=sha256(csv_file),freeze_sha256=sha256(OUT/"uncertainty_freeze.json")))
    print(json.dumps(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("action",choices=["freeze","run"])
    a=p.parse_args()
    with threadpool_limits(limits=1):
        if a.action=="freeze":freeze()
        else:calculate()
