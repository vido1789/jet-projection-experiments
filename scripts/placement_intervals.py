"""Generate or replay the four paired, family-adjusted clean-placement intervals."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import workspace
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter
import sys

import numpy as np

PAPER=workspace.path("paper_constraints")
PLAN_FILE=workspace.config("placement_interval_plan.json")
PLAN=json.loads(PLAN_FILE.read_text())
FITS=PLAN["denoisers"]
REGIMES=PLAN["regimes"]
PAIRS=PLAN["pairs"]
DRAWS=PLAN["replicates"]
ARMS=[name for pair in PAIRS for name in pair]
N_ATTEMPTS=256
DRAWS_CSV=PAPER/"data/placement_bootstrap_draws.csv"
SUMMARY=PAPER/"data/placement_intervals.csv"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def write(p, table):
    with p.open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator="\n")
        out.writeheader();out.writerows(table)


def key(regime, candidate, control):
    return f"{regime}__{candidate}__{control}"


def weights(n, seed):
    out=np.ones((DRAWS+1,n),dtype=np.int32)
    out[1:]=np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=DRAWS)
    return out


def weighted_cdf_integral(orders, gaps, counts, normalizer):
    total=np.zeros(len(counts))
    for dim in range(len(orders)):
        idx=orders[dim]
        step=gaps[dim]
        for draw in range(len(counts)):
            acc=0
            area=0.
            for k in range(len(step)):
                acc+=counts[draw,idx[k]]
                area+=abs(acc)*step[k]
            total[draw]+=area
    return total/(normalizer*len(orders))


def weighted_distances(left,right,gen_w,ref_w,integrate):
    vals=np.vstack((left,right)).T
    sort=np.argsort(vals,axis=1,kind="stable")
    gaps=np.diff(np.take_along_axis(vals,sort,axis=1),axis=1)
    signed=np.column_stack((gen_w*len(right),-ref_w*len(left)))
    return integrate(sort,gaps,signed,len(left)*len(right))


def validate_metric(integrate):
    from scipy.stats import wasserstein_distance
    rng=np.random.default_rng(3351)
    left=rng.normal(size=(13,4));right=rng.normal(size=(47,4))
    left[2]=left[4]
    a,b=weights(len(left),345)[:8],weights(len(right),220)[:8]
    q=weighted_distances(left,right,a,b,integrate)
    exact=[np.mean([wasserstein_distance(x,y,aa,bb) for x,y in zip(left.T,right.T)])
           for aa,bb in zip(a,b)]
    np.testing.assert_allclose(q,exact,atol=1e-13,rtol=0)
    return float(np.max(abs(q-exact)))


def compute(archive,private,workers):
    from numba import njit
    from scipy.stats import wasserstein_distance
    from threadpoolctl import threadpool_limits
    from scripts.placement_verify import reference_stats
    from scripts.transfer_rows import CLASSES,TARGETS,authorized_morph
    clock=perf_counter()
    sys.dont_write_bytecode=True
    paper_cells=PAPER/"data/placement_cells.csv"
    if sha(paper_cells)!=PLAN["known_prior_score_sha256"]:
        raise ValueError("Original placement scores have changed")
    original={(int(r["seed"]),r["target"],r["arm"],r["jet_class"]):float(r["sw1"]) for r in rows(paper_cells)}
    morph=authorized_morph(archive)
    ref=reference_stats(archive,morph,REGIMES)
    store=archive/"results/dictamen_breadth"
    vp=store/"validation.npz"
    assert sha(vp)==json.loads((store/"validation.json").read_text())["file_sha256"]
    with np.load(vp) as z:
        good,eng,val=morph(z["x"],z["mask"])
        labels=z["labels"][good]
    fixed={}
    groups={}
    for i,c in enumerate(CLASSES):
        obs=val[labels==i]
        E=eng[labels==i]
        member=np.column_stack([np.abs(E-TARGETS[r])<=.025 for r in REGIMES])
        membership=member @ np.array([1,2],dtype=int)
        wc=np.zeros((DRAWS+1,len(E)),dtype=np.int32)
        for h in np.unique(membership):
            if h:
                selected=membership==h
                wc[:,selected]=weights(selected.sum(),[PLAN["seeds"]["reference"],i,int(h)])
                groups[f"{c}-{h}"]=int(selected.sum())
        for j,r in enumerate(REGIMES):
            center,scale,directions,ref_z,*_=ref[r,c]
            np.testing.assert_allclose((obs[member[:,j]]-center)/scale,ref_z,rtol=0,atol=0)
            count=np.ascontiguousarray(wc[:,member[:,j]])
            assert np.all(count.sum(1)==len(ref_z))
            fixed[r,c]=(ref_z@directions.T,count,center,scale,directions)
    integrate=njit(nogil=True)(weighted_cdf_integral)
    metric_error=validate_metric(integrate)
    def fit_case(seed):
        gen=[weights(N_ATTEMPTS,[PLAN["seeds"]["generated"],seed,i]) for i in range(len(CLASSES))]
        by_fit=np.empty((len(REGIMES),len(ARMS),DRAWS+1))
        cell_err, weighted_err=0.,0.
        for j,r in enumerate(REGIMES):
            folder=private/f"g{seed}"/r
            assert sha(folder/"clouds.npz")==json.loads((folder/"receipt.json").read_text())["clouds"]
            with np.load(folder/"clouds.npz") as new:
                shared={k:new[k] for k in ("ids","labels","mask","mask_source_ids")}
                for ai,arm in enumerate(ARMS):
                    if arm.startswith("Clean"):
                        x=new[arm]
                    else:
                        ff=store/f"g{seed}"/r/f"uniform_{arm}.npz"
                        assert sha(ff)==json.loads((ff.parent/"samples.json").read_text())["files"][ff.name]
                        with np.load(ff) as op:
                            for k,vec in shared.items(): np.testing.assert_array_equal(op[k],vec)
                            x=op["x"]
                    ok,energy,obs=morph(x,shared["mask"])
                    assert ok.all() and np.max(np.abs(energy-TARGETS[r]))<=2e-8
                    by_class=[]
                    for i,c in enumerate(CLASSES):
                        chosen=(shared["labels"]==i)
                        native_order=np.argsort(shared["ids"][chosen])
                        np.testing.assert_array_equal(shared["ids"][chosen][native_order],100000*i+np.arange(N_ATTEMPTS))
                        right,rc,center,scale,dirs=fixed[r,c]
                        projected=((obs[chosen][native_order]-center)/scale)@dirs.T
                        dist=weighted_distances(projected,right,gen[i],rc,integrate)
                        cell_err=max(cell_err,abs(dist[0]-original[seed,r,arm,c]))
                        # An actual nonuniform bootstrap draw, independently checked with SciPy.
                        if i==0:
                            q=17+j
                            direct=np.mean([wasserstein_distance(leftv,rightv,gen[i][q],rc[q])
                                            for leftv,rightv in zip(projected.T,right.T)])
                            weighted_err=max(weighted_err,abs(dist[q]-direct))
                        by_class.append(dist)
                    by_fit[j,ai]=np.mean(by_class,axis=0)
        return by_fit,cell_err,weighted_err
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=workers) as ex:
        parts=list(ex.map(fit_case,FITS))
    full=np.stack([p[0] for p in parts])
    max_cell=max(p[1] for p in parts)
    max_weighted=max(p[2] for p in parts)
    assert max_cell<1e-9 and max_weighted<1e-11
    wc=weights(len(FITS),PLAN["seeds"]["fit"]).T/len(FITS)
    contrasts={}
    max_fit=0.
    for j,r in enumerate(REGIMES):
        for a,b in PAIRS:
            gain=100*(1-full[:,j,ARMS.index(a)]/full[:,j,ARMS.index(b)])
            exact=[100*(1-np.mean([original[s,r,a,c] for c in CLASSES])/np.mean([original[s,r,b,c] for c in CLASSES])) for s in FITS]
            max_fit=max(max_fit,float(max(abs(gain[:,0]-exact))))
            contrasts[key(r,a,b)]=(wc*gain).sum(0)
    assert max_fit<1e-8
    write(DRAWS_CSV,[dict(draw=i,**{k:v[i] for k,v in contrasts.items()}) for i in range(DRAWS+1)])
    receipt=dict(chronology="post-outcome exploratory interval analysis", design_sha256=sha(PLAN_FILE),
                 program_sha256=sha(Path(__file__)),source_cells_sha256=sha(paper_cells),validation_sha256=sha(vp),
                 contrasts=4,original_cells=240,fitted_denoisers=6,reference_strata=groups,replicates=DRAWS,
                 angular_directions=64,weighted_metric_test_max_error=metric_error,weighted_scientific_scipy_cross_checks=48,
                 weighted_scientific_scipy_max_error=max_weighted,original_class_point_max_error=max_cell,
                 paired_original_fit_percentage_max_error=max_fit,draws_sha256=sha(DRAWS_CSV),workers=workers,
                 seconds=perf_counter()-clock,private_test_features_read=False)
    (PAPER/"audit/placement_intervals_replay.json").write_text(json.dumps(receipt,indent=2)+"\n")


def render():
    drawrows=rows(DRAWS_CSV)
    assert [int(r["draw"]) for r in drawrows]==list(range(DRAWS+1))
    cells=rows(PAPER/"data/placement_cells.csv")
    rec=json.loads((PAPER/"audit/placement_intervals_replay.json").read_text())
    assert sha(DRAWS_CSV)==rec["draws_sha256"]
    alpha=.05/(2*len(REGIMES)*len(PAIRS))
    table=[]
    for r in REGIMES:
        for a,b in PAIRS:
            def mean(seed,arm):
                values=[float(x["sw1"]) for x in cells if (x["seed"],x["target"],x["arm"])==(str(seed),r,arm)]
                assert len(values)==5
                return np.mean(values)
            vv=np.array([float(x[key(r,a,b)]) for x in drawrows])
            point=np.mean([100*(1-mean(s,a)/mean(s,b)) for s in FITS])
            np.testing.assert_allclose(vv[0],point,rtol=0,atol=1e-8)
            family=np.quantile(vv[1:],[alpha,1-alpha])
            marginal=np.quantile(vv[1:],[.025,.975])
            # Second computation using directly interpolated order statistics.
            sorted_draws=np.sort(vv[1:])
            np.testing.assert_allclose(family,np.interp([alpha,1-alpha],np.linspace(0.,1.,DRAWS),sorted_draws),atol=1e-10,rtol=0)
            table.append(dict(target=r,candidate=a,control=b,gain=point,
                              simultaneous_low=family[0],simultaneous_high=family[1],
                              marginal_low=marginal[0],marginal_high=marginal[1],replicates=DRAWS))
    write(SUMMARY, table)
    latex=[r"\begin{tabular}{llrr}\toprule",r"$T$ & Clean vs. noisy & Gain (\%) & Adjusted interval (\%) \\ \midrule"]
    for row in table:
        name="Full vs. PD" if row["candidate"]=="CleanFull" else "Q3 vs. PS-C"
        target=int(row["target"][1:])/100
        latex.append(f"{target:.2f} & {name} & ${row['gain']:+.2f}$ & $[{row['simultaneous_low']:+.2f}, {row['simultaneous_high']:+.2f}]$ "+r"\\")
    latex.append(r"\bottomrule\end{tabular}")
    (PAPER/"tables/placement_intervals.tex").write_text("\n".join(latex)+"\n")
    print(json.dumps(table,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,help="Private research checkout or transfer evidence tree")
    parser.add_argument("--private",type=Path,help="Directory containing protected clean-placement clouds")
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    if bool(args.archive)!=bool(args.private): parser.error("--archive and --private belong together")
    if args.archive: compute(args.archive.resolve(),args.private.resolve(),args.workers)
    render()
