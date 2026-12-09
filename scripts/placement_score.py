"""Score five paired placement arms on the already materialized transfer reference."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import workspace
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np

PAPER = workspace.path("paper_constraints")


def score(root, work):
    sys.path.insert(0,str(root))
    from scripts import dictamen_breadth as base
    from scripts.dictamen_breadth_score import get_references
    from scripts.revision_jet_analysis import quantities, metrics
    from src.evaluation.improvement_v2 import physical_eligibility, exact_cloud_duplicates
    from src.reproducibility import sha256
    plan = base.read(workspace.config("placement_design.json"))
    assert sha256(base.OUT/"validation.npz") == base.read(base.OUT/"validation.json")["file_sha256"]
    refs = get_references(base.fit_data())
    receipts = {}
    rows = []
    for seed in plan["training_seeds"]:
        for regime in plan["targets"]:
            old = base.OUT/f"g{seed}"/regime
            new = work/f"g{seed}"/regime
            rec = base.read(new/"receipt.json")
            receipts[f"{seed}/{regime}"]={k:rec[k] for k in ("clouds","design","code","weights","historical_receipt","new_clouds","bitwise_replayed","hardware")}
            assert rec["design"] == sha256(workspace.config("placement_design.json"))
            assert rec["clouds"] == sha256(new/"clouds.npz")
            assert rec["historical_receipt"] == sha256(old/"samples.json")
            assert rec["code"] == sha256(workspace.path("scripts/placement_sample.py"))
            for arm in plan["arms"]:
                clean = arm.startswith("Clean")
                f = new/"clouds.npz" if clean else old/f"uniform_{arm}.npz"
                if not clean:
                    assert sha256(f)==base.read(old/"samples.json")["files"][f.name]
                with np.load(f) as d:
                    cloud,mask,labels = d[arm if clean else "x"],d["mask"],d["labels"]
                timing = [r for r in rec["timings"] if r["arm"]==arm]
                calls = {r["operator_calls"] for r in timing}
                assert len(calls)==1 and sum(r["count"] for r in timing)==len(cloud)==1280
                ms = 1000*sum(r["seconds"] for r in timing)/len(cloud)
                for cl,name in enumerate(base.CLASSES):
                    take = labels==cl
                    x,m=cloud[take],mask[take]
                    ok=physical_eligibility(x,m)
                    feat,en=quantities(x[ok],m[ok])
                    err=np.abs(en-base.PLAN["regimes"][regime])
                    feasible=int((err<=base.PLAN["energy_atol"]).sum())
                    result=metrics(feat,refs[regime,cl],"target")
                    rows.append(dict(seed=seed,target=regime,arm=arm,jet_class=name,attempts=len(x),physical=int(ok.sum()),
                                     feasible=feasible,duplicates=exact_cloud_duplicates(x,m),residual_max=float(err.max()),
                                     calls=next(iter(calls)),nfe=100,ms_per_attempt=ms,
                                     peak_mib=max(r["peak_bytes"] for r in timing)/2**20,**result))
    file=PAPER/"data/placement_cells.csv"
    with file.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,rows[0].keys(),lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    (PAPER/"audit/placement_replay.json").write_text(json.dumps(dict(cells=len(rows),
        design=sha256(workspace.config("placement_design.json")),csv=sha256(file),input_receipts=receipts,
        historical_controls_replayed=sum(r["bitwise_replayed"] for r in receipts.values()),
        new_jets=sum(r["new_clouds"] for r in receipts.values()),source_design="reused development rows"),indent=2)+"\n")

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--research-root",type=Path,default=workspace.CODE_ROOT); cli.add_argument("--work",type=Path,default=workspace.path("paper_constraints/private/placement"))
    args=cli.parse_args()
    score(args.research_root.resolve(),args.work.resolve())
