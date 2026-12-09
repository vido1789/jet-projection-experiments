"""Exact Gaussian control by propagating random-variable coefficients."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import workspace
from src.samplers.names import normalize_family
import argparse
import csv
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

ROOT=Path(__file__).resolve().parents[1]
SCHEDULES={"zero":[0]*4,"constant10":[.1]*4,"constant30":[.3]*4,"late5":[0,0,.1,.1],
           "relax300":[1-np.exp(-3)]*4}
SCHEDULES.update({f"q{j+1}":[.3*int(j==s) for s in range(4)] for j in range(4)})


def moments(rho,method,gains,steps=100):
    method = normalize_family(method)
    cov0=np.array([[1,rho],[rho,1]])
    alpha=np.exp(-4*np.linspace(1,0,steps+1))
    marginal=lambda a:a*cov0+(1-a)*np.eye(2)
    # Column zero is the deterministic intercept. Each other column is the
    # coefficient of a different independent standard normal driving the path.
    e=np.zeros((2,1+2+2*steps))
    e[:,1:3]=np.linalg.cholesky(marginal(alpha[0]))
    def project(q):
        z=q.copy(); z[0]=0.; z[0,0]=1.
        return z
    z=project(e)
    for k,(at,as_) in enumerate(zip(alpha[:-1],alpha[1:])):
        cross=np.sqrt(at/as_)*marginal(as_)
        gain=np.linalg.solve(marginal(at),cross.T).T
        conditional=marginal(as_)-gain@cross.T
        y=gain@e
        y[:,3+2*k:5+2*k]+=np.linalg.cholesky((conditional+conditional.T)/2)
        a=gains[4*k//steps]
        if method in ("PSA","PSB"):
            e=y+a*(z-e); z=project(y if method=="PSA" else e)
        elif method=="RELAX":
            z=project(y); e=y+a*(z-y)
        elif method=="PD":
            e=z=project(y)
        else:
            e=y; z=project(y) if method=="Final" else y
    mu=z[1,0]; sd=np.linalg.norm(z[1,1:])
    return mu,sd,np.hypot(mu-rho,sd-np.sqrt(1-rho*rho))


def run(archived=None):
    for name in ("data", "figures", "tables", "audit"):
        workspace.path(name).mkdir(parents=True,exist_ok=True)
    rows=[]
    for rho in (-.8,0.,.8):
        for name in ("U","Final","PD","PSA","PSB","RELAX"):
            for s,g in SCHEDULES.items():
                if s!="zero" and name in ("U","Final","PD"): continue
                mu,sd,w=moments(rho,name,g)
                rows.append(dict(rho=rho,method=name,schedule=s,mean=mu,sd=sd,tangential_W2=w))
    table=workspace.path("data/analytic_control.csv")
    with table.open("w",newline="") as f:
        writer=csv.DictWriter(f,rows[0].keys(),lineterminator="\n");writer.writeheader();writer.writerows(rows)
    if archived is not None:
        with archived.open() as f:
            ref={(float(r['rho']),r['method'],r['schedule']):r for r in csv.DictReader(f)}
        assert len(ref)==len(rows)
        err=max(abs(float(ref[(r['rho'],r['method'],r['schedule'])][k])-r[k])
                for r in rows for k in ('mean','sd','tangential_W2'))
        assert err<1e-12
        (workspace.path("audit/analytic_replay.json")).write_text(json.dumps(dict(rows=len(rows),max_error=err,
            source_sha256=hashlib.sha256(archived.read_bytes()).hexdigest(),method="Independent propagation of all noise coefficients"),indent=2)+"\n")
    d={r['method']:r for r in rows if r['rho']==.8 and r['schedule']==('zero' if r['method'] in ('Final','PD') else 'q3')}
    plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(3.45,2.05),layout="constrained")
    x=np.linspace(-3,3.25,400)
    ax.plot(x,norm.pdf(x,.8,.6),c='#141414',lw=2,label='Conditional target')
    for key,label,col,style in [('Final','Final','#bb4e0a','-'),('PD','PD','#0072b2','-'),
                                 ('PSA','PS-A/B, Q3','#008462','--'),('RELAX','PS-C, Q3','#aa4686',':')]:
        ax.plot(x,norm.pdf(x,d[key]['mean'],d[key]['sd']),c=col,ls=style,lw=1.45,label=label)
    ax.set(xlabel='Unconstrained coordinate at the endpoint',ylabel='Density',xlim=(-3,3.25),ylim=(0,.72))
    ax.set_yticks([0,.2,.4,.6]); ax.legend(fontsize=6.6,loc='upper left',frameon=False,labelspacing=.2,handlelength=2)
    fig.savefig(workspace.path("figures/analytic_control.pdf"),metadata={"CreationDate":None});plt.close(fig)
    defs={'GaussianFinal':d['Final']['tangential_W2'],'GaussianPD':d['PD']['tangential_W2'],'GaussianQ':d['PSA']['tangential_W2'],'GaussianPSC':d['RELAX']['tangential_W2']}
    (workspace.path('tables/analytic_numbers.tex')).write_text(''.join('\\newcommand{\\%s}{%.3f}\n'%(k,v) for k,v in defs.items()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--compare-archived',type=Path)
    run(parser.parse_args().compare_archived)
