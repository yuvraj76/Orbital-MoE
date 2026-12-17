#!/usr/bin/env python3
"""Render diagnostic plots for the verified 825-cell simulator plan.

Requires Matplotlib only on the plotting machine. The simulator/report pipeline
uses the Python standard library. SVG and PNG outputs carry no new inference.
Publication Table III and Figures 2–3 use paper/reproduce.py from the repository
root; these diagnostics show their own explicitly identified seed cohorts.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

LABELS={"local":"Local-only","lf":"Local-first","eager":"Eager","random":"Random",
        "mpo_route_demand_4q":"Protected MPO","mpo_no_protection_wait":"MPO-NoProtection"}
COLORS={"local":"#777777","lf":"#0072B2","eager":"#E69F00","random":"#009E73",
        "mpo_route_demand_4q":"#CC79A7","mpo_no_protection_wait":"#D55E00"}
AXES={"A_load":"Arrival rate (requests/min)","B_demand_imbalance":"P0 share of offered requests",
      "C_energy_imbalance":"P0 initial usable-energy multiplier","D_bandwidth":"ISL bandwidth multiplier",
      "Dplus_bandwidth_boundary":"ISL bandwidth multiplier"}


def rows(path):
    with Path(path).open(newline="") as stream:return list(csv.DictReader(stream))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args(argv)
    status=json.loads((args.run/"STATUS.json").read_text())
    if status["status"]!="COMPLETE" or status["verified_tasks"]!=825:
        raise ValueError("Diagnostic plots require COMPLETE with 825 verified cells. For publication artifacts, use paper/reproduce.py.")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    source=args.run/"analysis"
    extraction=json.loads((source/"EXTRACTION.json").read_text())
    if extraction["release_sha256"]!=status["release_sha256"] or extraction["plan_sha256"]!=status["plan_sha256"]:
        raise ValueError("Plot source provenance differs")
    for name in ("curve_completion_three_seed.csv","service.csv"):
        if hashlib.sha256((source/name).read_bytes()).hexdigest()!=extraction["table_sha256"][name]:
            raise ValueError("Plot input checksum differs: "+name)
    curve=rows(source/"curve_completion_three_seed.csv")
    service=rows(source/"service.csv")
    if any(r["complete_cohort"]!="True" for r in curve):raise ValueError("Incomplete curve cohort")
    args.out.mkdir(parents=True,exist_ok=True)
    written=[]
    def save(fig,name):
        fig.tight_layout()
        for ext in ("svg","png"):
            path=args.out/(name+"."+ext);fig.savefig(path,dpi=220,bbox_inches="tight");written.append(path.name)
        plt.close(fig)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    for experiment,label in AXES.items():
        fig,ax=plt.subplots(figsize=(7.2,4.5))
        for arm,title in LABELS.items():
            selected=sorted([r for r in curve if r["experiment"]==experiment and r["arm"]==arm and r["home_provider"]=="all"],key=lambda r:float(r["value"]))
            if not selected:raise ValueError("Missing curve "+experiment+" "+arm)
            x=[float(r["value"]) for r in selected];y=[100*float(r["mean_completion_ratio"]) for r in selected]
            low=[100*float(r["minimum_seed_ratio"]) for r in selected];high=[100*float(r["maximum_seed_ratio"]) for r in selected]
            ax.plot(x,y,"o-",color=COLORS[arm],label=title,markersize=4,linewidth=1.5)
            ax.fill_between(x,low,high,color=COLORS[arm],alpha=.09)
        ax.set(xlabel=label,ylabel="Deadline completion (%)",ylim=(0,100))
        ax.grid(alpha=.18);ax.legend(fontsize=8,ncol=2,loc="best")
        ax.set_title("Mean and observed seed range, seeds 101–103",fontsize=10)
        save(fig,"completion_"+experiment)
    # Home outcomes retain individual origins and display all ten seed observations.
    fig,axes=plt.subplots(1,3,figsize=(12.2,4),sharey=True)
    for provider,ax in zip(("0","1","2"),axes):
        for i,(arm,title) in enumerate(LABELS.items()):
            selected=sorted([r for r in service if r["phase"]=="core" and r["case"]=="B90" and r["arm"]==arm and r["home_provider"]==provider],key=lambda r:int(r["seed"]))
            if [int(r["seed"]) for r in selected]!=list(range(101,111)):raise ValueError("Missing B90 seed")
            y=[100*float(r["completion_ratio"]) for r in selected]
            x=[i+(j-4.5)*.025 for j in range(10)]
            ax.scatter(x,y,color=COLORS[arm],alpha=.65,s=14)
            ax.plot([i-.18,i+.18],[statistics.fmean(y)]*2,color=COLORS[arm],linewidth=2.5)
        ax.set_xticks(range(6),list(LABELS.values()),rotation=65,ha="right",fontsize=8)
        ax.set_title("Home origin P"+provider);ax.set_ylim(0,103);ax.grid(axis="y",alpha=.18)
    axes[0].set_ylabel("Deadline completion (%)")
    fig.suptitle("B90, individual seeds 101–110 and per-policy mean",fontsize=11)
    save(fig,"b90_home_service")
    input_names=("curve_completion_three_seed.csv","service.csv")
    (args.out/"PLOT_PROVENANCE.json").write_text(json.dumps({"release_sha256":status["release_sha256"],"plan_sha256":status["plan_sha256"],
        "inputs_sha256":{n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in input_names},"outputs":written,
        "curve_cohort":[101,102,103],"b90_cohort":list(range(101,111)),"curve_bands":"observed_seed_range_not_confidence_interval",
        "matplotlib_version":matplotlib.__version__},indent=2,sort_keys=True)+"\n")
    print(json.dumps({"figures":len(written),"output":str(args.out)}))


if __name__=="__main__":main()
