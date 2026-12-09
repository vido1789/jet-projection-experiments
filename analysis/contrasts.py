"""Paired fit-level and class-level gains from already saved metric CSVs.

The global estimand first averages the five classes within each fit, forms
the paired ratio, and then averages fits. It is not the mean of class gains.
No particle clouds, reference features or fitted models are read.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

CLASSES = ("g", "q", "t", "w", "z")


def display_name(name):
    return name.replace("RELAX", "PS-C").replace("PSA", "PS-A").replace("PSB", "PS-B")


def paired_gains(rows, candidate, control, *, fit="seed", group="target", method="arm", distance="sw1"):
    if candidate == control:
        raise ValueError("Choose two different methods")
    selected = [row for row in rows if row[method] in (candidate, control)]
    if not selected:
        raise ValueError("No rows for the requested methods")
    cells = {}
    for row in selected:
        cls = str(row["jet_class"])
        cls = CLASSES[int(cls)] if cls in tuple(str(i) for i in range(5)) else cls
        if cls not in CLASSES:
            raise ValueError(f"Unknown jet class {cls}")
        key = (str(row[group]), str(row[fit]), cls, row[method])
        if key in cells:
            raise ValueError(f"Duplicate metric cell {key}; filter other populations first")
        value = float(row[distance])
        if not np.isfinite(value) or value < 0:
            raise ValueError("Distances must be finite and nonnegative")
        cells[key] = value
    detail, fit_rows = [], []
    for population, fitted in sorted({key[:2] for key in cells}):
        a, b = [], []
        for cls in CLASSES:
            try:
                da, db = (cells[population, fitted, cls, name] for name in (candidate, control))
            except KeyError as exc:
                raise ValueError(f"Missing matched class/method cell in {population}, fit {fitted}") from exc
            if db <= 0:
                raise ValueError("Relative gain requires a strictly positive control distance")
            a.append(da)
            b.append(db)
            detail.append(dict(population=population, fit=fitted, jet_class=cls,
                               candidate_D=da, control_D=db, gain_percent=100 * (1 - da / db)))
        fit_rows.append(dict(population=population, fit=fitted,
                             candidate_D=float(np.mean(a)), control_D=float(np.mean(b)),
                             gain_percent=float(100 * (1 - np.mean(a) / np.mean(b))),
                             class_wins=int(np.sum(np.asarray(a) < np.asarray(b)))))
    summaries = []
    for population in sorted({row["population"] for row in fit_rows}):
        local_fits = [row for row in fit_rows if row["population"] == population]
        class_summaries = []
        for cls in CLASSES:
            part = [row for row in detail if row["population"] == population and row["jet_class"] == cls]
            gains = np.array([row["gain_percent"] for row in part])
            class_summaries.append(dict(jet_class=cls, fits=len(part), wins=int(np.sum(gains > 0)),
                                        mean_gain_percent=float(gains.mean()),
                                        minimum_gain_percent=float(gains.min()), maximum_gain_percent=float(gains.max())))
        summaries.append(dict(population=population, fits=len(local_fits),
                              mean_gain_percent=float(np.mean([row["gain_percent"] for row in local_fits])),
                              fit_wins=sum(row["gain_percent"] > 0 for row in local_fits),
                              class_fit_wins=sum(row["class_wins"] for row in local_fits),
                              class_summaries=class_summaries))
    return dict(candidate=display_name(candidate), control=display_name(control),
                global_estimand="100 * mean_fit(1 - mean_class(D_candidate) / mean_class(D_control))",
                class_estimand="100 * mean_fit(1 - D_candidate_class / D_control_class)",
                summaries=summaries, fit_gains=fit_rows, class_fit_gains=detail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--candidate", required=True, help="Exact method identifier in CSV (historical aliases accepted)")
    parser.add_argument("--control", required=True)
    parser.add_argument("--fit", default="seed", help="Fit column")
    parser.add_argument("--group", default="target", help="Population/target column")
    parser.add_argument("--method", default="arm", help="Method column")
    parser.add_argument("--distance", default="sw1")
    parser.add_argument("--where", action="append", default=[], metavar="COLUMN=VALUE", help="Optional exact row filter, repeatable")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with args.csv.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for condition in args.where:
        if "=" not in condition:
            parser.error("--where needs COLUMN=VALUE")
        column, value = condition.split("=", 1)
        rows = [row for row in rows if row[column] == value]
    result = paired_gains(rows, args.candidate, args.control, fit=args.fit,
                          group=args.group, method=args.method, distance=args.distance)
    result["source"] = dict(path=str(args.csv), sha256=hashlib.sha256(args.csv.read_bytes()).hexdigest(), filters=args.where)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summaries"], indent=2))


if __name__ == "__main__":
    main()
