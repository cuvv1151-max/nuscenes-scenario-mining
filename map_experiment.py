"""Prepare a population map query or summarize its crossing-distance experiment."""
import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        yield from csv.DictReader(file)


def write(path, fields, records):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(records)


def prepare(args):
    write(args.out, ["scene", "anchor", "sample", "offset_s",
                     "ped_dx_m", "ped_dy_m", "car_dx_m", "car_dy_m"], (
        (r["scene_name"], r["sample_token"], r["sample_token"], 0, 0, 0, 0, 0)
        for r in read(args.pairs) if r["within_10m"] == "True"
    ))


def summarize(args):
    rows = [r for r in read(args.context) if r["role"] == "pedestrian"]
    measured = [r for r in rows if r["lookup_status"] == "checked" and r["nearest_crossing_m"]]
    if len({r["sample"] for r in rows}) != len(rows):
        raise ValueError("Expected one pedestrian anchor per keyframe")
    stats = [("v2_population", len({r["scene"] for r in rows}), len(rows)),
             ("crossing_distance_available", len({r["scene"] for r in measured}), len(measured))]
    for threshold in (5, 10, 20):
        hits = [r for r in measured if float(r["nearest_crossing_m"]) <= threshold]
        stats.append((f"crossing_within_{threshold}m", len({r["scene"] for r in hits}), len(hits)))

    excluded = {r["scene_name"] for path in args.exclude for r in read(path)}
    selection = []
    counts = Counter()
    seen = set(excluded)
    candidates = sorted(measured, key=lambda r: hashlib.sha256(
        ("map-review-v1:" + r["sample"]).encode()).hexdigest())
    for row in candidates:
        near = float(row["nearest_crossing_m"]) <= 10
        road = bool(row["drivable_area"])
        stratum = ("near" if near else "far") + ("_drivable" if road else "_outside_drivable")
        if counts[stratum] >= 3 or row["scene"] in seen:
            continue
        counts[stratum] += 1
        seen.add(row["scene"])
        selection.append((f"M{len(selection) + 1:02d}", row["scene"], row["sample"],
                          row["location"], stratum, row["nearest_crossing_m"], "pending"))
    args.out.mkdir()
    write(args.out / "crossing_stats.csv", ["group", "scenes", "keyframes"], stats)
    write(args.out / "review_key.csv",
          ["case_id", "scene_name", "sample_token", "location", "stratum",
           "crossing_distance_m", "status"], selection)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--pairs", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.set_defaults(run=prepare)
    report = commands.add_parser("summarize")
    report.add_argument("--context", type=Path, required=True)
    report.add_argument("--exclude", type=Path, nargs="*", default=[])
    report.add_argument("--out", type=Path, required=True)
    report.set_defaults(run=summarize)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
