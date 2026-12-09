"""Validate a distance experiment and its blinded paired-review artifacts."""
import argparse
import csv
import json
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(rows, field):
    by_key = {row[field]: row for row in rows}
    require(len(by_key) == len(rows), f"Duplicate {field}")
    return by_key


def audit(args):
    pairs = unique(read(args.pairs), "sample_token")
    base = unique([r for r in read(args.baseline) if r["rule"] == "pedestrian_and_car_v1"],
                  "sample_token")
    require({s: r["scene_token"] for s, r in pairs.items()} ==
            {s: r["scene_token"] for s, r in base.items()}, "Baseline keyframe or scene mismatch")
    for sample, row in pairs.items():
        distance = float(row["distance_m"])
        require(math.isfinite(distance) and distance >= 0, f"Invalid distance for {sample}")
        tokens = set(base[sample]["annotation_tokens"].split("|"))
        a, b = row["pedestrian_token"], row["car_token"]
        require(a != b and {a, b} <= tokens, f"Pair tokens missing from baseline: {sample}")

    expected = {}
    for threshold in (None, 5, 10, 15):
        hits = []
        for sample, row in pairs.items():
            match = threshold is None or float(row["distance_m"]) < threshold
            if threshold is not None:
                require(row[f"within_{threshold}m"] == str(match), f"Threshold error for {sample}")
            if match:
                hits.append(row)
        expected[threshold] = len({r["scene_token"] for r in hits}), len(hits)
    stats = {int(r["threshold_m"]) if r["threshold_m"] else None:
             (int(r["matched_scenes"]), int(r["matched_samples"])) for r in read(args.stats)}
    require(stats == expected, "Spark summary differs from recomputed counts")

    with sqlite3.connect(f"{args.catalog.resolve().as_uri()}?mode=ro", uri=True) as db:
        require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "SQLite integrity error")
        require(not db.execute("PRAGMA foreign_key_check").fetchall(), "SQLite foreign key error")
        catalog = {r[0]: r[1:] for r in db.execute("""
            SELECT threshold_m, matched_scenes, matched_keyframes
            FROM version_summary JOIN label_version USING(version)
        """)}
    require(catalog == expected, "SQLite summary differs from Spark")

    groups = defaultdict(list)
    for row in read(args.paired_review):
        source = pairs[row["sample_token"]]
        require(all(source[k] == row[k] for k in ("scene_name", "pedestrian_token", "car_token")),
                f"Ranking lineage mismatch for {row['case_id']}")
        require(source["within_10m"] == "True", "Ranking case was outside V2")
        groups[row["pair_id"]].append(row)
    outcomes = Counter()
    allowed = {"a", "b", "both", "neither", "uncertain", "conditional"}
    for pid, group in groups.items():
        require(len(group) == 2 and {r["side"] for r in group} == {"A", "B"} and
                {r["method"] for r in group} == {"distance", "motion"} and
                len({r["scene_name"] for r in group}) == 1 and
                len({r["sample_token"] for r in group}) == 2, f"Invalid blind pair {pid}")
        decision, reason = group[0]["decision"], group[0]["reason"]
        require(decision in allowed and reason.strip() and all(
            r["decision"] == decision and r["reason"] == reason for r in group),
            f"Invalid decision for {pid}")
        outcomes[decision] += 1
    require(len(groups) > 0, "Missing paired review")
    require(len({g[0]["scene_name"] for g in groups.values()}) == len(groups),
            "Duplicate scene in paired review")
    return {"status": "passed", "baseline_keyframes": len(base),
            "threshold_summaries_verified": len(expected), "paired_reviews": len(groups),
            "review_outcomes": dict(outcomes)}


def main():
    parser = argparse.ArgumentParser()
    for name in ("baseline", "pairs", "stats", "catalog", "paired-review", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args)
    with args.out.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
