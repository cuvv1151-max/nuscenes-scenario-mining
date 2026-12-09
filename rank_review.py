"""Freeze equal-budget rankings using proximity or observed short-term motion."""
import argparse
import csv
import json
import math
from pathlib import Path

from project_centers import records


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def closest_distance(start, end):
    delta = [b - a for a, b in zip(start, end)]
    speed_sq = sum(x * x for x in delta)
    t = max(0, min(1, -sum(a * b for a, b in zip(start, delta)) / speed_sq)) if speed_sq else 0
    return math.hypot(*(a + t * b for a, b in zip(start, delta)))


def main():
    parser = argparse.ArgumentParser()
    for name in ("metadata", "pairs", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--exclude", nargs="*", type=Path, default=[])
    parser.add_argument("--disagreements", type=int, default=0,
                        help="Select this many paired scenes with different winning frames")
    args = parser.parse_args()
    if args.disagreements < 0:
        parser.error("--disagreements must be nonnegative")
    excluded = {row["scene_name"] for path in args.exclude for row in read(path)}
    pairs = [r for r in read(args.pairs) if r["within_10m"] == "True" and r["scene_name"] not in excluded]
    samples = {r["token"]: r for r in json.loads((args.metadata / "sample.json").read_text(encoding="utf-8"))}
    ann = args.metadata / "sample_annotation.json"
    roles = ("pedestrian_token", "car_token")
    anchors = {r["token"]: r for r in records(ann, "token", {r[k] for r in pairs for k in roles})}
    following = {r["token"]: r for r in records(ann, "token", {a["next"] for a in anchors.values() if a["next"]})}

    for row in pairs:
        a, b = (anchors[row[k]] for k in roles)
        next_a, next_b = following.get(a["next"]), following.get(b["next"])
        row["min_next_interval_m"] = ""
        expected = samples[row["sample_token"]]["next"]
        if not expected or not next_a or not next_b:
            continue
        dt = samples[expected]["timestamp"] - samples[row["sample_token"]]["timestamp"]
        if not 0 < dt <= 750000 or next_a["sample_token"] != expected or next_b["sample_token"] != expected:
            continue
        before = [p - c for p, c in zip(a["translation"][:2], b["translation"][:2])]
        after = [p - c for p, c in zip(next_a["translation"][:2], next_b["translation"][:2])]
        row["min_next_interval_m"] = closest_distance(before, after)

    def rank(method):
        def key(r):
            distance = float(r["distance_m"])
            value = r["min_next_interval_m"]
            return ((distance if method == "distance" or value == "" else value),
                    distance, r["sample_token"])

        distinct = {}
        for r in sorted(pairs, key=key):
            distinct.setdefault(r["scene_token"], r)
        if len(distinct) < 20:
            raise ValueError("Need at least 20 eligible scenes")
        return list(distinct.values())

    import hashlib

    boards = {method: rank(method) for method in ("distance", "motion")}
    if args.disagreements:
        other = {row["scene_token"]: row for row in boards["motion"]}
        different = [(r, other[r["scene_token"]]) for r in boards["distance"]
                     if r["sample_token"] != other[r["scene_token"]]["sample_token"]]
        different.sort(key=lambda pair: hashlib.sha256(
            ("rank-disagree-v1:" + pair[0]["scene_token"]).encode()).hexdigest())
        if len(different) < args.disagreements:
            raise ValueError(f"Only {len(different)} eligible disagreeing scenes")
        print(f"{len(different)} disagreeing scenes")
        selected = different[:args.disagreements]
        boards = {method: [pair[i] for pair in selected]
                  for i, method in enumerate(("distance", "motion"))}
    else:
        boards = {method: board[:20] for method, board in boards.items()}
    unique = {r["sample_token"]: r for board in boards.values() for r in board}
    order = sorted(unique, key=lambda token: hashlib.sha256(("rank-v1:" + token).encode()).hexdigest())
    ids = {token: f"B{i:02d}" for i, token in enumerate(order, 1)}
    args.out.mkdir()
    with (args.out / "ranking_key.csv").open("x", newline="", encoding="utf-8") as file:
        fields = ["case_id", "method", "rank", "scene_name", "sample_token", *roles,
                  "distance_m", "min_next_interval_m"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for method, board in boards.items():
            for i, r in enumerate(board, 1):
                writer.writerow({**{k: r[k] for k in fields[3:]},
                                 "case_id": ids[r["sample_token"]], "method": method, "rank": i})
    print(f"{len(pairs)} eligible keyframes, {len(unique)} distinct review frames")


if __name__ == "__main__":
    main()
