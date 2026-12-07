"""Trace the same annotated pedestrian and car through neighboring keyframes."""
import argparse
import csv
import json
import math
from pathlib import Path

from project_centers import records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--sample", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    samples = {r["token"]: r for r in json.loads(
        (args.metadata / "sample.json").read_text(encoding="utf-8"))}
    with args.pairs.open(newline="", encoding="utf-8") as file:
        pairs = {r["sample_token"]: r for r in csv.DictReader(file)
                 if r["sample_token"] in args.sample}
    ann = args.metadata / "sample_annotation.json"
    tokens = {r[k] for r in pairs.values() for k in ("pedestrian_token", "car_token")}
    anchors = {r["token"]: r for r in records(ann, "token", tokens)}
    instance_ids = {r["instance_token"] for r in anchors.values()}
    tracks = {(r["instance_token"], r["sample_token"]): r
              for r in records(ann, "instance_token", instance_ids)}
    fields = ["scene", "anchor", "sample", "offset_s", "distance_m",
              "ped_dx_m", "ped_dy_m", "car_dx_m", "car_dy_m"]
    with args.out.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        for token in args.sample:
            pair, anchor = pairs[token], samples[token]
            ped, car = (anchors[pair[f"{role}_token"]] for role in ("pedestrian", "car"))
            neighbors = sorted(
                (s for s in samples.values() if s["scene_token"] == anchor["scene_token"]
                 and abs(s["timestamp"] - anchor["timestamp"]) <= 2_100_000),
                key=lambda s: s["timestamp"],
            )
            for s in neighbors:
                current = [tracks.get((obj["instance_token"], s["token"])) for obj in (ped, car)]
                offset = (s["timestamp"] - anchor["timestamp"]) / 1_000_000
                distance = (math.dist(*(r["translation"][:2] for r in current))
                            if all(current) else None)
                deltas = [r["translation"][i] - obj["translation"][i] if r else None
                          for r, obj in zip(current, (ped, car)) for i in (0, 1)]
                writer.writerow([pair["scene_name"], token, s["token"], offset, distance, *deltas])


if __name__ == "__main__":
    main()
