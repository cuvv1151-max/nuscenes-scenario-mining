import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image-review", type=Path)
    args = parser.parse_args()

    known = {}
    if args.image_review:
        with args.image_review.open(newline="", encoding="utf-8") as file:
            known = {r["sample_token"]: r for r in csv.DictReader(file)}

    with args.pairs.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        pairs = list(reader)

    counts = Counter()
    seen = set()
    selected = []
    for row in sorted(pairs, key=lambda r: hashlib.sha256(
        r["sample_token"].encode("utf-8")
    ).hexdigest()):
        group = "retained_at_10m" if row["within_10m"] == "True" else "removed_at_10m"
        prior = known.get(row["sample_token"], {})
        local = int(prior.get("local_camera_files", 0)) == 6
        bucket = (group, local)
        scene_key = (group, row["scene_token"])
        if scene_key in seen or counts[bucket] >= 6:
            continue
        seen.add(scene_key)
        counts[bucket] += 1
        selected.append(dict(
            row, stratum=group, local_images=local,
            rule="pedestrian_car_distance_v2_10m", status="pending",
            reviewer="", notes="", prior_frame_review=prior.get("status", ""),
        ))

    with args.out.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[*fields, "stratum", "local_images",
                                                   "rule", "status", "reviewer", "notes",
                                                   "prior_frame_review"])
        writer.writeheader()
        writer.writerows(selected)


if __name__ == "__main__":
    main()
