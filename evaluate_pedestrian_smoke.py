"""Audit pedestrian detections on the portable nuScenes validation bundle."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile


CATEGORIES = {
    "human.pedestrian.adult", "human.pedestrian.child",
    "human.pedestrian.construction_worker", "human.pedestrian.police_officer",
}
MAX_RANGE = 40.0
MATCH_DISTANCE = 2.0
REVIEW_SCORE = 0.30
AUDIT_FIELDS = [
    "scene_name", "sample_token", "status", "annotation_token", "visibility_token",
    "gt_global_x", "gt_global_y", "prediction_index", "score", "pred_global_x",
    "pred_global_y", "center_distance_m",
]


def transform(point, record):
    """Apply a nuScenes rigid transform with its scalar-first unit quaternion."""
    w, x, y, z = record["rotation"]
    a, b, c = point
    u, v, t = 2 * (y*c - z*b), 2 * (z*a - x*c), 2 * (x*b - y*a)
    dx, dy, dz = record["translation"]
    return (a + w*u + y*t - z*v + dx, b + w*v + z*u - x*t + dy,
            c + w*t + x*v - y*u + dz)


def load_bundle(path):
    with ZipFile(path) as bundle:
        def table(name):
            return {r["token"]: r for r in json.loads(bundle.read(f"metadata_subset/{name}.json"))}

        scans = {r["filename"]: r for r in table("sample_data").values()}
        poses = table("ego_pose")
        calibrations = table("calibrated_sensor")
        categories = table("category")
        instances = table("instance")
        frames = {}
        for row in csv.DictReader(bundle.read("manifest.csv").decode().splitlines()):
            if int(row["scan_offset"]) == 0:
                scan = scans[row["filename"]]
                token = row["sample_token"]
                if token in frames or scan["sample_token"] != token:
                    raise ValueError(f"Invalid keyframe mapping for {token}")
                frames[token] = (row["scene_name"], poses[scan["ego_pose_token"]],
                                 calibrations[scan["calibrated_sensor_token"]])
        annotations = defaultdict(list)
        for row in table("sample_annotation").values():
            category = categories[instances[row["instance_token"]]["category_token"]]["name"]
            if category in CATEGORIES:
                annotations[row["sample_token"]].append(row)
    return frames, annotations


def match(predictions, truth, score_min):
    remaining = {row["token"]: row for row in truth}
    for prediction in sorted(predictions, key=lambda row: (-row["score"], row["index"])):
        if prediction["score"] < score_min:
            break
        distances = [(math.dist(prediction["xy"], row["translation"][:2]), token)
                     for token, row in remaining.items()]
        distance, token = min(distances, default=(math.inf, ""))
        if distance < MATCH_DISTANCE:
            yield "TP", prediction, remaining.pop(token), distance
        else:
            yield "FP", prediction, None, None
    for row in sorted(remaining.values(), key=lambda row: row["token"]):
        yield "FN", None, row, None


def metrics(counts):
    tp, fp, fn = (counts[k] for k in ("TP", "FP", "FN"))
    return dict(tp=tp, fp=fp, fn=fn, ground_truth=tp + fn,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "predictions", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    frames, annotations = load_bundle(args.bundle)
    rows = [json.loads(line) for line in args.predictions.read_text().splitlines()]
    tokens = [row["sample_token"] for row in rows]
    if not frames or set(tokens) != frames.keys() or len(tokens) != len(frames):
        raise ValueError("Predictions must contain each manifest keyframe exactly once")
    if len({row["checkpoint"] for row in rows}) != 1:
        raise ValueError("Expected predictions from a single checkpoint")
    excluded = Counter()
    by_score = defaultdict(Counter)
    by_visibility = defaultdict(Counter)
    audit = []
    frame_report = []
    for row in sorted(rows, key=lambda row: row["sample_token"]):
        token = row["sample_token"]
        scene, ego, calibration = frames[token]
        if row["scene_name"] != scene:
            raise ValueError(f"Scene name mismatch for {token}")
        origin = ego["translation"][:2]
        truth = []
        for gt in annotations[token]:
            if math.dist(gt["translation"][:2], origin) >= MAX_RANGE:
                excluded["gt_outside_range"] += 1
            elif gt["num_lidar_pts"] + gt["num_radar_pts"] == 0:
                excluded["gt_without_sensor_points"] += 1
            else:
                truth.append(gt)
        preds = []
        if len(row["boxes"]) != len(row["scores"]) or len(row["boxes"]) != len(row["labels"]):
            raise ValueError(f"Prediction field lengths differ for {token}")
        for index, (box, score, label) in enumerate(zip(
                row["boxes"], row["scores"], row["labels"])):
            if label != "pedestrian":
                continue
            if len(box) != 9 or not all(map(math.isfinite, box)) or not 0 <= score <= 1:
                raise ValueError(f"Invalid prediction for {token} box {index}")
            x, y, z, _, _, height, *_ = box
            # LiDAR boxes are bottom-centered. Convert to geometric center before rotating.
            xy = transform(transform((x, y, z + height / 2), calibration), ego)[:2]
            if math.dist(xy, origin) < MAX_RANGE:
                preds.append(dict(index=index, score=score, xy=xy))
            else:
                excluded["pred_outside_range"] += 1
        for threshold in (0.10, REVIEW_SCORE, 0.50):
            events = list(match(preds, truth, threshold))
            counts = Counter(status for status, *_ in events)
            by_score[threshold].update(counts)
            if threshold != REVIEW_SCORE:
                continue
            frame_report.append(dict(scene_name=scene, sample_token=token, **metrics(counts)))
            for status, prediction, gt, distance in events:
                if gt:
                    by_visibility[gt["visibility_token"]][status] += 1
                audit.append(dict(
                    scene_name=scene, sample_token=token, status=status,
                    annotation_token=gt["token"] if gt else None,
                    visibility_token=gt["visibility_token"] if gt else None,
                    gt_global_x=gt["translation"][0] if gt else None,
                    gt_global_y=gt["translation"][1] if gt else None,
                    prediction_index=prediction["index"] if prediction else None,
                    score=prediction["score"] if prediction else None,
                    pred_global_x=prediction["xy"][0] if prediction else None,
                    pred_global_y=prediction["xy"][1] if prediction else None,
                    center_distance_m=distance,
                ))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, records, fields in (
        ("pedestrian_matches.csv", audit, AUDIT_FIELDS),
        ("pedestrian_frames.csv", frame_report, list(frame_report[0])),
    ):
        with (args.out / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    summary = dict(frames=len(frames), checkpoint=rows[0]["checkpoint"],
                   max_ego_range_m=MAX_RANGE, match_distance_m=MATCH_DISTANCE,
                   review_score_threshold=REVIEW_SCORE, exclusions=dict(excluded),
                   by_score={str(k): metrics(v) for k, v in by_score.items()},
                   by_visibility_at_review_score={
                       k: dict(tp=v["TP"], fn=v["FN"], recall=metrics(v)["recall"])
                       for k, v in sorted(by_visibility.items())})
    (args.out / "pedestrian_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
