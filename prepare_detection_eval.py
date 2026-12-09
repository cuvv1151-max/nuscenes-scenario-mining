"""Prepare official validation slices and the CenterPoint LiDAR file inventory."""
import argparse
import ast
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from project_centers import records


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        yield from csv.DictReader(file)


def write(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    for name in ("metadata", "official-splits", "pairs", "evidence", "dataroot", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    # Parse the official list without executing the downloaded module.
    tree = ast.parse(args.official_splits.read_text(encoding="utf-8"))
    val = next(set(ast.literal_eval(n.value)) for n in tree.body
               if isinstance(n, ast.Assign) and any(
                   isinstance(t, ast.Name) and t.id == "val" for t in n.targets))
    scenes = {r["token"]: r["name"] for r in json.loads(
        (args.metadata / "scene.json").read_text(encoding="utf-8"))}
    if len(val) != 150 or not val <= set(scenes.values()) or len(scenes) != 850:
        raise ValueError("Expected the full official nuScenes Trainval metadata")
    samples = json.loads((args.metadata / "sample.json").read_text(encoding="utf-8"))
    val_samples = {r["token"]: scenes[r["scene_token"]] for r in samples
                   if scenes[r["scene_token"]] in val}
    near = {r["sample_token"] for r in read_csv(args.pairs) if float(r["distance_m"]) < 10}
    low = {r["sample_token"] for r in read_csv(args.evidence)
           if r["rule"] == "low_visibility_pedestrian_v1"}
    train = [r for r in samples if r["token"] not in val_samples]
    by_scene = defaultdict(list)
    for row in train:
        by_scene[row["scene_token"]].append(row["token"])

    def rank(namespace, token):
        return hashlib.sha256(f"centerpoint-pilot-v1:{namespace}:{token}".encode()).hexdigest()

    # Choose the same scenes for both arms, then select one frame per scene.
    selected_scenes = sorted((s for s, ids in by_scene.items() if any(t in low for t in ids)),
                             key=lambda s: rank("scene", s))[:100]
    training_rows = []
    for scene in selected_scenes:
        ids = sorted(by_scene[scene], key=lambda t: rank("frame", t))
        for arm, sample in (("random_frame", ids[0]),
                            ("low_visibility_frame", next(t for t in ids if t in low))):
            training_rows.append((arm, scene, sample, sample in low))

    # A lidar_top record has its relative path in the filename field.
    lidar = {r["token"]: r for r in records(args.metadata / "sample_data.json", "fileformat", {"bin", "pcd"})
             if "/LIDAR_TOP/" in r["filename"]}
    keyframes = {r["sample_token"]: r for r in lidar.values()
                 if r["is_key_frame"] and r["sample_token"] in val_samples}
    if set(keyframes) != set(val_samples):
        raise ValueError("Validation keyframe LiDAR metadata does not match sample table")
    needed = set()
    for row in keyframes.values():
        for _ in range(10):
            needed.add(row["filename"])
            if not row["prev"]:
                break
            row = lidar[row["prev"]]

    args.out.mkdir()
    write(args.out / "validation_slices.csv",
          ["sample_token", "scene_name", "low_visibility_pedestrian", "near_pedestrian_car"], (
              (s, name, s in low, s in near) for s, name in sorted(val_samples.items())
          ))
    write(args.out / "lidar_inventory.csv", ["filename", "locally_extracted"], (
        (path, (args.dataroot / path).is_file()) for path in sorted(needed)
    ))
    write(args.out / "training_pilot.csv",
          ["arm", "scene_token", "sample_token", "low_visibility_pedestrian"], training_rows)
    result = {"validation_scenes": len(val), "validation_keyframes": len(val_samples),
              "low_visibility_frames": len(low & val_samples.keys()),
              "near_pair_frames": len(near & val_samples.keys()),
              "required_lidar_files": len(needed),
              "required_historical_sweeps": sum(p.startswith("sweeps/") for p in needed),
              "training_pilot_frames_per_arm": len(selected_scenes),
              "training_pilot_overlap_frames": sum(
                  a[2] == b[2] for a, b in zip(training_rows[::2], training_rows[1::2])),
              "locally_extracted_files": sum((args.dataroot / p).is_file() for p in needed)}
    (args.out / "readiness.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
