"""Run MMDetection3D CenterPoint on the portable nuScenes smoke bundle."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from mmengine.dataset import Compose, pseudo_collate
from mmdet3d.apis import init_model
from mmdet3d.structures import get_box_type
from scipy.spatial.transform import Rotation


def pose(record):
    w, x, y, z = record["rotation"]
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    matrix[:3, 3] = record["translation"]
    return matrix


def frames(root, manifest_name="manifest.csv", max_sweeps_required=True):
    def index(table, key):
        rows = json.loads((root / "metadata_subset" / f"{table}.json").read_text())
        return {row[key]: row for row in rows}

    scans = index("sample_data", "filename")
    egos = index("ego_pose", "token")
    calibrations = index("calibrated_sensor", "token")
    groups = defaultdict(dict)
    with (root / manifest_name).open(newline="") as manifest:
        for row in csv.DictReader(manifest):
            offset = int(row["scan_offset"])
            previous = groups[row["sample_token"]].setdefault(offset, row)
            if previous["filename"] != row["filename"]:
                raise ValueError(f"Conflicting files for {row['sample_token']} offset {offset}")

    def global_from_lidar(scan):
        return (pose(egos[scan["ego_pose_token"]]) @
                pose(calibrations[scan["calibrated_sensor_token"]]))

    for token, offsets in sorted(groups.items()):
        count = len(offsets)
        if not 1 <= count <= 10 or sorted(offsets) != list(range(count)):
            raise ValueError(f"Invalid scan offsets for {token}")
        if max_sweeps_required and count != 10:
            raise ValueError(f"Expected one keyframe and nine sweeps for {token}")
        rows = [offsets[i] for i in range(count)]
        anchor = scans[rows[0]["filename"]]
        anchor_from_global = np.linalg.inv(global_from_lidar(anchor))
        sweeps = []
        for row in rows[1:]:
            filename = row["filename"]
            scan = scans[filename]
            anchor_from_sweep = anchor_from_global @ global_from_lidar(scan)
            # The MMDetection3D loader right-multiplies XYZ rows and subtracts translation.
            lidar2sensor = np.eye(4)
            lidar2sensor[:3, :3] = anchor_from_sweep[:3, :3].T
            lidar2sensor[:3, 3] = -anchor_from_sweep[:3, 3]
            sweeps.append(dict(timestamp=scan["timestamp"] / 1e6, lidar_points=dict(
                lidar_path=str(root / filename), lidar2sensor=lidar2sensor)))
        box_type, box_mode = get_box_type("LiDAR")
        yield token, rows[0].get("scene_name"), dict(
            timestamp=anchor["timestamp"] / 1e6,
            lidar_points=dict(lidar_path=str(root / rows[0]["filename"])),
            lidar_sweeps=sweeps, box_type_3d=box_type, box_mode_3d=box_mode,
            global_from_lidar=global_from_lidar(anchor),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "config", "checkpoint", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    model = init_model(args.config, str(args.checkpoint), device="cuda:0")
    pipeline = Compose(model.cfg.test_dataloader.dataset.pipeline)
    classes = model.dataset_meta["classes"]
    with args.out.open("x", encoding="utf-8") as output, torch.inference_mode():
        for token, scene, item in frames(args.data):
            batch = pseudo_collate([pipeline(item)])
            predictions = model.test_step(batch)[0].pred_instances_3d
            row = dict(
                sample_token=token, scene_name=scene, checkpoint=args.checkpoint.name,
                box_format="LiDAR (x, y, z, length, width, height, yaw, vx, vy), bottom center",
                boxes=predictions.bboxes_3d.tensor.cpu().tolist(),
                scores=predictions.scores_3d.cpu().tolist(),
                labels=[classes[i] for i in predictions.labels_3d.cpu().tolist()],
            )
            output.write(json.dumps(row, allow_nan=False) + "\n")
            print(token, len(row["scores"]), flush=True)


if __name__ == "__main__":
    main()
