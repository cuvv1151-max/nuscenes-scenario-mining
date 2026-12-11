"""Smoke-test equal-budget CenterPoint fine-tuning with the same starting weights."""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from mmdet3d.registry import MODELS
from mmdet3d.structures import LiDARInstance3DBoxes
from mmengine.config import Config
from mmengine.dataset import Compose, pseudo_collate
from mmengine.model import revert_sync_batchnorm
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from mmengine.structures import InstanceData

from centerpoint_mmdet3d_smoke import frames, pose


def category_to_class(name):
    families = {"human.pedestrian.adult", "human.pedestrian.child",
                "human.pedestrian.construction_worker", "human.pedestrian.police_officer"}
    if name in families:
        return "pedestrian"
    if name in {"vehicle.bus.bendy", "vehicle.bus.rigid"}:
        return "bus"
    return {
        "vehicle.car": "car", "vehicle.truck": "truck", "vehicle.trailer": "trailer",
        "vehicle.construction": "construction_vehicle", "vehicle.bicycle": "bicycle",
        "vehicle.motorcycle": "motorcycle", "movable_object.barrier": "barrier",
        "movable_object.trafficcone": "traffic_cone",
    }.get(name)


def targets(root):
    def read(name):
        return json.loads((root / "metadata_subset" / f"{name}.json").read_text())

    category = {r["token"]: category_to_class(r["name"]) for r in read("category")}
    instance = {r["token"]: category[r["category_token"]] for r in read("instance")}
    result = defaultdict(list)
    for annotation in read("sample_annotation"):
        label = instance[annotation["instance_token"]]
        if label and annotation["num_lidar_pts"] > 0:
            result[annotation["sample_token"]].append((label, annotation))
    return result


def make_example(pipeline, frame, annotations, classes):
    prepared = pipeline(frame)
    lidar_from_global = np.linalg.inv(frame["global_from_lidar"])
    boxes, labels = [], []
    for label, annotation in annotations:
        matrix = lidar_from_global @ pose(annotation)
        x, y, z = matrix[:3, 3]
        width, length, height = annotation["size"]
        yaw = np.arctan2(matrix[1, 0], matrix[0, 0])
        # Velocity regression is disabled for this bundle.
        boxes.append([x, y, z, length, width, height, yaw, 0.0, 0.0])
        labels.append(classes.index(label))
    prepared["data_samples"].gt_instances_3d = InstanceData(
        bboxes_3d=LiDARInstance3DBoxes(
            torch.tensor(boxes, dtype=torch.float32).reshape(-1, 9),
            box_dim=9, origin=(0.5, 0.5, 0.5)),
        labels_3d=torch.tensor(labels, dtype=torch.long),
    )
    return pseudo_collate([prepared])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "config", "checkpoint", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--arm", required=True,
                        choices=("random_frame", "low_visibility_frame", "stratified_frame"))
    parser.add_argument("--frames-per-arm", type=int, default=11)
    parser.add_argument("--shuffle-seed", type=int)
    args = parser.parse_args()
    with (args.data / "training_arms.csv").open(newline="") as stream:
        selected = [r for r in csv.DictReader(stream) if r["arm"] == args.arm]
    selected.sort(key=lambda row: row["scene_token"])
    if len(selected) != args.frames_per_arm or len({r["scene_token"] for r in selected}) != len(selected):
        raise ValueError("Expected one frame per training scene and the configured frame budget")
    if args.shuffle_seed is not None:
        random.Random(args.shuffle_seed).shuffle(selected)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    cfg = Config.fromfile(args.config)
    cfg.model.train_cfg.pts.code_weights[-2:] = [0.0, 0.0]
    init_default_scope(cfg.default_scope)
    model = revert_sync_batchnorm(MODELS.build(cfg.model))
    load_checkpoint(model, str(args.checkpoint), map_location="cpu", strict=True)
    model.cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
    pipeline = Compose(cfg.test_dataloader.dataset.pipeline)
    classes = list(cfg.class_names)
    inputs = {token: frame for token, _, frame in frames(
        args.data, "lidar_manifest.csv", max_sweeps_required=False)}
    truth = targets(args.data)
    for step, row in enumerate(selected, 1):
        token = row["sample_token"]
        batch = make_example(pipeline, inputs[token], truth[token], classes)
        optimizer.zero_grad(set_to_none=True)
        data = model.data_preprocessor(batch, training=True)
        losses = model(**data, mode="loss")
        loss, _ = model.parse_losses(losses)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss on step {step}: {token}")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        print(json.dumps(dict(arm=args.arm, step=step, sample_token=token,
                              loss=loss.item(), grad_norm=grad.item())), flush=True)
    with args.out.open("xb") as output:
        torch.save(dict(state_dict=model.state_dict(), meta=dict(CLASSES=classes)), output)


if __name__ == "__main__":
    main()
